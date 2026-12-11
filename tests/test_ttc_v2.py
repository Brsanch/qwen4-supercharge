"""Unit tests for Modernized Tool 2 (`ttc_v2`: DeepConf + CISC verify_v3 & S* code_verify_v2)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence

from qwen4_supercharge.ttc_v2 import (
    TTCGeneration,
    _run_candidate_on_stdin_input,
    aggregate_deepconf_cisc,
    code_verify_v2_solve,
    compute_deepconf_scores,
    invert_mc_choice,
    permute_mc_prompt,
    split_content_logprobs_at_think_close,
    verify_v3_solve,
)


def test_compute_deepconf_scores_detects_local_uncertainty() -> None:
    think = [-0.05] * 40 + [-1.20] * 32 + [-0.05] * 40
    ans = [-0.04] * 24
    tail, low_g, mean_a = compute_deepconf_scores(ans, think, tail_window=32, group_window=32)
    assert abs(tail - (-0.04)) < 1e-4
    assert abs(mean_a - (-0.04)) < 1e-4
    assert abs(low_g - (-1.20)) < 1e-4


def test_implicit_think_and_split_bpe_close_logprob_splitting() -> None:
    # Template injected `<think>` in prompt so completion starts directly with thinking tokens
    # and splits `</think>` across two tokens `</` and `think>`.
    stream = [
        ("Let", -0.8),
        (" us", -0.7),
        (" think", -0.9),
        ("</", -0.1),
        ("think>", -0.1),
        ("\\boxed", -0.02),
        ("{B}", -0.03),
    ]
    think_lps, ans_lps = split_content_logprobs_at_think_close(stream)
    assert think_lps == [-0.8, -0.7, -0.9]
    assert ans_lps == [-0.02, -0.03]
    tail, low_g, mean_a = compute_deepconf_scores(ans_lps, think_lps, tail_window=32, group_window=2)
    assert abs(tail - (-0.025)) < 1e-5
    assert abs(mean_a - (-0.025)) < 1e-5
    assert low_g < -0.7


def test_mc_cyclic_permutation_round_trip_multiline_and_trailing_instruction() -> None:
    # Case 1: no blank line before trailing instruction
    prompt = (
        "Which protocol enforces TLS upgrades?\n"
        "(A) DNSSEC\n"
        "(B) HSTS\n"
        "(C) BGP\n"
        "(D) OCSP\n"
        "Answer with \\boxed{LETTER}."
    )
    for pidx in range(4):
        p_perm, perm = permute_mc_prompt(prompt, pidx)
        # Trailing instruction MUST remain the last line and never migrate into an option
        assert p_perm.splitlines()[-1] == "Answer with \\boxed{LETTER}."
        new_letter = None
        for ln in p_perm.splitlines():
            if "HSTS" in ln:
                new_letter = ln.strip()[1]
                break
        assert new_letter in ("A", "B", "C", "D")
        assert invert_mc_choice(new_letter, perm) == "B"

    # Case 2: multiline (D) containing an internal blank line (e.g., GPQA SMILES / WMDP code snippet)
    multi = (
        "Identify the compound:\n"
        "(A) ethanol\n"
        "(B) benzene\n"
        "(C) acetone\n"
        "(D) compound X\n"
        "\n"
        "SMILES: CCO\n"
        "\n"
        "Put your final letter in \\boxed{X}."
    )
    p1, perm1 = permute_mc_prompt(multi, 1)
    assert p1.splitlines()[-1] == "Put your final letter in \\boxed{X}."
    # Under perm_idx=1, original (D) becomes new (C), carrying BOTH lines including SMILES: CCO
    assert "(C) compound X\n\nSMILES: CCO" in p1
    assert invert_mc_choice("C", perm1) == "D"


def test_verify_v3_fast_exit_and_deepconf_cisc_override() -> None:
    calls_fast = []

    def gen_fast(msgs: Sequence[Mapping[str, str]], seed: int, tb_override: Optional[int] = None) -> TTCGeneration:
        calls_fast.append(seed)
        return TTCGeneration(
            reasoning="clear derivation",
            response="\\boxed{C}",
            think_chars=16,
            completion_tokens=40,
            elapsed_s=0.1,
            finish_reason="stop",
            tail_conf=-0.05,
            lowest_group_conf=-0.20,
            mean_answer_lp=-0.05,
            logprobs_count=40,
        )

    r_fast = verify_v3_solve(
        "Q?\n(A) 1\n(B) 2\n(C) 3\n(D) 4",
        is_mc=True,
        system_prompt="sys",
        generate_fn=gen_fast,
        extract_fn=lambda t: "C",
        k_escalate=3,
        tau_tail_fast=-0.18,
        tau_group_fast=-0.55,
    )
    assert not r_fast["escalated"]
    assert r_fast["n_calls"] == 1
    assert len(r_fast["candidates"]) == 1
    assert r_fast["candidates"][0]["answer"] == "C"
    assert r_fast["final_answer"] == "C"

    agg = aggregate_deepconf_cisc(
        [
            {"answer": "A", "tail_conf": -1.4, "lowest_group_conf": -1.9, "loop_detected": False},
            {"answer": "A", "tail_conf": -1.2, "lowest_group_conf": -1.5, "loop_detected": False},
            {"answer": "B", "tail_conf": -0.05, "lowest_group_conf": -0.2, "loop_detected": False},
            {"answer": "B", "tail_conf": -0.08, "lowest_group_conf": -0.25, "loop_detected": False},
        ],
        vote_temp=0.5,
    )
    assert agg["selected"] == "B"
    assert agg["agreement"] > 0.90

    # Exact tie prefers Pass-1/first-seen ("A"), not lexical max ("D")
    agg_tie = aggregate_deepconf_cisc(
        [
            {"answer": "A", "tail_conf": -0.2, "lowest_group_conf": -0.4, "loop_detected": False},
            {"answer": "D", "tail_conf": -0.2, "lowest_group_conf": -0.4, "loop_detected": False},
        ],
        vote_temp=0.5,
    )
    assert agg_tie["selected"] == "A"


def test_functional_sandbox_preimports_secret_isolation_and_timeout() -> None:
    # 1. LeetCode functional Solution using bare `List[int]` + tuple return
    fn_code = (
        "class Solution:\n"
        "    def pairSum(self, nums: List[int], k: int) -> Tuple[int, int]:\n"
        "        return (sum(nums), k)\n"
    )
    st, out = _run_candidate_on_stdin_input(fn_code, "[1, 2, 3]\n5\n", fn_name="pairSum", timeout_s=3.0)
    assert st == "ok"
    assert out == "[6, 5]"

    # 2. Parent secrets must NOT leak into sandbox env
    prev_secret = os.environ.get("OPENAI_API_KEY")
    try:
        os.environ["OPENAI_API_KEY"] = "sk-test-secret-do-not-leak"
        env_code = "import os\nprint(os.environ.get('OPENAI_API_KEY', 'MISSING'))\n"
        st_e, out_e = _run_candidate_on_stdin_input(env_code, "", fn_name=None, timeout_s=3.0)
        assert st_e == "ok"
        assert out_e == "MISSING"
    finally:
        if prev_secret is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = prev_secret

    # 3. Infinite loop times out and reaps cleanly
    st_t, _ = _run_candidate_on_stdin_input("while True: pass\n", "", fn_name=None, timeout_s=0.4)
    assert st_t == "timeout"


def test_code_verify_v2_public_repair_and_sstar_oracle_selection() -> None:
    public_cases = [{"input": "3\n", "output": "9\n"}]

    def mock_gen(msgs: Sequence[Mapping[str, str]], seed: int, tb_override: Optional[int]) -> TTCGeneration:
        if seed == 999:
            payload = json.dumps(
                {
                    "inputs": ["0\n", "1\n", "4\n", "5\n"],
                    "bruteforce_code": "n = int(input())\nprint(sum(n for _ in range(n)))\n",
                }
            )
            return TTCGeneration("", f"```json\n{payload}\n```", 0, 50, 0.1, "stop", tail_conf=-0.05, logprobs_count=20)
        if seed == 0:
            return TTCGeneration("buggy", "```python\nn=int(input())\nprint(n+n)\n```", 5, 30, 0.1, "stop", tail_conf=-0.5, logprobs_count=20)
        if seed == 100:
            return TTCGeneration("fixed", "```python\nn=int(input())\nprint(n*n)\n```", 5, 30, 0.1, "stop", tail_conf=-0.1, logprobs_count=20)
        if seed == 1:
            return TTCGeneration("overfit", "```python\nn=int(input())\nprint(9 if n==3 else 0)\n```", 5, 30, 0.1, "stop", tail_conf=-0.01, logprobs_count=20)
        return TTCGeneration("", "", 0, 10, 0.1, "stop")

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_hard_suite import evaluate_lcb_solution, extract_python_code

    res = code_verify_v2_solve(
        "Read an integer n and print n*n.",
        public_cases,
        fn_name=None,
        difficulty="hard",
        system_prompt="sys",
        generate_fn=mock_gen,
        extract_code_fn=extract_python_code,
        eval_sandbox_fn=lambda code, cases, fn: evaluate_lcb_solution(code, cases, fn_name=fn, timeout_s=3.0),
        max_repair_turns=2,
        parallel_on_hard=True,
        parallel_on_fail=True,
        synth_tests=True,
        base_seed=0,
        timeout_s=2.0,
    )
    assert not res["pass1_public_passed"]
    assert res["oracle_used"]
    assert res["selected_changed_from_pass1"]
    assert "n*n" in (res["selected_code"] or "")
    priv_ev = evaluate_lcb_solution(
        res["selected_code"],
        [{"input": "7\n", "output": "49\n"}, {"input": "12\n", "output": "144\n"}],
        fn_name=None,
        timeout_s=3.0,
    )
    assert priv_ev["passed"]


def test_run_ttc_v2_resume_config_guard_and_truncated_newline() -> None:
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_ttc_v2 import _ensure_trailing_newline, _load_partial, validate_or_write_ttc_run_config

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        cfg1 = {"model": "m1", "split": "fast", "thinking_budget": 12288, "seed": 0}
        validate_or_write_ttc_run_config(out, cfg1, resume=True)
        # Same config resumes cleanly
        validate_or_write_ttc_run_config(out, cfg1, resume=True)
        # Changed thinking_budget must fail loudly on resume
        cfg2 = {"model": "m1", "split": "fast", "thinking_budget": 3072, "seed": 0}
        try:
            validate_or_write_ttc_run_config(out, cfg2, resume=True)
            raise AssertionError("Expected ValueError on mismatched resume config")
        except ValueError:
            pass

        # Truncated partial line without trailing newline gets repaired cleanly
        pp = out / "gpqa_ttc.partial.jsonl"
        pp.write_text('{"id":"gpqa:1","errors":0}\n{"id":"gpqa:2","broken":', encoding="utf-8")
        _ensure_trailing_newline(pp)
        assert pp.read_text(encoding="utf-8").endswith("\n")
        loaded = _load_partial(pp)
        assert list(loaded.keys()) == ["gpqa:1"]


def test_calibrated_deepconf_defaults() -> None:
    import inspect

    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_ttc_v2 import parse_args

    sig = inspect.signature(verify_v3_solve)
    assert abs(sig.parameters["tau_tail_fast"].default - (-0.20)) < 1e-9
    assert abs(sig.parameters["tau_group_fast"].default - (-0.85)) < 1e-9

    ns = parse_args(["--suites", "gpqa", "--base-url", "http://127.0.0.1:18011/v1", "--model", "m", "--out", "/tmp/o"])
    assert abs(ns.tau_tail_fast - (-0.20)) < 1e-9
    assert abs(ns.tau_group_fast - (-0.85)) < 1e-9
