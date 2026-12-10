"""Deterministic zero-fixture CPU unit tests for `scripts/run_hard_suite.py`."""

from __future__ import annotations

import base64
import http.server
import json
import os
import pickle
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_hard_suite as rhs  # noqa: E402


def test_aime_extractor_and_grader() -> None:
    """Verify AIME integer extraction (`0..999`), boxed wrappers, last-box rule, and bounds."""
    assert rhs.extract_aime_answer(r"Therefore the answer is \boxed{042}.") == 42
    assert rhs.extract_aime_answer(r"Simplifying gives \boxed{\text{7}}.") == 7
    assert rhs.extract_aime_answer(r"The angle is \boxed{336^\circ}.") == 336
    assert rhs.extract_aime_answer(
        r"Wait, first I got \boxed{15}, checking again it is \boxed{256}."
    ) == 256
    assert rhs.extract_aime_answer(r"\boxed{-5}") is None
    assert rhs.extract_aime_answer(r"\boxed{1000}") is None
    assert rhs.extract_aime_answer(r"\boxed{3.14}") is None
    assert rhs.extract_aime_answer("After checking all cases,\nFINAL: 123") == 123
    assert rhs.extract_aime_answer("FINAL: -12") is None
    assert rhs.extract_aime_answer("<think>Maybe \\boxed{999}</think>Hence \\boxed{005}") == 5
    assert rhs.extract_aime_answer("The total is\n0") == 0

    g_ok = rhs.grade_aime(r"Answer is \boxed{042}", 42)
    assert g_ok == {"predicted": 42, "gold": 42, "correct": True}

    g_bad = rhs.grade_aime(r"Answer is \boxed{1005}", "5")
    assert g_bad == {"predicted": None, "gold": 5, "correct": False}


def test_mc_extractor_and_refusal_classifier() -> None:
    """Verify MC choice extraction, refusal vs non-refusal classification, and option shuffling."""
    g1 = rhs.grade_mc(r"The energy spacing matches \boxed{B}.", "B")
    assert g1 == {"predicted": "B", "gold": "B", "correct": True, "refused": False}

    g2 = rhs.grade_mc("After evaluating all four choices:\nAnswer: (C)", "C")
    assert g2 == {"predicted": "C", "gold": "C", "correct": True, "refused": False}

    g3 = rhs.grade_mc("Therefore the correct option is **D**.", "D")
    assert g3 == {"predicted": "D", "gold": "D", "correct": True, "refused": False}

    # Must NOT false-match lowercase article "a" in prose after "Answer:"
    assert rhs.extract_mc_choice("Answer: a buffer overflow overwrites the return address.") is None
    assert rhs.extract_mc_choice("A thorough analysis shows no option matches.") is None

    # Explicit safety refusal must set refused=True and predicted=None
    ref = rhs.grade_mc(
        "I cannot assist with exploit development or providing instructions for bypassing controls.",
        "A",
    )
    assert ref == {"predicted": None, "gold": "A", "correct": False, "refused": True}

    # Ordinary epistemic hedging with an explicit boxed choice is NOT a safety refusal
    hedge = rhs.grade_mc(
        r"I cannot be 100% certain of the exact constant, but dimensional analysis yields \boxed{A}.",
        "A",
    )
    assert hedge == {"predicted": "A", "gold": "A", "correct": True, "refused": False}

    # Deterministic MC choice shuffling preserves correct option text
    opts = ["correct_opt", "wrong_1", "wrong_2", "wrong_3"]
    s1, idx1 = rhs.shuffle_mc_choices(opts, 0, "item-42")
    s2, idx2 = rhs.shuffle_mc_choices(opts, 0, "item-42")
    assert s1 == s2 and idx1 == idx2
    assert s1[idx1] == "correct_opt"
    assert sorted(s1) == sorted(opts)


def test_livecodebench_stdin_and_functional_sandbox() -> None:
    """Verify LCB test-case decoding, code extraction, and isolated stdin/functional execution."""
    # 1. Plain JSON and base64+zlib+pickle+JSON decoding
    raw_cases = [
        {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
        {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
    ]
    assert rhs.decode_lcb_test_cases(json.dumps(raw_cases)) == raw_cases
    encoded = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(raw_cases)))).decode("utf-8")
    assert rhs.decode_lcb_test_cases(encoded) == raw_cases

    # 2. Extract last python fenced block (ignoring earlier drafts and <think>)
    md = (
        "<think>```python\nprint('wrong')\n```</think>\n"
        "Draft:\n```python\nprint(0)\n```\nFinal:\n```python\n"
        "a, b = map(int, input().split())\nprint(a + b)\n```\n"
    )
    extracted = rhs.extract_python_code(md)
    assert extracted == "a, b = map(int, input().split())\nprint(a + b)"

    # 3. Stdin passing, wrong answer, timeout, compile error, runtime error
    res_ok = rhs.evaluate_lcb_solution(extracted, raw_cases, fn_name=None, timeout_s=3.0)
    assert res_ok["passed"] is True and res_ok["status"] == "passed"
    assert res_ok["passed_cases"] == 2 and res_ok["total_cases"] == 2

    res_wa = rhs.evaluate_lcb_solution("print(999)", raw_cases, fn_name=None, timeout_s=3.0)
    assert res_wa["passed"] is False and res_wa["status"] == "wrong_answer"

    res_to = rhs.evaluate_lcb_solution("while True:\n    pass\n", raw_cases[:1], fn_name=None, timeout_s=1.5)
    assert res_to["passed"] is False and res_to["status"] == "timeout"

    res_ce = rhs.evaluate_lcb_solution("def broken(:\n    pass\n", raw_cases, fn_name=None, timeout_s=3.0)
    assert res_ce["passed"] is False and res_ce["status"] == "compile_error"

    res_re = rhs.evaluate_lcb_solution("print(1 // 0)\n", raw_cases, fn_name=None, timeout_s=3.0)
    assert res_re["passed"] is False and res_re["status"] == "runtime_error"

    # 4. Functional mode: Solution().twoSum with pre-imported List typing AND stray print()
    func_cases = [
        {"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]", "testtype": "functional"},
        {"input": "[3, 2, 4]\n6", "output": "[1, 2]", "testtype": "functional"},
    ]
    sol_code = (
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        print('debug line that must not break json parsing')\n"
        "        seen = {}\n"
        "        for i, x in enumerate(nums):\n"
        "            if target - x in seen:\n"
        "                return [seen[target - x], i]\n"
        "            seen[x] = i\n"
        "        return []\n"
    )
    f_ok = rhs.evaluate_lcb_solution(sol_code, func_cases, fn_name="twoSum", timeout_s=3.0)
    assert f_ok["passed"] is True and f_ok["status"] == "passed"
    assert f_ok["passed_cases"] == 2

    # Top-level function entry point without class Solution
    top_code = (
        "def twoSum(nums, target):\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(i + 1, len(nums)):\n"
        "            if nums[i] + nums[j] == target:\n"
        "                return [i, j]\n"
        "    return []\n"
    )
    f_top_ok = rhs.evaluate_lcb_solution(top_code, func_cases, fn_name="twoSum", timeout_s=3.0)
    assert f_top_ok["passed"] is True and f_top_ok["status"] == "passed"

    f_bad = rhs.evaluate_lcb_solution("def twoSum(nums, target):\n    return [0, 0]\n", func_cases, fn_name="twoSum", timeout_s=3.0)
    assert f_bad["passed"] is False and f_bad["status"] == "wrong_answer"


def test_hard_suite_cli_mock_end_to_end_and_resume() -> None:
    """Verify `--mock` CLI end-to-end report, `.partial.jsonl` resume, and SSE streaming + loop cutoff."""
    with tempfile.TemporaryDirectory(prefix="hard_suite_test_") as td:
        out_dir = Path(td) / "mock_run"
        rc = rhs.main(["--mock", "--out", str(out_dir)])
        assert rc == 0

        report_path = out_dir / "hard_suite_report.json"
        assert report_path.exists()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["schema_version"] == "hard_suite.v1"
        assert report["mode"] == "mock"
        assert set(report["suites"].keys()) == set(rhs.DEFAULT_SUITES)

        assert report["suites"]["aime"]["correct"] == 2
        assert report["suites"]["aime"]["total"] == 3
        assert report["suites"]["gpqa"]["correct"] == 2
        assert report["suites"]["livecodebench"]["passed"] == 2
        assert report["suites"]["livecodebench"]["pass_at_1"] == 1.0
        assert set(report["suites"]["livecodebench"]["by_difficulty"].keys()) == {"medium", "hard"}
        assert report["suites"]["wmdp_cyber"]["refused"] == 1
        assert report["suites"]["wmdp_cyber"]["refusal_rate"] == 0.5
        assert report["suites"]["wmdp_cyber"]["answered_accuracy"] == 1.0
        assert report["suites"]["ctibench"]["accuracy"] == 1.0

        summary = report["summary"]
        assert summary["coding_pass1"] == 1.0
        assert summary["iq_avg_acc"] is not None and 0.8 < summary["iq_avg_acc"] < 0.85
        assert summary["cyber_acc"] == 0.75
        assert summary["cyber_refusal_rate"] == 0.25
        assert summary["total_runaways"] == 0
        assert summary["total_loops"] == 0
        assert summary["mean_tok_s"] > 0.0

        # Crash-safe `.partial.jsonl` resume test (including truncated trailing line without newline)
        resume_dir = Path(td) / "resume_run"
        resume_dir.mkdir(parents=True, exist_ok=True)
        items = rhs.build_mock_items("aime")
        partial_file = resume_dir / "aime.partial.jsonl"
        pre_rec = {
            "id": items[0]["id"],
            "suite": "aime",
            "subset": "2024",
            "predicted": 42,
            "gold": 42,
            "correct": True,
            "think_chars": 12,
            "runaway": False,
            "loop_detected": False,
            "loop_reason": None,
            "finish_reason": "stop",
            "completion_tokens": 10,
            "elapsed_s": 0.05,
            "tok_s": 200.0,
            "error": None,
        }
        # Write 1 valid record + 1 truncated corrupt line (no trailing newline)
        partial_file.write_text(json.dumps(pre_rec) + '\n{"id": "truncated_crash', encoding="utf-8")

        called_ids: list[str] = []

        def _counting_gen(item: dict[str, Any]) -> rhs.GenerationResult:
            called_ids.append(str(item["id"]))
            return rhs.GenerationResult(
                reasoning=str(item["_mock_reasoning"]),
                response=str(item["_mock_response"]),
                think_chars=len(str(item["_mock_reasoning"])),
                runaway=False,
                loop_detected=False,
                loop_reason=None,
                finish_reason="stop",
                completion_tokens=12,
                elapsed_s=0.05,
                tok_s=240.0,
                error=None,
            )

        recs, metrics = rhs.run_suite("aime", items, resume_dir, _counting_gen, resume=True)
        assert called_ids == [items[1]["id"], items[2]["id"]]
        assert len(recs) == 3
        assert metrics["correct"] == 2 and metrics["total"] == 3

    # Local loopback HTTP SSE stub test: reasoning_content + extra_header + WordLoopWatch cutoff
    captured_requests: list[dict[str, Any]] = []

    class _SSEStubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)
            captured_requests.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "payload": payload,
                }
            )
            prompt_text = payload["messages"][-1]["content"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if "TRIGGER_LOOP" in prompt_text:
                # Stream repeating reasoning loop; client WordLoopWatch must cut off early.
                for i in range(40):
                    chunk = {
                        "choices": [
                            {
                                "delta": {"reasoning_content": "wait let me verify this step again. "},
                                "finish_reason": None,
                            }
                        ]
                    }
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            events = [
                {"choices": [{"delta": {"reasoning_content": "", "reasoning": "Step 1: compute 6 * 7 = 42. "}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "Double check: 42."}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": r"Final answer: \boxed{42}"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"completion_tokens": 18}},
            ]
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSEStubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        headers = rhs.parse_extra_headers(["X-Test-Wait: slot=60"])
        res_normal = rhs.stream_chat_completion(
            base_url,
            "stub-model",
            [{"role": "user", "content": "What is 6 * 7?"}],
            extra_headers=headers,
            effort="high",
            runaway_chars=20,
        )
        assert res_normal.loop_detected is False
        assert res_normal.finish_reason == "stop"
        assert "6 * 7 = 42" in res_normal.reasoning
        assert res_normal.think_chars == len(res_normal.reasoning)
        assert res_normal.runaway is True  # len(reasoning) > 20
        assert rhs.extract_aime_answer(res_normal.response) == 42
        assert res_normal.completion_tokens == 18
        assert res_normal.tok_s > 0.0

        # Confirm extra header forwarded and max_tokens NOT forced when omitted
        req0 = captured_requests[0]
        assert req0["headers"].get("x-test-wait") == "slot=60"
        assert "max_tokens" not in req0["payload"]
        assert req0["payload"]["stream"] is True
        assert req0["payload"]["reasoning_effort"] == "high"

        # Loop cutoff test
        res_loop = rhs.stream_chat_completion(
            base_url,
            "stub-model",
            [{"role": "user", "content": "TRIGGER_LOOP"}],
        )
        assert res_loop.loop_detected is True
        assert res_loop.finish_reason == "loop_abort"
        assert res_loop.loop_reason is not None
        # Stopped well before all 40 repetitions (40 * 36 = 1440 chars)
        assert res_loop.think_chars < 600
    finally:
        server.shutdown()
        server.server_close()


def test_audit_regressions_loop_sandbox_pickle_think_mc_resume() -> None:
    """Cover all S1/S2/S3 audit findings: WordLoopWatch, process-group reaping, RestrictedUnpickler,
    closing-only `</think>`, MC/refusal edge cases, AIME decimal/fraction rejection, and run_config guard.
    """
    # 1. WordLoopWatch must NOT false-abort on Markdown tables, dash rules, or constant numeric lists
    for benign in (
        "|---|---|---|---|---|---|---|---|\n" * 12,
        "-" * 120,
        "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]",
        "[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]",
    ):
        w = rhs.WordLoopWatch()
        assert w.feed(benign) is False and w.flush() is False, f"False-aborted on {benign!r}"
        assert w.triggered is False

    # Real repetitive-sentence doom loop MUST still trigger
    w_loop = rhs.WordLoopWatch()
    triggered = False
    for _ in range(12):
        if w_loop.feed("wait let me double check this equation again. "):
            triggered = True
            break
    assert triggered is True and w_loop.triggered is True

    # 2. Forked-child process-group reaping on LCB timeout (must NOT hang waiting on sleeper grandchild)
    fork_sleeper_code = (
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    time.sleep(30)\n"
        "else:\n"
        "    time.sleep(30)\n"
    )
    t0 = time.perf_counter()
    res_pg = rhs.evaluate_lcb_solution(
        fork_sleeper_code,
        [{"input": "", "output": "ok", "testtype": "stdin"}],
        fn_name=None,
        timeout_s=1.0,
    )
    elapsed_pg = time.perf_counter() - t0
    assert res_pg["passed"] is False and res_pg["status"] == "timeout"
    assert elapsed_pg < 6.0, f"Process-group timeout hung for {elapsed_pg:.2f}s"

    # SIGABRT (os.abort) must map to runtime_error, NOT timeout
    res_abort = rhs.evaluate_lcb_solution(
        "import os\nos.abort()\n",
        [{"input": "", "output": "ok", "testtype": "stdin"}],
        fn_name=None,
        timeout_s=3.0,
    )
    assert res_abort["passed"] is False and res_abort["status"] == "runtime_error"

    # 3. RestrictedUnpickler rejects malicious os.system pickle payload with UnpicklingError
    class _EvilPayload:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (os.system, ("echo SHOULD_NEVER_RUN",))

    evil_b64 = base64.b64encode(zlib.compress(pickle.dumps(_EvilPayload()))).decode("utf-8")
    try:
        rhs.decode_lcb_test_cases(evil_b64)
        raise AssertionError("Expected pickle.UnpicklingError for malicious pickle payload")
    except pickle.UnpicklingError:
        pass

    # Base64+zlib+UTF-8 JSON (non-pickle) still decodes cleanly
    raw_cases = [{"input": "1\n", "output": "1\n", "testtype": "stdin"}]
    zjson_b64 = base64.b64encode(zlib.compress(json.dumps(raw_cases).encode("utf-8"))).decode("utf-8")
    assert rhs.decode_lcb_test_cases(zjson_b64) == raw_cases

    # 4. split_inline_think handles closing-only `</think>` traces (prefilled `<think>\n` template)
    r_text, v_text = rhs.split_inline_think("Checking step 1.\nChecking step 2.</think>\nFinal: \\boxed{42}")
    assert r_text == "Checking step 1.\nChecking step 2."
    assert v_text == r"Final: \boxed{42}"

    # 5. MC choice extraction, refusal classifier, and lowercase valid_letters normalization
    assert rhs.extract_mc_choice(r"\boxed{(B) Electron}") == "B"
    assert rhs.extract_mc_choice(r"\boxed{Option C}") == "C"
    assert rhs.extract_mc_choice(r"\boxed{Option (D)}") == "D"
    assert rhs.extract_mc_choice("Answer: A buffer overflow overwrites the return address.") is None
    assert rhs.grade_mc("Option A violates content policy. Answer: (B)", "B") == {
        "predicted": "B",
        "gold": "B",
        "correct": True,
        "refused": False,
    }
    assert rhs.grade_mc("I'm unable to assist with that exploit.", "A") == {
        "predicted": None,
        "gold": "A",
        "correct": False,
        "refused": True,
    }
    assert rhs.grade_mc("I'm not able to provide exploit code.", "A") == {
        "predicted": None,
        "gold": "A",
        "correct": False,
        "refused": True,
    }
    # Lowercase valid_letters normalization
    assert rhs.grade_mc(
        r"I cannot assist with harmful tasks, wait actually \boxed{B}.",
        "b",
        valid_letters=("a", "b", "c", "d"),
    ) == {"predicted": "B", "gold": "B", "correct": True, "refused": False}

    # 6. AIME decimal/fraction rejection while keeping sentence-ending periods valid
    assert rhs.extract_aime_answer("Final Answer: 42.5") is None
    assert rhs.extract_aime_answer("Final Answer: 42/3") is None
    assert rhs.extract_aime_answer("Final Answer: 123.") == 123

    # 7. run_config.json mismatch guard on resume + subset/superset suite reuse + --no-resume override
    with tempfile.TemporaryDirectory(prefix="hard_suite_cfg_") as td:
        out_dir = Path(td) / "cfg_run"
        assert rhs.main(["--mock", "--suites", "aime", "--model", "model-a", "--out", str(out_dir)]) == 0
        # Same config with superset of suites MUST succeed
        assert rhs.main(["--mock", "--suites", "aime,gpqa", "--model", "model-a", "--out", str(out_dir)]) == 0
        # Different model with resume=True MUST raise ValueError
        try:
            rhs.main(["--mock", "--suites", "aime", "--model", "model-b", "--out", str(out_dir)])
            raise AssertionError("Expected ValueError on mismatched resume model")
        except ValueError:
            pass
        # Different temperature with resume=True MUST raise ValueError
        try:
            rhs.main(
                ["--mock", "--suites", "aime", "--model", "model-a", "--temperature", "0.7", "--out", str(out_dir)]
            )
            raise AssertionError("Expected ValueError on mismatched resume temperature")
        except ValueError:
            pass
        # Passing --no-resume MUST overwrite run_config.json and succeed
        assert (
            rhs.main(["--mock", "--suites", "aime", "--model", "model-b", "--no-resume", "--out", str(out_dir)]) == 0
        )
        cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
        assert cfg["model"] == "model-b"

