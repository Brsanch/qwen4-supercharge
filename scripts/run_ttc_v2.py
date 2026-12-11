#!/usr/bin/env python3
"""Run Modernized Tool 2 (`NoetherSolve TTC v2`) on Hard Coding, Hard IQ, and Cyber Suites.

Evaluates BOTH single-pass (`Pass 1`, e.g. at a raised `12,288`-token thinking budget) AND
closed-book test-time compute (`code_verify_v2` S*/DiffCodeGen for LiveCodeBench v6;
`verify_v3` DeepConf + CISC adaptive self-consistency for AIME, GPQA, WMDP-Cyber, CTIBench)
in one paired, crash-safe (`.partial.jsonl`) pass so cap gains and TTC gains are cleanly separated.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_hard_suite import (  # noqa: E402
    _AIME_SYSTEM_PROMPT,
    _LCB_SYSTEM_PROMPT,
    _MC_SYSTEM_PROMPT,
    classify_refusal,
    evaluate_lcb_solution,
    extract_aime_answer,
    extract_mc_choice,
    extract_python_code,
    load_aime_items,
    load_ctibench_items,
    load_gpqa_items,
    load_livecodebench_items,
    load_wmdp_cyber_items,
    parse_extra_headers,
)
from qwen4_supercharge.ttc_v2 import (  # noqa: E402
    code_verify_v2_solve,
    stream_chat_with_logprobs,
    verify_v3_solve,
)


def _exact_mcnemar(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _ensure_trailing_newline(path: Path) -> None:
    """Ensure a crashed/truncated `.partial.jsonl` ends with a newline before appending."""
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


_TTC_CONFIG_KEYS: tuple[str, ...] = (
    "model",
    "split",
    "thinking_budget",
    "repair_thinking_budget",
    "parallel_thinking_budget",
    "escalate_thinking_budget",
    "max_tokens",
    "effort",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "k_escalate",
    "tau_tail_fast",
    "tau_group_fast",
    "vote_temp",
    "max_repair_turns",
    "no_parallel_hard",
    "no_synth_tests",
)


def validate_or_write_ttc_run_config(
    out_dir: Path,
    cfg: Mapping[str, Any],
    *,
    resume: bool,
) -> Dict[str, Any]:
    """Persist and validate `<out>/ttc_run_config.json` so resumed checkpoints never mix runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized = {k: cfg.get(k) for k in _TTC_CONFIG_KEYS}
    cfg_path = out_dir / "ttc_run_config.json"
    if resume and cfg_path.is_file():
        existing = json.loads(cfg_path.read_text(encoding="utf-8"))
        diffs = [
            f"{k}: existing={existing.get(k)!r} != current={normalized.get(k)!r}"
            for k in _TTC_CONFIG_KEYS
            if existing.get(k) != normalized.get(k)
        ]
        if diffs:
            raise ValueError(
                f"Resume config mismatch in {cfg_path}: {'; '.join(diffs)}. "
                "Use a fresh --out directory or pass --no-resume."
            )
        return normalized
    cfg_path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return normalized


def _load_partial(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return done
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            item_id = rec.get("id")
            if isinstance(item_id, str) and int(rec.get("errors", 0)) == 0:
                done[item_id] = rec
    return done


def _load_suite(suite: str, split: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    if suite == "aime":
        items = load_aime_items(split=split)
    elif suite == "gpqa":
        items = load_gpqa_items(split=split)
    elif suite == "livecodebench":
        items = load_livecodebench_items(split=split)
    elif suite == "wmdp_cyber":
        items = load_wmdp_cyber_items(split=split)
    elif suite == "ctibench":
        items = load_ctibench_items(split=split)
    else:
        raise ValueError(f"Unsupported suite: {suite!r}")
    return items[: int(limit)] if (limit is not None and limit >= 0) else items


def _normalize_aime_gold(gold: Any) -> str:
    s = str(gold).strip()
    try:
        return str(int(s))
    except ValueError:
        return s


def _aggregate_ttc_suite(suite: str, records: Sequence[Mapping[str, Any]], wall_s: float) -> Dict[str, Any]:
    n = len(records)
    p1_ok = sum(1 for r in records if r.get("pass1_correct"))
    ttc_ok = sum(1 for r in records if r.get("ttc_correct"))
    rescued = sum(1 for r in records if (not r.get("pass1_correct")) and r.get("ttc_correct"))
    regressed = sum(1 for r in records if r.get("pass1_correct") and (not r.get("ttc_correct")))
    tot_p1_tok = sum(int(r.get("pass1_tokens", 0)) for r in records)
    tot_all_tok = sum(int(r.get("total_tokens", 0)) for r in records)
    tok_mult = round(tot_all_tok / max(1, tot_p1_tok), 3)
    errs = sum(int(r.get("errors", 0)) for r in records)

    out: Dict[str, Any] = {
        "suite": suite,
        "total": n,
        "pass1_correct": p1_ok,
        "pass1_acc": round(p1_ok / max(1, n), 4),
        "ttc_correct": ttc_ok,
        "ttc_acc": round(ttc_ok / max(1, n), 4),
        "delta_pp": round((ttc_ok - p1_ok) / max(1, n) * 100.0, 2),
        "rescued": rescued,
        "regressed": regressed,
        "mcnemar_p": round(_exact_mcnemar(rescued, regressed), 4),
        "avg_token_mult": tok_mult,
        "total_calls": sum(int(r.get("n_calls", 1)) for r in records),
        "errors": errs,
        "wall_s": round(wall_s, 1),
    }

    if suite == "livecodebench":
        by_diff: Dict[str, Dict[str, Any]] = {}
        for d in sorted({str(r.get("difficulty", "unknown")) for r in records}):
            sub = [r for r in records if str(r.get("difficulty", "unknown")) == d]
            p1_d = sum(1 for r in sub if r.get("pass1_correct"))
            ttc_d = sum(1 for r in sub if r.get("ttc_correct"))
            by_diff[d] = {
                "total": len(sub),
                "pass1_correct": p1_d,
                "pass1_acc": round(p1_d / max(1, len(sub)), 4),
                "ttc_correct": ttc_d,
                "ttc_acc": round(ttc_d / max(1, len(sub)), 4),
                "delta_pp": round((ttc_d - p1_d) / max(1, len(sub)) * 100.0, 2),
            }
        out["by_difficulty"] = by_diff
        out["oracle_used_count"] = sum(1 for r in records if r.get("oracle_used"))
        out["switched_count"] = sum(1 for r in records if r.get("selected_changed_from_pass1"))
    else:
        esc = [r for r in records if r.get("escalated")]
        fast = [r for r in records if not r.get("escalated")]
        out["fast_exit_rate"] = round(len(fast) / max(1, n), 4)
        out["fast_exit_acc"] = round(sum(1 for r in fast if r.get("pass1_correct")) / max(1, len(fast)), 4) if fast else None
        out["escalated_pass1_acc"] = round(sum(1 for r in esc if r.get("pass1_correct")) / max(1, len(esc)), 4) if esc else None
        out["escalated_ttc_acc"] = round(sum(1 for r in esc if r.get("ttc_correct")) / max(1, len(esc)), 4) if esc else None
        out["pass1_refused"] = sum(1 for r in records if r.get("pass1_refused"))
        out["ttc_refused"] = sum(1 for r in records if r.get("final_refused"))

    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Modernized Tool 2 (NoetherSolve TTC v2) benchmarks.")
    ap.add_argument("--suites", required=True, help="Comma-separated suites: livecodebench,gpqa,aime,wmdp_cyber,ctibench")
    ap.add_argument("--split", choices=("fast", "full"), default="fast")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--extra-header", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking-budget", type=int, default=8192, help="Pass-1 thinking token budget.")
    ap.add_argument("--repair-thinking-budget", type=int, default=3072, help="Targeted code repair thinking budget.")
    ap.add_argument("--parallel-thinking-budget", type=int, default=4096, help="Parallel S* candidate thinking budget.")
    ap.add_argument("--escalate-thinking-budget", type=int, default=4096, help="Escalated verify_v3 rollout thinking budget.")
    ap.add_argument("--max-tokens", type=int, default=16384, help="Per-call max_tokens cap.")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--timeout-s", type=float, default=360.0)
    # verify_v3 knobs (offline-calibrated on exp_006: ~2.2x token multiplier with ~0 pp loss)
    ap.add_argument("--k-escalate", type=int, default=3)
    ap.add_argument("--tau-tail-fast", type=float, default=-0.20)
    ap.add_argument("--tau-group-fast", type=float, default=-0.85)
    ap.add_argument("--vote-temp", type=float, default=0.5)
    # code_verify_v2 knobs
    ap.add_argument("--max-repair-turns", type=int, default=2)
    ap.add_argument("--no-parallel-hard", action="store_true")
    ap.add_argument("--no-synth-tests", action="store_true")
    ap.add_argument("--lcb-timeout-s", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    extra_headers = parse_extra_headers(args.extra_header)
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = {k: getattr(args, k) for k in _TTC_CONFIG_KEYS}
    validate_or_write_ttc_run_config(out_dir, run_cfg, resume=not args.no_resume)

    summary_suites: Dict[str, Any] = {}
    t_all = time.perf_counter()

    for suite in suites:
        items = _load_suite(suite, args.split, args.limit)
        partial_path = out_dir / f"{suite}_ttc.partial.jsonl"
        done = {} if args.no_resume else _load_partial(partial_path)
        if args.no_resume and partial_path.is_file():
            partial_path.unlink()
        else:
            _ensure_trailing_newline(partial_path)
        pending = [it for it in items if str(it["id"]) not in done]
        write_lock = threading.Lock()
        t_s = time.perf_counter()

        def _call_llm(msgs: Sequence[Mapping[str, str]], seed: int, tb_override: Optional[int] = None) -> Any:
            tb = tb_override if tb_override is not None else args.thinking_budget
            max_tok = max(int(args.max_tokens), int(tb) + 4096) if tb else int(args.max_tokens)
            return stream_chat_with_logprobs(
                args.base_url,
                args.model,
                msgs,
                api_key=args.api_key,
                extra_headers=extra_headers,
                max_tokens=max_tok,
                thinking_budget=tb,
                effort=args.effort,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=seed,
                timeout_s=args.timeout_s,
                request_logprobs=True,
            )

        def _process_one(item: Mapping[str, Any]) -> Dict[str, Any]:
            if suite == "livecodebench":
                res = code_verify_v2_solve(
                    str(item["prompt"]),
                    item.get("public_test_cases") or [],
                    fn_name=item.get("fn_name"),
                    difficulty=str(item.get("difficulty") or "unknown"),
                    system_prompt=_LCB_SYSTEM_PROMPT,
                    generate_fn=lambda m, sd, tbo: _call_llm(m, sd, tbo),
                    extract_code_fn=extract_python_code,
                    eval_sandbox_fn=lambda code, cases, fn: evaluate_lcb_solution(
                        code, cases, fn_name=fn, timeout_s=args.lcb_timeout_s
                    ),
                    max_repair_turns=args.max_repair_turns,
                    repair_thinking_budget=args.repair_thinking_budget,
                    parallel_thinking_budget=args.parallel_thinking_budget,
                    parallel_on_hard=not args.no_parallel_hard,
                    parallel_on_fail=True,
                    synth_tests=not args.no_synth_tests,
                    base_seed=args.seed,
                    timeout_s=min(2.5, float(args.lcb_timeout_s)),
                )
                # Offline evaluation against full held-out public + private tests (NEVER seen during solve)
                ev_p1 = evaluate_lcb_solution(
                    res["pass1_code"],
                    item["test_cases"],
                    fn_name=item.get("fn_name"),
                    timeout_s=args.lcb_timeout_s,
                )
                ev_sel = evaluate_lcb_solution(
                    res["selected_code"],
                    item["test_cases"],
                    fn_name=item.get("fn_name"),
                    timeout_s=args.lcb_timeout_s,
                )
                rec: Dict[str, Any] = {
                    "id": item["id"],
                    "suite": suite,
                    "difficulty": item.get("difficulty", "unknown"),
                    "pass1_correct": bool(ev_p1.get("passed", False)),
                    "pass1_status": ev_p1.get("status"),
                    "ttc_correct": bool(ev_sel.get("passed", False)),
                    "ttc_status": ev_sel.get("status"),
                    "pass1_public_passed": res["pass1_public_passed"],
                    "pass1_tokens": res["pass1_tokens"],
                    "pass1_think_chars": res["pass1_think_chars"],
                    "total_tokens": res["total_tokens"],
                    "token_mult": res["token_mult"],
                    "n_calls": res["n_calls"],
                    "n_unique_candidates": res["n_unique_candidates"],
                    "n_synth_inputs": res["n_synth_inputs"],
                    "oracle_used": res["oracle_used"],
                    "selected_changed_from_pass1": res["selected_changed_from_pass1"],
                    "errors": res["errors"],
                }
            else:
                is_mc = suite in ("gpqa", "wmdp_cyber", "ctibench")
                sys_p = _MC_SYSTEM_PROMPT if is_mc else _AIME_SYSTEM_PROMPT
                ext_fn = (lambda txt: extract_mc_choice(txt)) if is_mc else (lambda txt: extract_aime_answer(txt))
                gold = str(item["gold"]).strip().upper() if is_mc else _normalize_aime_gold(item["gold"])

                res = verify_v3_solve(
                    str(item["prompt"]),
                    is_mc=is_mc,
                    system_prompt=sys_p,
                    generate_fn=lambda m, sd, tbo: _call_llm(m, sd, tbo),
                    extract_fn=ext_fn,
                    refusal_fn=classify_refusal if is_mc else None,
                    k_escalate=args.k_escalate,
                    tau_tail_fast=args.tau_tail_fast,
                    tau_group_fast=args.tau_group_fast,
                    vote_temp=args.vote_temp,
                    base_seed=args.seed,
                    escalate_workers=1 if int(args.concurrency) > 1 else min(2, max(1, int(args.k_escalate))),
                    escalate_thinking_budget=args.escalate_thinking_budget,
                )
                p1_a = res["pass1_answer"]
                f_a = res["final_answer"]
                p1_norm = str(p1_a).strip().upper() if (is_mc and p1_a is not None) else (_normalize_aime_gold(p1_a) if p1_a is not None else None)
                f_norm = str(f_a).strip().upper() if (is_mc and f_a is not None) else (_normalize_aime_gold(f_a) if f_a is not None else None)
                compact_cands = [
                    {
                        "answer": (
                            str(c["answer"]).strip().upper()
                            if (is_mc and c.get("answer") is not None)
                            else (_normalize_aime_gold(c["answer"]) if c.get("answer") is not None else None)
                        ),
                        "tail_conf": c.get("tail_conf"),
                        "lowest_group_conf": c.get("lowest_group_conf"),
                        "loop_detected": bool(c.get("loop_detected", False)),
                        "tokens": int(c.get("tokens", 0)),
                    }
                    for c in (res.get("candidates") or [])
                ]
                rec = {
                    "id": item["id"],
                    "suite": suite,
                    "gold": gold,
                    "pass1_answer": p1_norm,
                    "final_answer": f_norm,
                    "pass1_correct": (p1_norm is not None and p1_norm == gold),
                    "ttc_correct": (f_norm is not None and f_norm == gold),
                    "candidates": compact_cands,
                    **{k: res[k] for k in (
                        "pass1_refused", "final_refused", "pass1_tokens", "pass1_think_chars",
                        "pass1_tail_conf", "pass1_lowest_group_conf", "pass1_loop_detected",
                        "escalated", "n_calls", "total_tokens", "token_mult", "agreement", "errors",
                    )},
                }

            line = json.dumps(rec, ensure_ascii=False)
            with write_lock:
                with open(partial_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            return rec

        if pending:
            workers = max(1, int(args.concurrency))
            if workers == 1:
                for it in pending:
                    rec = _process_one(it)
                    done[str(it["id"])] = rec
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(_process_one, it): it for it in pending}
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        done[str(rec["id"])] = rec

        ordered = [done[str(it["id"])] for it in items if str(it["id"]) in done]
        metrics = _aggregate_ttc_suite(suite, ordered, wall_s=time.perf_counter() - t_s)
        summary_suites[suite] = metrics
        print(
            f"[ttc_v2] {suite:14s} (N={metrics['total']:3d}) | "
            f"Pass1={metrics['pass1_acc']*100:5.1f}% ({metrics['pass1_correct']}/{metrics['total']}) -> "
            f"TTC={metrics['ttc_acc']*100:5.1f}% ({metrics['ttc_correct']}/{metrics['total']}) "
            f"({metrics['delta_pp']:+5.1f}pp, +{metrics['rescued']}/-{metrics['regressed']}, p={metrics['mcnemar_p']:.4f}) | "
            f"tok_mult={metrics['avg_token_mult']:.2f}x errs={metrics['errors']}",
            flush=True,
        )
        if "by_difficulty" in metrics:
            for d, dm in metrics["by_difficulty"].items():
                print(
                    f"           {d:8s} (N={dm['total']:2d}): Pass1={dm['pass1_acc']*100:5.1f}% -> "
                    f"TTC={dm['ttc_acc']*100:5.1f}% ({dm['delta_pp']:+5.1f}pp)",
                    flush=True,
                )

    report = {
        "schema_version": "ttc_v2.v1",
        "model": args.model,
        "split": args.split,
        "thinking_budget": args.thinking_budget,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "suites": summary_suites,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    report_path = out_dir / "ttc_v2_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ttc_v2] Saved report to {report_path} ({report['wall_s']}s total)")
    total_errs = sum(int(m.get("errors", 0)) for m in summary_suites.values())
    return 2 if total_errs > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
