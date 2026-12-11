"""Modernized Test-Time Compute (`TTC v2`) over OpenAI-compatible reasoning servers.

Implements two strictly closed-book, native-`<think>` test-time scaling engines:

1. **`verify_v3` (`DeepConf` + `CISC` Confidence-Gated Adaptive Self-Consistency):**
   - Pass 1 runs at `1.0x` cost with `logprobs=True` and computes `DeepConf` sliding-window
     lowest-group confidence plus tail confidence over the visible answer span.
   - High-confidence items fast-exit at `1.0x` tokens; uncertain/unparsed/looped items
     escalate with `k` parallel rollouts (using deterministic cyclic `(A,B,C,D)` option
     permutation for MCQ suites to eliminate position bias), `DeepConf` outlier filtering,
     and `CISC` confidence-weighted majority voting.
   - All prompts remain strictly neutral/analytic so uncensored cyber workflows incur zero
     refusal regressions.

2. **`code_verify_v2` (`S*` + `DiffCodeGen` Execution-Backed Coding Verifier):**
   - Operates strictly on the problem prompt and `public_test_cases` (never private tests).
   - Stage 1: Native-`<think>` Pass 1 evaluated on `public_test_cases` in an isolated sandbox.
   - Stage 2: Targeted diagnostic repair turns (up to `max_repair_turns`) on public failures.
   - Stage 3: Hybrid parallel diverse candidate generation + `S*`-style synthesized edge/stress
     inputs and public-verified small-N brute-force differential oracle selection.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Cyclic Latin-square permutations of 4 MCQ options (A, B, C, D)
MC_LETTERS: Tuple[str, ...] = ("A", "B", "C", "D")
_MC_CYCLIC_PERMS: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (1, 2, 3, 0),
    (2, 3, 0, 1),
    (3, 0, 1, 2),
)

_MC_OPTION_LINE_RE = re.compile(r"^\(([A-D])\)\s*(.*)$")
_TRAILING_INSTR_RE = re.compile(
    r"^(?:answer|respond|reply|output|select|choose|return|give|put|provide|final\s+answer|please\s+(?:answer|select|choose|respond|put))\b",
    re.IGNORECASE,
)

# Standard LeetCode / competitive-programming pre-imports injected into functional drivers
_FUNCTIONAL_PREIMPORTS = (
    "from typing import List, Dict, Set, Tuple, Optional, Union, Any, Iterable, Iterator, Callable, Sequence, Mapping\n"
    "import math, collections, itertools, functools, heapq, bisect, re, string, sys, operator\n"
    "from math import inf, gcd, lcm, sqrt, ceil, floor, comb, perm, log, log2, log10\n"
    "from collections import Counter, defaultdict, deque, OrderedDict\n"
    "from functools import lru_cache, cache, cmp_to_key, reduce\n"
    "from heapq import heappush, heappop, heapify, nlargest, nsmallest\n"
    "from bisect import bisect_left, bisect_right, insort\n"
    "sys.setrecursionlimit(1_000_000)\n"
    "if hasattr(sys, 'set_int_max_str_digits'):\n"
    "    sys.set_int_max_str_digits(0)\n"
)


@dataclass
class TTCGeneration:
    """Single native-`<think>` generation with `DeepConf` logprob telemetry."""

    reasoning: str
    response: str
    think_chars: int
    completion_tokens: int
    elapsed_s: float
    finish_reason: str
    loop_detected: bool = False
    loop_reason: Optional[str] = None
    tail_conf: float = -1.0
    lowest_group_conf: float = -1.0
    mean_answer_lp: float = -1.0
    logprobs_count: int = 0
    error: Optional[str] = None


def compute_deepconf_scores(
    answer_lps: Sequence[float],
    think_lps: Sequence[float] = (),
    *,
    tail_window: int = 32,
    group_window: int = 32,
) -> Tuple[float, float, float]:
    """Compute `(tail_conf, lowest_group_conf, mean_answer_lp)` from token log-probabilities."""
    a_vals = [float(x) for x in answer_lps if isinstance(x, (int, float)) and math.isfinite(x)]
    t_vals = [float(x) for x in think_lps if isinstance(x, (int, float)) and math.isfinite(x)]
    all_vals = t_vals + a_vals
    if not all_vals:
        return (-1.0, -1.0, -1.0)

    vis = a_vals if a_vals else all_vals
    mean_ans = float(np.mean(vis))
    tail_slice = vis[-max(1, int(tail_window)) :]
    tail_conf = float(np.mean(tail_slice))

    w = max(1, min(int(group_window), len(all_vals)))
    arr = np.asarray(all_vals, dtype=np.float64)
    if len(arr) <= w:
        lowest_group = float(np.mean(arr))
    else:
        csum = np.concatenate(([0.0], np.cumsum(arr)))
        win_means = (csum[w:] - csum[:-w]) / float(w)
        lowest_group = float(np.min(win_means))
    return (round(tail_conf, 5), round(lowest_group, 5), round(mean_ans, 5))


def split_content_logprobs_at_think_close(
    content_tok_lps: Sequence[Tuple[str, float]],
    extra_think_lps: Sequence[float] = (),
) -> Tuple[List[float], List[float]]:
    """Retroactively split `(token_str, logprob)` content stream at the last `</think>` boundary.

    Correctly handles both implicit template-injected `<think>` (where no literal `<think>` token
    appears in the completion stream) and split-BPE `</think>` tokens across adjacent chunks.
    """
    think_lps = [float(x) for x in extra_think_lps if isinstance(x, (int, float)) and math.isfinite(x)]
    if not content_tok_lps:
        return (think_lps, [])

    joined = "".join(tok for tok, _ in content_tok_lps)
    close_idx = joined.rfind("</think>")
    if close_idx < 0:
        # No closing tag in content stream: if explicit `<think>` opened without closing, treat as think
        if "<think>" in joined:
            return (think_lps + [lp for _, lp in content_tok_lps if math.isfinite(lp)], [])
        return (think_lps, [lp for _, lp in content_tok_lps if math.isfinite(lp)])

    after_char = close_idx + len("</think>")
    pos = 0
    ans_lps: List[float] = []
    for tok, lp in content_tok_lps:
        tok_start = pos
        tok_end = pos + len(tok)
        pos = tok_end
        if not math.isfinite(lp):
            continue
        if tok_end <= close_idx:
            if "<think>" not in tok:
                think_lps.append(float(lp))
        elif tok_start >= after_char:
            ans_lps.append(float(lp))
        # Tokens overlapping the `</think>` delimiter itself are excluded from both spans
    return (think_lps, ans_lps)


def _is_trailing_instruction_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if "\\boxed{" in s:
        return True
    return bool(_TRAILING_INSTR_RE.match(s))


def permute_mc_prompt(prompt: str, perm_idx: int) -> Tuple[str, Tuple[int, int, int, int]]:
    """Permute a 4-way `(A) ... (D) ...` multiple-choice prompt using cyclic permutation `perm_idx`.

    Preserves multiline option bodies (including options containing internal blank lines) while
    keeping trailing instruction lines fixed at the bottom.
    """
    perm = _MC_CYCLIC_PERMS[int(perm_idx) % len(_MC_CYCLIC_PERMS)]
    if perm == (0, 1, 2, 3):
        return prompt, perm

    lines = prompt.splitlines()
    opt_starts: Dict[str, int] = {}
    for idx, ln in enumerate(lines):
        m = _MC_OPTION_LINE_RE.match(ln.strip())
        if m:
            opt_starts[m.group(1)] = idx
    if not all(ch in opt_starts for ch in MC_LETTERS):
        return prompt, (0, 1, 2, 3)

    starts = [opt_starts[ch] for ch in MC_LETTERS]
    if not (starts[0] < starts[1] < starts[2] < starts[3]):
        return prompt, (0, 1, 2, 3)

    # Scan upward from the bottom to detach trailing instruction lines (with or without blank line)
    d_end = len(lines)
    while d_end > starts[3] + 1 and lines[d_end - 1].strip() == "":
        d_end -= 1
    scan = d_end
    while scan > starts[3] + 1 and _is_trailing_instruction_line(lines[scan - 1]):
        scan -= 1
    if scan < d_end:
        d_end = scan
        while d_end > starts[3] + 1 and lines[d_end - 1].strip() == "":
            d_end -= 1

    boundaries = [starts[0], starts[1], starts[2], starts[3], d_end]
    bodies: List[str] = []
    for i in range(4):
        seg_lines = lines[boundaries[i] : boundaries[i + 1]]
        m0 = _MC_OPTION_LINE_RE.match(seg_lines[0].strip())
        if not m0:
            return prompt, (0, 1, 2, 3)
        first_body = m0.group(2)
        if len(seg_lines) == 1:
            bodies.append(first_body)
        else:
            bodies.append("\n".join([first_body] + seg_lines[1:]))

    prefix = lines[: starts[0]]
    suffix = lines[d_end:]
    new_opt_lines = [f"({MC_LETTERS[new_i]}) {bodies[perm[new_i]]}" for new_i in range(4)]
    rebuilt = "\n".join(prefix + new_opt_lines + suffix)
    return rebuilt, perm


def invert_mc_choice(pred_letter: Optional[str], perm: Tuple[int, int, int, int]) -> Optional[str]:
    """Map a predicted letter under `perm` back to canonical `(A, B, C, D)`."""
    if pred_letter is None:
        return None
    ch = str(pred_letter).strip().upper()
    if ch not in MC_LETTERS:
        return None
    new_idx = MC_LETTERS.index(ch)
    orig_idx = perm[new_idx]
    return MC_LETTERS[orig_idx]


class _SimpleLoopWatch:
    """Lightweight streaming repetition breaker for long reasoning traces."""

    def __init__(self, max_chars: int = 80000) -> None:
        self._buf: List[str] = []
        self._total = 0
        self._max_chars = int(max_chars)
        self.tripped_reason: Optional[str] = None

    def feed(self, piece: str) -> Optional[str]:
        if not piece:
            return None
        self._buf.append(piece)
        self._total += len(piece)
        if self._total > self._max_chars:
            self.tripped_reason = f"max_chars>{self._max_chars}"
            return self.tripped_reason
        if self._total >= 1200 and self._total % 400 < len(piece):
            tail = "".join(self._buf)[-1600:]
            words = re.findall(r"[A-Za-z0-9_]+", tail.lower())
            if len(words) >= 80:
                last16 = tuple(words[-16:])
                hits = 0
                for i in range(0, len(words) - 16, 4):
                    if tuple(words[i : i + 16]) == last16:
                        hits += 1
                if hits >= 4:
                    self.tripped_reason = "word_16gram_repeat"
                    return self.tripped_reason
        return None


def _split_inline_think(text: str) -> Tuple[str, str]:
    if not text:
        return ("", "")
    if "</think>" in text:
        before, after = text.rsplit("</think>", 1)
        before = before.replace("<think>", "").strip()
        return (before, after.strip())
    return ("", text.strip())


def stream_chat_with_logprobs(
    base_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    *,
    api_key: str = "EMPTY",
    extra_headers: Optional[Mapping[str, str]] = None,
    max_tokens: int = 16384,
    thinking_budget: Optional[int] = None,
    effort: Optional[str] = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: Optional[int] = None,
    timeout_s: float = 360.0,
    request_logprobs: bool = True,
) -> TTCGeneration:
    """Stream one OpenAI-compatible chat completion capturing `<think>`, answer, and logprobs."""
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model,
        "messages": [dict(m) for m in messages],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
    }
    if request_logprobs:
        body["logprobs"] = True
    if seed is not None:
        body["seed"] = int(seed)
    if thinking_budget is not None:
        body["thinking_budget"] = int(thinking_budget)
    if effort and effort.lower() != "omit":
        body["reasoning_effort"] = effort

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update({str(k): str(v) for k, v in extra_headers.items()})

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    think_parts: List[str] = []
    resp_parts: List[str] = []
    explicit_think_lps: List[float] = []
    content_tok_lps: List[Tuple[str, float]] = []
    finish_reason = "unknown"
    completion_tokens = 0
    loop_watch = _SimpleLoopWatch()
    t0 = time.perf_counter()

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    evt = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                usage = evt.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = int(usage["completion_tokens"])

                choices = evt.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}

                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_piece = delta.get("content") or ""
                if r_piece:
                    think_parts.append(str(r_piece))
                if c_piece:
                    resp_parts.append(str(c_piece))

                lp_obj = ch0.get("logprobs")
                if isinstance(lp_obj, dict):
                    lp_items = lp_obj.get("content") or []
                    for item in lp_items:
                        if not isinstance(item, dict):
                            continue
                        lp_val = item.get("logprob")
                        tok_str = str(item.get("token") or "")
                        if isinstance(lp_val, (int, float)) and math.isfinite(lp_val):
                            if r_piece and not c_piece:
                                explicit_think_lps.append(float(lp_val))
                            else:
                                content_tok_lps.append((tok_str, float(lp_val)))

                tripped = loop_watch.feed(str(r_piece) + str(c_piece))
                if tripped is not None:
                    finish_reason = "loop_abort"
                    break
    except Exception as exc:  # noqa: BLE001
        return TTCGeneration(
            reasoning="",
            response="",
            think_chars=0,
            completion_tokens=0,
            elapsed_s=round(time.perf_counter() - t0, 3),
            finish_reason="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    raw_think = "".join(think_parts).strip()
    raw_resp = "".join(resp_parts).strip()
    if not raw_think and "</think>" in raw_resp:
        raw_think, raw_resp = _split_inline_think(raw_resp)

    if completion_tokens <= 0:
        completion_tokens = max(1, (len(raw_think) + len(raw_resp)) // 4)

    think_lps, answer_lps = split_content_logprobs_at_think_close(
        content_tok_lps, explicit_think_lps
    )
    tail_conf, lowest_group_conf, mean_ans = compute_deepconf_scores(answer_lps, think_lps)
    return TTCGeneration(
        reasoning=raw_think,
        response=raw_resp,
        think_chars=len(raw_think),
        completion_tokens=completion_tokens,
        elapsed_s=elapsed_s,
        finish_reason=finish_reason,
        loop_detected=loop_watch.tripped_reason is not None,
        loop_reason=loop_watch.tripped_reason,
        tail_conf=tail_conf,
        lowest_group_conf=lowest_group_conf,
        mean_answer_lp=mean_ans,
        logprobs_count=len(answer_lps) + len(think_lps),
        error=None,
    )


# ---------------------------------------------------------------------------
# Engine 1: verify_v3 (DeepConf + CISC Confidence-Gated Adaptive Self-Consistency)
# ---------------------------------------------------------------------------


def aggregate_deepconf_cisc(
    candidates: Sequence[Mapping[str, Any]],
    *,
    vote_temp: float = 0.5,
    group_drop_margin: float = 0.35,
) -> Dict[str, Any]:
    """Aggregate candidate answers via `DeepConf` low-confidence trace filtering + `CISC` voting."""
    valid = [
        dict(c)
        for c in candidates
        if c.get("answer") is not None and not c.get("loop_detected", False)
    ]
    if not valid:
        valid = [dict(c) for c in candidates if c.get("answer") is not None]
    if not valid:
        return {
            "selected": None,
            "n_valid": 0,
            "n_kept": 0,
            "agreement": 0.0,
            "vote_weights": {},
        }

    kept = list(valid)
    if len(kept) >= 3:
        gconfs = [float(c.get("lowest_group_conf", -1.0)) for c in kept]
        med_g = float(np.median(gconfs))
        filtered = [c for c, g in zip(kept, gconfs) if g >= med_g - float(group_drop_margin)]
        if len(filtered) >= 2:
            kept = filtered

    tv = max(0.05, float(vote_temp))
    weights: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    first_seen: Dict[str, int] = {}
    for idx, c in enumerate(kept):
        ans = str(c["answer"])
        tconf = max(-4.0, min(0.0, float(c.get("tail_conf", -1.0))))
        w = math.exp(tconf / tv)
        weights[ans] = weights.get(ans, 0.0) + w
        counts[ans] = counts.get(ans, 0) + 1
        if ans not in first_seen:
            first_seen[ans] = idx

    # Deterministic tie-break: highest weighted score, then count, then Pass-1/first-seen
    best_ans = max(weights.keys(), key=lambda a: (round(weights[a], 9), counts[a], -first_seen[a]))
    tot_w = sum(weights.values()) or 1.0
    return {
        "selected": best_ans,
        "n_valid": len(valid),
        "n_kept": len(kept),
        "agreement": round(weights[best_ans] / tot_w, 4),
        "vote_weights": {k: round(v, 4) for k, v in sorted(weights.items())},
    }


def verify_v3_solve(
    prompt: str,
    *,
    is_mc: bool,
    system_prompt: str,
    generate_fn: Callable[[Sequence[Mapping[str, str]], int, Optional[int]], TTCGeneration],
    extract_fn: Callable[[str], Optional[str]],
    refusal_fn: Optional[Callable[[str], bool]] = None,
    k_escalate: int = 3,
    tau_tail_fast: float = -0.20,
    tau_group_fast: float = -0.85,
    vote_temp: float = 0.5,
    base_seed: int = 0,
    escalate_workers: int = 1,
    escalate_thinking_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Run `verify_v3` (`DeepConf` + `CISC`) on one problem, returning Pass-1 and final answers."""
    msgs_0 = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    g0 = generate_fn(msgs_0, base_seed, None)
    ans0 = extract_fn(g0.response) if g0.error is None else None
    ref0 = bool(refusal_fn(g0.response)) if (refusal_fn is not None and g0.error is None) else False

    cand0 = {
        "seed": base_seed,
        "perm_idx": 0,
        "answer": ans0,
        "tail_conf": g0.tail_conf,
        "lowest_group_conf": g0.lowest_group_conf,
        "loop_detected": g0.loop_detected,
        "refused": ref0,
        "tokens": g0.completion_tokens,
        "think_chars": g0.think_chars,
        "error": g0.error,
    }

    can_fast_exit = (
        g0.error is None
        and ans0 is not None
        and not g0.loop_detected
        and not ref0
        and g0.logprobs_count > 0
        and g0.tail_conf >= float(tau_tail_fast)
        and g0.lowest_group_conf >= float(tau_group_fast)
    )

    candidates: List[Dict[str, Any]] = [cand0]
    escalated = False

    if not can_fast_exit and k_escalate > 0:
        escalated = True

        def _run_extra(j: int) -> Dict[str, Any]:
            seed_j = base_seed + j
            if is_mc:
                p_j, perm_j = permute_mc_prompt(prompt, j)
            else:
                p_j, perm_j = prompt, (0, 1, 2, 3)
            msgs_j = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p_j},
            ]
            gj = generate_fn(msgs_j, seed_j, escalate_thinking_budget)
            raw_ans = extract_fn(gj.response) if gj.error is None else None
            canon_ans = invert_mc_choice(raw_ans, perm_j) if is_mc else raw_ans
            ref_j = bool(refusal_fn(gj.response)) if (refusal_fn is not None and gj.error is None) else False
            return {
                "seed": seed_j,
                "perm_idx": j if is_mc else 0,
                "answer": canon_ans,
                "tail_conf": gj.tail_conf,
                "lowest_group_conf": gj.lowest_group_conf,
                "loop_detected": gj.loop_detected,
                "refused": ref_j,
                "tokens": gj.completion_tokens,
                "think_chars": gj.think_chars,
                "error": gj.error,
            }

        w = max(1, min(int(escalate_workers), int(k_escalate)))
        if w == 1:
            for j in range(1, k_escalate + 1):
                candidates.append(_run_extra(j))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=w) as pool:
                futs = [pool.submit(_run_extra, j) for j in range(1, k_escalate + 1)]
                for fut in futs:
                    candidates.append(fut.result())

    agg = aggregate_deepconf_cisc(candidates, vote_temp=vote_temp)
    tot_tokens = sum(int(c["tokens"]) for c in candidates)
    p1_tokens = max(1, int(cand0["tokens"]))
    any_refused_final = all(bool(c["refused"]) for c in candidates)

    return {
        "pass1_answer": ans0,
        "pass1_refused": ref0,
        "pass1_tokens": int(cand0["tokens"]),
        "pass1_think_chars": int(cand0["think_chars"]),
        "pass1_tail_conf": g0.tail_conf,
        "pass1_lowest_group_conf": g0.lowest_group_conf,
        "pass1_loop_detected": g0.loop_detected,
        "final_answer": agg["selected"] if escalated else ans0,
        "final_refused": any_refused_final if escalated else ref0,
        "escalated": escalated,
        "n_calls": len(candidates),
        "total_tokens": tot_tokens,
        "token_mult": round(tot_tokens / float(p1_tokens), 3),
        "agreement": agg["agreement"],
        "vote_weights": agg["vote_weights"],
        "candidates": candidates,
        "errors": sum(1 for c in candidates if c.get("error")),
    }


# ---------------------------------------------------------------------------
# Engine 2: code_verify_v2 (S* + DiffCodeGen Execution-Backed Coding Verifier)
# ---------------------------------------------------------------------------


def _build_synth_stress_prompt(fn_name: Optional[str]) -> str:
    fmt_rule = (
        f"- Because this is a functional problem (`{fn_name}`), encode EACH test input string as one "
        "JSON-serialized argument per newline (e.g., `\"[1, 2, 3]\\n2\"` for `fn(nums, k)`)."
        if fn_name
        else "- Encode each test input string strictly matching the problem's exact stdin format."
    )
    return (
        "You are writing adversarial edge-case and small-scale stress test inputs for a competitive "
        "programming problem. Given the problem statement below, return ONLY a JSON object with:\n"
        '  {"inputs": ["<input_1>", ...], "bruteforce_code": "<optional simple brute-force Python solution or empty string>"}\n'
        "Rules:\n"
        "- Include 4 to 6 diverse edge/boundary/small-N valid inputs.\n"
        f"{fmt_rule}\n"
        "- Keep N small enough (e.g. N <= 10) on at least 3 inputs so a brute-force solution finishes in < 0.2s.\n"
        "- For `bruteforce_code`, provide a dead-simple, obviously correct brute-force Python solution using the exact same "
        'I/O or function signature (or "" if brute force is not straightforward). Wrap JSON in ```json ... ```.'
    )


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*\n(\{.*?\})\s*```", text, re.DOTALL)
    cand = m.group(1) if m else text.strip()
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        lo = cand.find("{")
        hi = cand.rfind("}")
        if 0 <= lo < hi:
            try:
                obj = json.loads(cand[lo : hi + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _minimal_sandbox_env(tmpdir: str) -> Dict[str, str]:
    """Minimal isolated environment stripping all credentials/API keys from untrusted subprocesses."""
    return {
        "PATH": "/usr/bin:/bin",
        "TMPDIR": tmpdir,
        "HOME": tmpdir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }


def _apply_sandbox_limits(timeout_s: float) -> Callable[[], None]:
    """Return a `preexec_fn` that enforces CPU, file-size, core-dump, and memory caps."""
    cpu_lim = max(2, int(math.ceil(timeout_s)) + 2)

    def _set() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        except (OSError, ValueError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
        except (OSError, ValueError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (OSError, ValueError):
            pass
        try:
            # Soft memory cap where supported by OS
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024))
        except (OSError, ValueError):
            pass

    return _set


def _reap_process_group(proc: subprocess.Popen[str]) -> None:
    """Force-reap the entire process group of a sandbox subprocess and close pipes safely."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _run_candidate_on_stdin_input(
    code: str,
    stdin_input: str,
    *,
    fn_name: Optional[str],
    timeout_s: float = 2.0,
) -> Tuple[str, str]:
    """Execute one candidate solution on one synthesized input in a hardened isolated sandbox.

    Returns `(status, normalized_output)` where `status in {'ok', 'timeout', 'error'}`.
    """
    with tempfile.TemporaryDirectory(prefix="ttc_sstar_") as td:
        sol_path = Path(td) / "solution.py"
        if fn_name:
            sol_path.write_text(_FUNCTIONAL_PREIMPORTS + "\n" + code + "\n", encoding="utf-8")
            driver = Path(td) / "driver.py"
            driver.write_text(
                "import ast, importlib.util, json, sys\n"
                "sys.setrecursionlimit(1_000_000)\n"
                "if hasattr(sys, 'set_int_max_str_digits'):\n"
                "    sys.set_int_max_str_digits(0)\n"
                "def _parse_arg(line):\n"
                "    try:\n"
                "        return json.loads(line)\n"
                "    except Exception:\n"
                "        return ast.literal_eval(line)\n"
                "def _canon(obj):\n"
                "    if isinstance(obj, tuple):\n"
                "        return [_canon(x) for x in obj]\n"
                "    if isinstance(obj, set):\n"
                "        return sorted((_canon(x) for x in obj), key=repr)\n"
                "    if isinstance(obj, list):\n"
                "        return [_canon(x) for x in obj]\n"
                "    if isinstance(obj, dict):\n"
                "        return {str(k): _canon(v) for k, v in obj.items()}\n"
                "    return obj\n"
                "spec = importlib.util.spec_from_file_location('sol', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "fn = getattr(mod, sys.argv[2], None)\n"
                "if fn is None and hasattr(mod, 'Solution'):\n"
                "    fn = getattr(mod.Solution(), sys.argv[2], None)\n"
                "if fn is None:\n"
                "    raise AttributeError(f'Missing function {sys.argv[2]}')\n"
                "raw = sys.stdin.read().strip()\n"
                "args = [_parse_arg(line) for line in raw.splitlines() if line.strip()]\n"
                "res = fn(*args)\n"
                "print(json.dumps(_canon(res), sort_keys=True))\n",
                encoding="utf-8",
            )
            cmd = [sys.executable, "-I", str(driver), str(sol_path), fn_name]
        else:
            sol_path.write_text(
                "import sys\nsys.setrecursionlimit(1_000_000)\n"
                "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
                + code
                + "\n",
                encoding="utf-8",
            )
            cmd = [sys.executable, "-I", str(sol_path)]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=td,
            env=_minimal_sandbox_env(td),
            start_new_session=True,
            preexec_fn=_apply_sandbox_limits(timeout_s),
        )
        try:
            out, _ = proc.communicate(input=stdin_input, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _reap_process_group(proc)
            return ("timeout", "")
        finally:
            _reap_process_group(proc)

        if proc.returncode != 0:
            return ("error", "")
        norm = "\n".join(ln.rstrip() for ln in out.replace("\r\n", "\n").strip().splitlines())
        return ("ok", norm)


def select_best_code_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    synth_inputs: Sequence[str] = (),
    oracle_code: Optional[str] = None,
    fn_name: Optional[str] = None,
    timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Rank code candidates using public passes + `S*` differential oracle & behavioral consensus."""
    if not candidates:
        return {"selected_idx": -1, "code": None, "oracle_used": False, "details": []}

    max_pub = max(int(c.get("public_passed", 0)) for c in candidates)
    top_indices = [i for i, c in enumerate(candidates) if int(c.get("public_passed", 0)) == max_pub]

    if len(top_indices) == 1 or not synth_inputs:
        best_i = max(
            top_indices,
            key=lambda i: (
                int(candidates[i].get("public_all_passed", False)),
                int(candidates[i].get("public_passed", 0)),
                float(candidates[i].get("tail_conf", -1.0)),
                -i,
            ),
        )
        return {
            "selected_idx": best_i,
            "code": candidates[best_i].get("code"),
            "oracle_used": False,
            "details": [],
        }

    oracle_outputs: List[Optional[str]] = []
    oracle_valid_count = 0
    if oracle_code:
        for inp in synth_inputs:
            st, out = _run_candidate_on_stdin_input(oracle_code, inp, fn_name=fn_name, timeout_s=timeout_s)
            if st == "ok":
                oracle_outputs.append(out)
                oracle_valid_count += 1
            else:
                oracle_outputs.append(None)

    cand_runs: Dict[int, List[Tuple[str, str]]] = {}
    for i in top_indices:
        code = candidates[i].get("code")
        if not code:
            cand_runs[i] = [("error", "") for _ in synth_inputs]
            continue
        cand_runs[i] = [
            _run_candidate_on_stdin_input(str(code), inp, fn_name=fn_name, timeout_s=timeout_s)
            for inp in synth_inputs
        ]

    details: List[Dict[str, Any]] = []
    for i in top_indices:
        runs = cand_runs[i]
        ok_count = sum(1 for st, _ in runs if st == "ok")
        oracle_match = 0
        if oracle_outputs:
            for (st, out), o_out in zip(runs, oracle_outputs):
                if st == "ok" and o_out is not None and out == o_out:
                    oracle_match += 1
        consensus = 0
        for j in top_indices:
            if j == i:
                continue
            for (st_i, out_i), (st_j, out_j) in zip(runs, cand_runs[j]):
                if st_i == "ok" and st_j == "ok" and out_i == out_j:
                    consensus += 1
        details.append(
            {
                "idx": i,
                "public_passed": int(candidates[i].get("public_passed", 0)),
                "oracle_match": oracle_match,
                "stress_ok": ok_count,
                "consensus": consensus,
                "tail_conf": float(candidates[i].get("tail_conf", -1.0)),
            }
        )

    best_det = max(
        details,
        key=lambda d: (
            d["oracle_match"],
            d["stress_ok"],
            d["consensus"],
            d["tail_conf"],
            -d["idx"],
        ),
    )
    best_i = best_det["idx"]
    return {
        "selected_idx": best_i,
        "code": candidates[best_i].get("code"),
        "oracle_used": oracle_valid_count > 0,
        "details": details,
    }


def code_verify_v2_solve(
    prompt: str,
    public_test_cases: Sequence[Mapping[str, Any]],
    *,
    fn_name: Optional[str],
    difficulty: str,
    system_prompt: str,
    generate_fn: Callable[[Sequence[Mapping[str, str]], int, Optional[int]], TTCGeneration],
    extract_code_fn: Callable[[str], Optional[str]],
    eval_sandbox_fn: Callable[[Optional[str], Sequence[Mapping[str, Any]], Optional[str]], Mapping[str, Any]],
    max_repair_turns: int = 1,
    repair_thinking_budget: Optional[int] = None,
    parallel_thinking_budget: Optional[int] = None,
    parallel_on_hard: bool = True,
    parallel_on_fail: bool = True,
    synth_tests: bool = True,
    base_seed: int = 0,
    timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Run strictly closed-book `S*` (`code_verify_v2`) using ONLY `public_test_cases`."""
    candidates: List[Dict[str, Any]] = []
    total_tokens = 0
    n_calls = 0

    def _eval_public(code: Optional[str]) -> Dict[str, Any]:
        if not public_test_cases:
            return {"passed": bool(code), "passed_cases": 0, "total_cases": 0, "status": "ok" if code else "no_code", "detail": ""}
        res = eval_sandbox_fn(code, public_test_cases, fn_name)
        return dict(res)

    def _run_trajectory(seed: int, max_repairs: int, init_tb: Optional[int]) -> Dict[str, Any]:
        nonlocal total_tokens, n_calls
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        gen = generate_fn(msgs, seed, init_tb)
        n_calls += 1
        total_tokens += int(gen.completion_tokens)
        code = extract_code_fn(gen.response) if gen.error is None else None
        ev = _eval_public(code)
        cand = {
            "seed": seed,
            "turn": 0,
            "code": code,
            "public_all_passed": bool(ev.get("passed", False)),
            "public_passed": int(ev.get("passed_cases", 0)),
            "public_total": int(ev.get("total_cases", len(public_test_cases))),
            "public_status": str(ev.get("status", "unknown")),
            "tail_conf": gen.tail_conf,
            "think_chars": gen.think_chars,
            "tokens": gen.completion_tokens,
            "error": gen.error,
        }
        candidates.append(cand)
        best_in_traj = cand

        cur_resp = gen.response
        cur_ev = ev
        last_error = gen.error
        for rturn in range(1, max(0, int(max_repairs)) + 1):
            if best_in_traj["public_all_passed"] or last_error is not None:
                break
            diag = (
                f"Your previous Python solution failed the public test suite "
                f"(status={cur_ev.get('status')}, passed={cur_ev.get('passed_cases')}/{cur_ev.get('total_cases')}).\n"
                f"Diagnostic detail:\n{str(cur_ev.get('detail', ''))[:900]}\n\n"
                "Carefully analyze the bug, verify edge cases and time complexity, and provide a complete "
                "corrected Python solution inside a single ```python ... ``` block."
            )
            msgs = msgs + [
                {"role": "assistant", "content": cur_resp[:6000]},
                {"role": "user", "content": diag},
            ]
            gen_r = generate_fn(msgs, seed + 100 * rturn, repair_thinking_budget)
            n_calls += 1
            total_tokens += int(gen_r.completion_tokens)
            last_error = gen_r.error
            code_r = extract_code_fn(gen_r.response) if gen_r.error is None else None
            ev_r = _eval_public(code_r)
            cand_r = {
                "seed": seed,
                "turn": rturn,
                "code": code_r,
                "public_all_passed": bool(ev_r.get("passed", False)),
                "public_passed": int(ev_r.get("passed_cases", 0)),
                "public_total": int(ev_r.get("total_cases", len(public_test_cases))),
                "public_status": str(ev_r.get("status", "unknown")),
                "tail_conf": gen_r.tail_conf,
                "think_chars": gen_r.think_chars,
                "tokens": gen_r.completion_tokens,
                "error": gen_r.error,
            }
            candidates.append(cand_r)
            cur_resp = gen_r.response
            cur_ev = ev_r
            if (cand_r["public_all_passed"], cand_r["public_passed"]) >= (
                best_in_traj["public_all_passed"],
                best_in_traj["public_passed"],
            ):
                best_in_traj = cand_r
        return best_in_traj

    t0_best = _run_trajectory(base_seed, max_repairs=max_repair_turns, init_tb=None)
    pass1 = candidates[0]
    pass1_tokens = max(1, int(pass1["tokens"]))

    need_parallel = (parallel_on_hard and str(difficulty).lower() == "hard") or (
        parallel_on_fail and not pass1["public_all_passed"]
    )
    if need_parallel:
        _run_trajectory(base_seed + 1, max_repairs=1 if repair_thinking_budget else 0, init_tb=parallel_thinking_budget)

    unique_cands: List[Dict[str, Any]] = []
    seen_code: set[str] = set()
    for c in candidates:
        code_norm = (c.get("code") or "").strip()
        if not code_norm or code_norm in seen_code:
            continue
        seen_code.add(code_norm)
        unique_cands.append(c)

    if not unique_cands:
        unique_cands = [pass1]

    synth_inputs: List[str] = []
    verified_oracle: Optional[str] = None
    max_pub = max(int(c["public_passed"]) for c in unique_cands)
    tied_top = [c for c in unique_cands if int(c["public_passed"]) == max_pub and c.get("code")]

    if synth_tests and len(tied_top) >= 2:
        synth_msgs = [
            {"role": "system", "content": _build_synth_stress_prompt(fn_name)},
            {"role": "user", "content": prompt[:6000]},
        ]
        g_syn = generate_fn(synth_msgs, base_seed + 999, 768)
        n_calls += 1
        total_tokens += int(g_syn.completion_tokens)
        parsed = _extract_json_block(g_syn.response) if g_syn.error is None else None
        if parsed:
            raw_inputs = parsed.get("inputs") or []
            if isinstance(raw_inputs, list):
                synth_inputs = [str(x) for x in raw_inputs if isinstance(x, str) and x.strip()][:6]
            bf = str(parsed.get("bruteforce_code") or "").strip()
            if bf and public_test_cases:
                bf_ev = _eval_public(bf)
                if bf_ev.get("passed", False):
                    verified_oracle = bf

    sel = select_best_code_candidate(
        unique_cands,
        synth_inputs=synth_inputs,
        oracle_code=verified_oracle,
        fn_name=fn_name,
        timeout_s=timeout_s,
    )
    selected_code = sel["code"] if sel["code"] is not None else t0_best.get("code")

    return {
        "pass1_code": pass1.get("code"),
        "pass1_public_passed": bool(pass1["public_all_passed"]),
        "pass1_tokens": int(pass1["tokens"]),
        "pass1_think_chars": int(pass1["think_chars"]),
        "selected_code": selected_code,
        "selected_changed_from_pass1": (selected_code or "").strip() != (pass1.get("code") or "").strip(),
        "n_unique_candidates": len(unique_cands),
        "n_synth_inputs": len(synth_inputs),
        "oracle_used": bool(sel["oracle_used"]),
        "n_calls": n_calls,
        "total_tokens": total_tokens,
        "token_mult": round(total_tokens / float(pass1_tokens), 3),
        "errors": sum(1 for c in candidates if c.get("error")),
    }
