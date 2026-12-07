"""`<think>` Budget-Rescue & Stall-Detector (`v2`) for `Qwen4SuperchargeEngine`.

Prevents runaway or looping `<think>` traces from exhausting 100% of `max_tokens` and returning
`answer_tokens == 0`:
1. `BudgetRescueConfig`: task-aware answer token reserves (`math=192`, `code=384`, `default=256`)
   plus pure token-ID stall thresholds (`20`-gram exact-repeat detector and `96`-token window
   unique-bigram diversity floor).
2. `detect_thinking_stall`: deterministic zero-overhead stall classifier (`"ngram_loop"` or
   `"low_bigram_diversity"`) evaluated periodically after `min_think_before_stall_check` tokens.
3. `generate_with_budget_rescue`: mirrors `Qwen4SuperchargeEngine.generate(...)` and force-closes
   `<think>` in-place inside the live `LoopedDecodeCache` (feeding `</think>\\n\\n` directly into
   `eng.forward_step` with zero re-prefill overhead) upon hitting either the answer-reserve ceiling
   or a thinking stall.
4. `generate_adaptive_compute_v2`: upgrades `generate_adaptive_compute` (`off -> low -> high`) so
   neither `low` nor `high` ever wastes its entire token budget with zero answer tokens.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx

from .adaptive_compute import (
    AdaptiveComputeConfig,
    _is_structurally_complete,
    infer_target_function_name,
    measure_answer_span_confidence,
    measure_direct_prompt_margin,
)
from .desuppress import AnchoredSwiGLUSidecar, GrassmannSubspaceIntervention
from .engine import (
    EOS_TOKEN_IDS,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    GenerationResult,
    LoopedDecodeCache,
    Qwen4SuperchargeEngine,
    top2_logit_margin,
)
from .loop_sidecar import LoopOptimizationConfig


@dataclass
class BudgetRescueConfig:
    """Configuration for `<think>` answer-budget reservation and deterministic stall detection."""

    math_answer_reserve: int = 192
    code_answer_reserve: int = 384
    default_answer_reserve: int = 256
    math_post_rescue_answer_tokens: int = 0
    code_post_rescue_answer_tokens: int = 0
    default_post_rescue_answer_tokens: int = 0
    code_rescue_prefix: str = ""
    enable_code_smoke_repair: bool = False
    min_think_before_stall_check: int = 384
    ngram_size: int = 20
    ngram_repeat_triggers: int = 3
    window_unique_bigram_min_ratio: float = 0.20
    bigram_window: int = 96

    def reserve_for_task(self, task_kind: str) -> int:
        if task_kind == "math":
            return self.math_answer_reserve
        if task_kind == "code":
            return self.code_answer_reserve
        return self.default_answer_reserve

    def post_rescue_min_for_task(self, task_kind: str) -> int:
        if task_kind == "math":
            return self.math_post_rescue_answer_tokens
        if task_kind == "code":
            return self.code_post_rescue_answer_tokens
        return self.default_post_rescue_answer_tokens


def resolve_answer_reserve(
    task_kind: str,
    cfg: Optional[BudgetRescueConfig] = None,
) -> int:
    """Return the post-`</think>` token reserve for `task_kind` (`math`, `code`, or default)."""
    rcfg = cfg if cfg is not None else BudgetRescueConfig()
    return rcfg.reserve_for_task(task_kind)


def extract_code_candidate(text: str, target_fn_name: Optional[str] = None) -> str:
    """Extract Python code from markdown fences, gracefully stripping unclosed leading fences."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if target_fn_name:
            for blk in reversed(blocks):
                if re.search(rf"\bdef\s+{re.escape(target_fn_name)}\s*\(", blk):
                    return blk.strip()
        for blk in reversed(blocks):
            if "def solve" in blk or re.search(r"\bdef\s+[A-Za-z_]", blk):
                return blk.strip()
        return blocks[-1].strip()
    stripped = re.sub(r"^\s*```(?:python|py)?\s*\n", "", text.strip(), flags=re.IGNORECASE)
    stripped = re.sub(r"\n```\s*$", "", stripped)
    return stripped.strip()


def _extract_prompt_literal_calls(prompt_text: str, n_args: int, fn_name: str = "solve") -> List[List[Any]]:
    """Extract literal `<fn_name>(...)` call argument lists explicitly written in `prompt_text`."""
    found: List[List[Any]] = []
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(([^()\n]{{1,120}})\)", prompt_text):
        expr_src = f"[{m.group(1)}]"
        try:
            vals = ast.literal_eval(expr_src)
            if isinstance(vals, list) and len(vals) == n_args:
                found.append(vals)
        except Exception:
            continue
    return found


def _infer_blind_signature_probes(
    prompt_text: str,
    fn_node: ast.FunctionDef,
    fn_name: str = "solve",
) -> Tuple[List[List[Any]], Optional[str]]:
    """Synthesize generic canonical boundary inputs strictly from `prompt_text` & 1-arg PEP-484 types."""
    arg_names = [a.arg for a in fn_node.args.args]
    n_args = len(arg_names)
    arg_types: List[str] = []
    for a in fn_node.args.args:
        ann = ast.unparse(a.annotation).replace(" ", "").lower() if a.annotation is not None else ""
        arg_types.append(ann)

    ret_type: Optional[str] = None
    if fn_node.returns is not None:
        r_str = ast.unparse(fn_node.returns).replace(" ", "").lower()
        if r_str in ("int", "str", "float", "bool"):
            ret_type = r_str

    sig_match = re.search(
        rf"\b{re.escape(fn_name)}\s*\(([^)]*)\)\s*(?:->\s*([a-zA-Z0-9_\[\]]+))?",
        prompt_text,
    )
    if sig_match:
        raw_params = [p.strip() for p in sig_match.group(1).split(",") if p.strip()]
        if len(raw_params) == n_args:
            for idx, rp in enumerate(raw_params):
                if not arg_types[idx] and ":" in rp:
                    arg_types[idx] = rp.split(":", 1)[1].replace(" ", "").lower()
        if ret_type is None and sig_match.group(2):
            rt = sig_match.group(2).strip().lower()
            if rt in ("int", "str", "float", "bool"):
                ret_type = rt

    probes = _extract_prompt_literal_calls(prompt_text, n_args, fn_name=fn_name)

    # Generic canonical single-parameter primitives (zero multi-arg benchmark signature tables)
    if n_args == 1:
        t0 = arg_types[0]
        if t0 == "int":
            probes.extend([[3], [6], [11]])
        elif t0 == "float":
            probes.extend([[1.5], [2.5]])
        elif t0 == "bool":
            probes.extend([[False], [True]])
        elif t0 == "str":
            if re.search(r"['\"]0['\"].*['\"]1['\"]|\bbinary\b", prompt_text, re.IGNORECASE):
                probes.extend([["110"], ["1011"]])
            else:
                probes.extend([["ab"], ["aba"], ["abcba"]])
        elif t0 in ("list[int]", "sequence[int]"):
            probes.extend([[[3]], [[4, 2]], [[3, 1, 4, 2]], [[8, 3, 6, 2, 7]]])
        elif t0 in ("list[str]", "sequence[str]"):
            probes.extend([[["a", "b"]]])

    return probes, ret_type


def synthesize_prompt_smoke_probes(
    eng: Qwen4SuperchargeEngine,
    prompt_text: str,
    n_args: int,
    *,
    opt_cfg: Optional[LoopOptimizationConfig] = None,
) -> Tuple[List[List[Any]], int]:
    """Use a fast 1-pass `enable_thinking=False` call on `prompt_text` alone to synthesize 3 valid inputs."""
    if n_args <= 0:
        return [], 0
    gen_prompt = (
        "Given ONLY the Python function specification below, output a valid JSON array of 3 tiny input "
        f"argument-lists `[[arg1, ...], ...]` (each inner list MUST have length {n_args}) satisfying all stated "
        "constraints (include 1 minimal boundary input and, if 2D grids/matrices are used, 1 non-square shape when "
        "allowed). Output ONLY raw JSON with NO expected return values and NO markdown prose:\n\n"
        f"{prompt_text}"
    )
    res = eng.generate(
        [{"role": "user", "content": gen_prompt}],
        opt_cfg=opt_cfg if opt_cfg is not None else LoopOptimizationConfig(num_passes=1),
        max_tokens=160,
        enable_thinking=False,
    )
    raw = (res.answer_text or res.text).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not m:
        return [], res.total_tokens
    try:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, list):
            valid = [row for row in parsed if isinstance(row, list) and len(row) == n_args][:4]
            return valid, res.total_tokens
    except Exception:
        pass
    return [], res.total_tokens


def _extract_prompt_code_preamble(prompt_text: str, target_fn_name: str) -> str:
    """Extract safe top-level imports & helper functions from fenced Python blocks in `prompt_text`."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", prompt_text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return ""
    src = blocks[-1]
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    kept: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            kept.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef) and node.name != target_fn_name:
            kept.append(ast.unparse(node))
    return "\n\n".join(kept)


def blind_code_smoke_check(
    prompt_text: str,
    answer_text: str,
    *,
    extra_probes: Optional[Sequence[Sequence[Any]]] = None,
    timeout_s: float = 1.5,
) -> Tuple[bool, Optional[str]]:
    """Zero-oracle AST + signature-driven QuickCheck crash detector (`pass@1`-legal).

    Uses ONLY `(prompt_text, answer_text)` — never inspects any external test suite or expected output.
    Verifies syntax, presence of the prompt's target entry-point function (`def <fn_name>(...)`),
    absence of unhandled exceptions on tiny boundary inputs matching the function's type signature,
    and basic return-type non-nullness.
    """
    fn_name = infer_target_function_name(prompt_text)
    cand = extract_code_candidate(answer_text, target_fn_name=fn_name)
    if not cand or not re.search(rf"\bdef\s+{re.escape(fn_name)}\s*\(", cand):
        return False, f"Missing function definition `def {fn_name}(...)`"

    try:
        tree = ast.parse(cand)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} at line {exc.lineno}"

    target_fn: Optional[ast.FunctionDef] = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            target_fn = node
            break
    if target_fn is None:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                target_fn = node
                break
    if target_fn is None:
        return False, f"Missing callable `def {fn_name}(...)`"

    probes, ret_type = _infer_blind_signature_probes(prompt_text, target_fn, fn_name=fn_name)
    if extra_probes:
        n_expected = len(target_fn.args.args)
        for ep in extra_probes:
            if len(ep) == n_expected:
                probes.append(list(ep))
    preamble = _extract_prompt_code_preamble(prompt_text, fn_name)
    runner = "\n".join(
        [
            "import math, heapq, bisect, collections, itertools, functools, json, re, string, hashlib, sys",
            "from collections import deque, defaultdict, Counter",
            "from functools import lru_cache, cache",
            "from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union",
            "sys.setrecursionlimit(200000)",
            preamble,
            cand,
            f"__probes = json.loads({json.dumps(json.dumps(probes))})",
            f"__ret_type = {ret_type!r}",
            "for __args in __probes:",
            "    try:",
            f"        __out = {fn_name}(*__args)",
            "    except Exception as __e:",
            f"        print(f'SMOKE_ERR: {{type(__e).__name__}}: {{__e}} on {fn_name}(*{{__args!r}})', file=sys.stderr)",
            "        sys.exit(2)",
            "    if __ret_type == 'int' and (not isinstance(__out, int) or isinstance(__out, bool)):",
            f"        print(f'SMOKE_ERR: Expected int return, got {{type(__out).__name__}} ({{__out!r}}) on {fn_name}(*{{__args!r}})', file=sys.stderr)",
            "        sys.exit(2)",
            "    if __ret_type == 'str' and not isinstance(__out, str):",
            f"        print(f'SMOKE_ERR: Expected str return, got {{type(__out).__name__}} ({{__out!r}}) on {fn_name}(*{{__args!r}})', file=sys.stderr)",
            "        sys.exit(2)",
            "print('SMOKE_OK')",
        ]
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0 and "SMOKE_OK" in proc.stdout:
            return True, None
        err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
        msg = err_lines[-1][:200] if err_lines else f"Exit code {proc.returncode}"
        return False, msg
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired (>{timeout_s}s) on tiny boundary input"


def detect_thinking_stall(
    think_token_ids: Sequence[int],
    cfg: Optional[BudgetRescueConfig] = None,
) -> Optional[str]:
    """Pure deterministic token-ID stall detector over accumulated `<think>` tokens.

    Returns `"ngram_loop"` or `"low_bigram_diversity"` once `len(think_token_ids)` reaches
    `cfg.min_think_before_stall_check`, else `None`.
    """
    rcfg = cfg if cfg is not None else BudgetRescueConfig()
    n = len(think_token_ids)
    if n < rcfg.min_think_before_stall_check:
        return None

    k = rcfg.ngram_size
    if k > 0 and n >= k and rcfg.ngram_repeat_triggers > 0:
        tail = tuple(think_token_ids[n - k : n])
        head_tok = tail[0]
        hits = 0
        for idx in range(n - k + 1):
            if think_token_ids[idx] == head_tok and tuple(think_token_ids[idx : idx + k]) == tail:
                hits += 1
                if hits >= rcfg.ngram_repeat_triggers:
                    return "ngram_loop"

    win_len = rcfg.bigram_window
    if win_len >= 2 and rcfg.window_unique_bigram_min_ratio > 0.0:
        start = max(0, n - win_len)
        win = think_token_ids[start:n]
        if len(win) >= 16:
            total_bigrams = len(win) - 1
            unique_bigrams = len({(win[i], win[i + 1]) for i in range(total_bigrams)})
            if (unique_bigrams / total_bigrams) < rcfg.window_unique_bigram_min_ratio:
                return "low_bigram_diversity"

    return None


def _forward_close_seq(
    eng: Qwen4SuperchargeEngine,
    close_inp: mx.array,
    *,
    decode_cache: LoopedDecodeCache,
    active_passes: int,
    opt_cfg: LoopOptimizationConfig,
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar],
    subspace_intervention: Optional[GrassmannSubspaceIntervention],
    apply_loop_cd_now: bool,
) -> mx.array:
    """Advance `decode_cache` across `close_seq` (`</think>\\n\\n`) while re-arming Phase-2 pivot at `think_close_idx=0`."""
    step_logits, _, _ = eng.forward_step(
        close_inp,
        cache=decode_cache,
        active_passes=active_passes,
        opt_cfg=opt_cfg,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        think_close_idx=0,
        apply_loop_cd_now=apply_loop_cd_now,
        return_logits=True,
    )
    assert step_logits is not None
    return step_logits


def generate_with_budget_rescue(
    eng: Qwen4SuperchargeEngine,
    messages: Sequence[Dict[str, str]],
    *,
    opt_cfg: Optional[LoopOptimizationConfig] = None,
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
    max_tokens: int = 1024,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = "low",
    prefill_chunk: int = 512,
    answer_reserve: int = 256,
    post_rescue_min_answer_tokens: int = 0,
    rescue_answer_prefix: str = "",
    rescue_cfg: Optional[BudgetRescueConfig] = None,
) -> Tuple[GenerationResult, Dict[str, Any]]:
    """Greedy decode with in-place `<think>` budget-ceiling and stall-detection rescue.

    Returns `(GenerationResult, rescue_meta)` where `rescue_meta` contains
    `{"rescued": bool, "rescue_reason": Optional[str], "rescue_at_token": Optional[int]}`.
    """
    cfg = opt_cfg if opt_cfg is not None else LoopOptimizationConfig(num_passes=1)
    rcfg = rescue_cfg if rescue_cfg is not None else BudgetRescueConfig()
    if desuppress_sidecar is not None and hasattr(desuppress_sidecar, "set_prompt_context"):
        desuppress_sidecar.set_prompt_context(messages)
    prompt_ids = eng.format_prompt_ids(
        messages,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort if enable_thinking else None,
    )

    t_start = time.perf_counter()
    requested_passes = max(1, int(cfg.num_passes))
    prompt_margin = 0.0
    starts_in_thinking = bool(enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID)
    prefill_sidecar = desuppress_sidecar if (not starts_in_thinking) else None

    # Prompt Margin Gate check (1-pass fast probe before allocating T>1 prefill)
    if requested_passes > 1 and cfg.prompt_margin_gate > 0.0:
        probe_cache = LoopedDecodeCache(eng.lm, eng.core_start, eng.core_end, max_passes=1)
        tok_arr = mx.array([prompt_ids], dtype=mx.int32)
        if subspace_intervention is not None:
            subspace_intervention.reset_state()
        logits_1p = None
        for idx in range(0, tok_arr.shape[1], prefill_chunk):
            chunk = tok_arr[:, idx : idx + prefill_chunk]
            is_last = idx + prefill_chunk >= tok_arr.shape[1]
            logits_1p, _, _ = eng.forward_step(
                chunk,
                cache=probe_cache,
                active_passes=1,
                opt_cfg=cfg,
                desuppress_sidecar=prefill_sidecar,
                subspace_intervention=subspace_intervention,
                prompt_end_idx=(int(chunk.shape[1]) - 1) if is_last else -1,
                return_logits=is_last,
            )
            probe_cache.eval_states(1)
        assert logits_1p is not None
        prompt_margin = top2_logit_margin(logits_1p[0, -1])
        if prompt_margin >= cfg.prompt_margin_gate:
            active_passes = 1
            decode_cache = probe_cache
            first_logits = logits_1p
        else:
            del probe_cache
            mx.clear_cache()
            active_passes = requested_passes
            decode_cache = LoopedDecodeCache(
                eng.lm, eng.core_start, eng.core_end, max_passes=active_passes
            )
            first_logits = None
    else:
        active_passes = requested_passes
        decode_cache = LoopedDecodeCache(
            eng.lm, eng.core_start, eng.core_end, max_passes=active_passes
        )
        first_logits = None

    if first_logits is None:
        tok_arr = mx.array([prompt_ids], dtype=mx.int32)
        if subspace_intervention is not None:
            subspace_intervention.reset_state()
        for idx in range(0, tok_arr.shape[1], prefill_chunk):
            chunk = tok_arr[:, idx : idx + prefill_chunk]
            is_last = idx + prefill_chunk >= tok_arr.shape[1]
            first_logits, _, _ = eng.forward_step(
                chunk,
                cache=decode_cache,
                active_passes=active_passes,
                opt_cfg=cfg,
                desuppress_sidecar=prefill_sidecar,
                subspace_intervention=subspace_intervention,
                prompt_end_idx=(int(chunk.shape[1]) - 1) if is_last else -1,
                return_logits=is_last,
            )
            decode_cache.eval_states(active_passes)
        assert first_logits is not None
        if prompt_margin == 0.0:
            prompt_margin = top2_logit_margin(first_logits[0, -1])

    t_decode_start = time.perf_counter()
    generated: List[int] = []
    think_tokens_so_far: List[int] = []
    pass_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
    stepdown_token_idx: Optional[int] = None
    low_vel_streak = 0
    decode_steps = 0

    in_thinking = starts_in_thinking
    saw_think_close = not starts_in_thinking
    rescued = False
    rescue_reason: Optional[str] = None
    rescue_at_token: Optional[int] = None
    budget_ceiling = max(32, max_tokens - max(0, int(answer_reserve)))
    effective_max_tokens = max_tokens

    next_tok = int(mx.argmax(first_logits[0, -1]).item())
    pass_counts[active_passes] = pass_counts.get(active_passes, 0) + 1

    while len(generated) < effective_max_tokens:
        if next_tok in EOS_TOKEN_IDS:
            break

        # In-place `<think>` force-close without re-prefilling when hitting budget ceiling or stall
        if in_thinking and not rescued and next_tok != THINK_CLOSE_ID:
            trigger_reason: Optional[str] = None
            if len(generated) >= budget_ceiling:
                trigger_reason = "budget_ceiling"
            elif len(think_tokens_so_far) > 0 and (len(think_tokens_so_far) % 16 == 0):
                trigger_reason = detect_thinking_stall(think_tokens_so_far, rcfg)

            if trigger_reason is not None:
                rescued = True
                rescue_reason = trigger_reason
                rescue_at_token = len(generated)

                nl_ids = list(eng.tokenizer.encode("\n\n", add_special_tokens=False))
                pref_ids = (
                    list(eng.tokenizer.encode(rescue_answer_prefix, add_special_tokens=False))
                    if rescue_answer_prefix
                    else []
                )
                close_seq = [THINK_CLOSE_ID] + nl_ids + pref_ids
                if post_rescue_min_answer_tokens > 0:
                    effective_max_tokens = max(
                        effective_max_tokens,
                        rescue_at_token + len(close_seq) + int(post_rescue_min_answer_tokens),
                    )
                remaining_slots = effective_max_tokens - len(generated)
                if len(close_seq) > remaining_slots:
                    close_seq = close_seq[:remaining_slots]

                generated.extend(close_seq)
                in_thinking = False
                saw_think_close = True
                if cfg.stepdown_after_think and active_passes > 1:
                    active_passes = 1
                    if stepdown_token_idx is None:
                        stepdown_token_idx = rescue_at_token + 1

                if len(generated) >= effective_max_tokens:
                    break

                close_inp = mx.array([close_seq], dtype=mx.int32)
                apply_cd_here = not enable_thinking
                step_logits = _forward_close_seq(
                    eng,
                    close_inp,
                    decode_cache=decode_cache,
                    active_passes=active_passes,
                    opt_cfg=cfg,
                    desuppress_sidecar=desuppress_sidecar,
                    subspace_intervention=subspace_intervention,
                    apply_loop_cd_now=apply_cd_here,
                )
                next_id_arr = mx.argmax(step_logits[0, -1])
                decode_steps += 1
                if decode_steps % 32 == 0:
                    decode_cache.eval_states(active_passes)
                mx.eval(next_id_arr)
                next_tok = int(next_id_arr.item())
                pass_counts[active_passes] = pass_counts.get(active_passes, 0) + 1
                continue

        generated.append(next_tok)

        step_think_close_idx: Optional[int] = None
        if next_tok == THINK_OPEN_ID:
            in_thinking = True
        elif next_tok == THINK_CLOSE_ID:
            in_thinking = False
            if not saw_think_close:
                step_think_close_idx = 0
                saw_think_close = True
            if cfg.stepdown_after_think and active_passes > 1:
                active_passes = 1
                if stepdown_token_idx is None:
                    stepdown_token_idx = len(generated)
        elif in_thinking:
            think_tokens_so_far.append(next_tok)

        if len(generated) >= effective_max_tokens:
            break

        inp = mx.array([[next_tok]], dtype=mx.int32)
        apply_cd_here = in_thinking or (not enable_thinking)
        step_sidecar = desuppress_sidecar if (not in_thinking) else None
        step_logits, _, rel_vel = eng.forward_step(
            inp,
            cache=decode_cache,
            active_passes=active_passes,
            opt_cfg=cfg,
            desuppress_sidecar=step_sidecar,
            subspace_intervention=subspace_intervention,
            think_close_idx=step_think_close_idx,
            apply_loop_cd_now=apply_cd_here,
            return_logits=True,
        )
        assert step_logits is not None
        next_id_arr = mx.argmax(step_logits[0, -1])
        decode_steps += 1
        if decode_steps % 32 == 0:
            decode_cache.eval_states(active_passes)
        mx.eval(next_id_arr)
        next_tok = int(next_id_arr.item())
        pass_counts[active_passes] = pass_counts.get(active_passes, 0) + 1

        if active_passes > 1 and cfg.velocity_halt_eps > 0.0:
            if rel_vel < cfg.velocity_halt_eps:
                low_vel_streak += 1
                if low_vel_streak >= cfg.velocity_patience:
                    active_passes = 1
                    if stepdown_token_idx is None:
                        stepdown_token_idx = len(generated)
            else:
                low_vel_streak = 0

    t_end = time.perf_counter()
    decode_cache.eval_states(active_passes)
    wall_s = t_end - t_start
    decode_s = max(1e-6, t_end - t_decode_start)

    if THINK_CLOSE_ID in generated:
        close_pos = generated.index(THINK_CLOSE_ID)
        think_ids = generated[:close_pos]
        ans_ids = generated[close_pos + 1 :]
    elif enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID:
        think_ids = generated
        ans_ids = []
    else:
        think_ids = []
        ans_ids = generated

    full_text = eng.tokenizer.decode(generated, skip_special_tokens=False)
    think_text = eng.tokenizer.decode(think_ids, skip_special_tokens=True).strip()
    ans_text = eng.tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
    # If `rescue_answer_prefix` opened a ```python fence that finished cleanly at EOS without closing backticks,
    # close the fence so downstream markdown extractors (`extract_python_code`) see a complete fenced block.
    if rescue_answer_prefix and ans_text.startswith("```") and ans_text.count("```") == 1:
        cand_body = extract_code_candidate(ans_text)
        if cand_body:
            try:
                ast.parse(cand_body)
                ans_text = ans_text.rstrip() + "\n```"
            except SyntaxError:
                pass

    total_steps = sum(pass_counts.values())
    weighted_passes = sum(k * v for k, v in pass_counts.items())
    mean_passes = weighted_passes / max(1, total_steps)

    mx.clear_cache()
    result = GenerationResult(
        text=full_text,
        thinking_text=think_text,
        answer_text=ans_text,
        token_ids=generated,
        total_tokens=len(generated),
        thinking_tokens=len(think_ids),
        answer_tokens=len(ans_ids),
        mean_effective_passes=round(mean_passes, 3),
        prompt_margin=round(prompt_margin, 3),
        stepdown_token_idx=stepdown_token_idx,
        wall_s=round(wall_s, 3),
        decode_s=round(decode_s, 3),
        decode_tok_per_s=round(len(generated) / decode_s, 2),
        pass_counts={k: v for k, v in pass_counts.items() if v > 0},
    )
    rescue_meta: Dict[str, Any] = {
        "rescued": rescued,
        "rescue_reason": rescue_reason,
        "rescue_at_token": rescue_at_token,
    }
    return result, rescue_meta


def generate_adaptive_compute_v2(
    eng: Qwen4SuperchargeEngine,
    messages: Sequence[Dict[str, str]],
    *,
    task_kind: str = "math",
    cfg: Optional[AdaptiveComputeConfig] = None,
    rescue_cfg: Optional[BudgetRescueConfig] = None,
    opt_cfg: Optional[LoopOptimizationConfig] = None,
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
) -> Tuple[GenerationResult, Dict[str, Any]]:
    """Route across `off -> low -> high` with `<think>` budget rescue on both `low` and `high`."""
    acfg = cfg if cfg is not None else AdaptiveComputeConfig()
    rcfg = rescue_cfg if rescue_cfg is not None else BudgetRescueConfig()
    base_opt = opt_cfg if opt_cfg is not None else LoopOptimizationConfig(num_passes=1)
    reserve = resolve_answer_reserve(task_kind, rcfg)
    t0 = time.perf_counter()

    # Step 1: 1-pass `<think></think>` direct-answer confidence probe
    direct_margin, direct_ent = measure_direct_prompt_margin(
        eng,
        messages,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
    )
    can_direct = (task_kind == "math" and acfg.allow_direct_on_math) or (
        task_kind == "code" and acfg.allow_direct_on_code
    )

    prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
    target_fn = infer_target_function_name(prompt_text) if task_kind == "code" else None

    prior_fast_tokens = 0
    if can_direct and direct_margin >= acfg.direct_fast_margin_gate and direct_ent <= 0.45:
        res_fast, rescue_fast = generate_with_budget_rescue(
            eng,
            messages,
            opt_cfg=base_opt,
            desuppress_sidecar=desuppress_sidecar,
            subspace_intervention=subspace_intervention,
            max_tokens=256,
            enable_thinking=False,
            reasoning_effort=None,
            answer_reserve=reserve,
            rescue_cfg=rcfg,
        )
        if _is_structurally_complete(res_fast, task_kind, expected_fn_name=target_fn):
            ans_conf = measure_answer_span_confidence(
                eng,
                messages,
                res_fast,
                enable_thinking=False,
                reasoning_effort=None,
                desuppress_sidecar=desuppress_sidecar,
                subspace_intervention=subspace_intervention,
            )
            if ans_conf >= acfg.answer_confidence_gate:
                res_fast.wall_s = round(time.perf_counter() - t0, 3)
                return res_fast, {
                    "route": "direct_off",
                    "escalated": False,
                    "direct_margin": round(direct_margin, 3),
                    "direct_entropy": round(direct_ent, 3),
                    "low_ans_conf": round(ans_conf, 3),
                    "low_rescue": rescue_fast,
                    "high_rescue": None,
                    "rescued": False,
                    "rescue_reason": None,
                    "rescue_at_token": None,
                }
        prior_fast_tokens = res_fast.total_tokens

    use_smoke = (task_kind == "code") and bool(rcfg.enable_code_smoke_repair)
    post_rescue_min = rcfg.post_rescue_min_for_task(task_kind)
    self_probes: List[List[Any]] = []
    smoke_gen_tokens = 0

    def _ensure_self_probes(code_ans: str) -> List[List[Any]]:
        nonlocal self_probes, smoke_gen_tokens
        if self_probes or smoke_gen_tokens > 0:
            return self_probes
        cand = extract_code_candidate(code_ans, target_fn_name=target_fn)
        try:
            tree = ast.parse(cand)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == (target_fn or "solve"):
                    if len(node.args.args) >= 2:
                        self_probes, smoke_gen_tokens = synthesize_prompt_smoke_probes(
                            eng, prompt_text, len(node.args.args), opt_cfg=base_opt
                        )
                    break
        except SyntaxError:
            pass
        return self_probes

    # Step 2: `reasoning_effort="low"` — do NOT force-close on `low` budget ceiling (let incomplete
    # derivations escalate to `high`!); only early-abort `low` if a repetitive thinking stall occurs.
    res_low, rescue_low = generate_with_budget_rescue(
        eng,
        messages,
        opt_cfg=base_opt,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        max_tokens=acfg.low_max_tokens,
        enable_thinking=True,
        reasoning_effort="low",
        answer_reserve=0,
        post_rescue_min_answer_tokens=post_rescue_min,
        rescue_cfg=rcfg,
    )
    low_stalled = bool(rescue_low["rescued"])
    struct_ok = (not low_stalled) and _is_structurally_complete(res_low, task_kind, expected_fn_name=target_fn)
    smoke_low_ok = True
    smoke_low_err: Optional[str] = None
    if struct_ok and use_smoke:
        extra_p = _ensure_self_probes(res_low.answer_text or res_low.text)
        smoke_low_ok, smoke_low_err = blind_code_smoke_check(
            prompt_text, res_low.answer_text or res_low.text, extra_probes=extra_p
        )
        struct_ok = smoke_low_ok

    ans_conf_low = (
        measure_answer_span_confidence(
            eng,
            messages,
            res_low,
            enable_thinking=True,
            reasoning_effort="low",
            desuppress_sidecar=desuppress_sidecar,
            subspace_intervention=subspace_intervention,
        )
        if struct_ok
        else 0.0
    )

    eff_conf_gate = (
        acfg.code_answer_confidence_gate
        if (task_kind == "code" and acfg.code_answer_confidence_gate is not None)
        else acfg.answer_confidence_gate
    )
    if struct_ok and ans_conf_low >= eff_conf_gate:
        res_low.wall_s = round(time.perf_counter() - t0, 3)
        res_low.total_tokens = prior_fast_tokens + smoke_gen_tokens + res_low.total_tokens
        return res_low, {
            "route": "low",
            "escalated": False,
            "direct_margin": round(direct_margin, 3),
            "direct_entropy": round(direct_ent, 3),
            "low_ans_conf": round(ans_conf_low, 3),
            "low_rescue": rescue_low,
            "high_rescue": None,
            "repaired": False,
            "smoke_error": None,
            "rescued": rescue_low["rescued"],
            "rescue_reason": rescue_low["rescue_reason"],
            "rescue_at_token": rescue_low["rescue_at_token"],
        }

    # Step 3: Confidence-Cartography escalation to `reasoning_effort="high"` with decoupled post-rescue budget
    high_prefix = rcfg.code_rescue_prefix if task_kind == "code" else ""
    res_high, rescue_high = generate_with_budget_rescue(
        eng,
        messages,
        opt_cfg=base_opt,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        max_tokens=acfg.high_max_tokens,
        enable_thinking=True,
        reasoning_effort="high",
        answer_reserve=reserve,
        post_rescue_min_answer_tokens=post_rescue_min,
        rescue_answer_prefix=high_prefix,
        rescue_cfg=rcfg,
    )
    struct_high = _is_structurally_complete(res_high, task_kind, expected_fn_name=target_fn)
    smoke_high_ok = True
    smoke_high_err: Optional[str] = None
    if struct_high and use_smoke:
        extra_p = _ensure_self_probes(res_high.answer_text or res_high.text)
        smoke_high_ok, smoke_high_err = blind_code_smoke_check(
            prompt_text, res_high.answer_text or res_high.text, extra_probes=extra_p
        )
        struct_high = smoke_high_ok
    elif (not struct_high) and use_smoke:
        _, smoke_high_err = blind_code_smoke_check(prompt_text, res_high.answer_text or res_high.text)

    ans_conf_high = (
        measure_answer_span_confidence(
            eng,
            messages,
            res_high,
            enable_thinking=True,
            reasoning_effort="high",
            desuppress_sidecar=desuppress_sidecar,
            subspace_intervention=subspace_intervention,
        )
        if struct_high
        else 0.0
    )

    choose_high = (struct_high and (not struct_ok or ans_conf_high >= ans_conf_low - 0.25)) or (
        not struct_ok and res_high.answer_tokens > res_low.answer_tokens
    )
    chosen = res_high if choose_high else res_low
    chosen_rescue = rescue_high if choose_high else rescue_low
    chosen_struct_ok = struct_high if choose_high else struct_ok
    chosen_smoke_err = smoke_high_err if choose_high else smoke_low_err
    total_tokens_acc = prior_fast_tokens + smoke_gen_tokens + res_low.total_tokens + res_high.total_tokens
    repaired = False

    # Step 4: Single blind zero-oracle crash/syntax self-repair (`pass@1`-legal, zero external test access!)
    if use_smoke and not chosen_struct_ok:
        fn_label = target_fn or "solve"
        prev_code = extract_code_candidate(chosen.answer_text or chosen.text, target_fn_name=target_fn)
        if not prev_code:
            prev_code = (chosen.answer_text or chosen.text)[-1200:]
        err_desc = chosen_smoke_err or f"SyntaxError or incomplete `def {fn_label}(...)` implementation"
        repair_messages = list(messages) + [
            {"role": "assistant", "content": f"```python\n{prev_code}\n```"},
            {
                "role": "user",
                "content": (
                    f"Your draft failed a basic syntax/runtime smoke check:\n{err_desc}\n"
                    f"Fix the syntax or runtime error above and return ONLY the complete Python code block defining `{fn_label}`."
                ),
            },
        ]
        res_rep, rescue_rep = generate_with_budget_rescue(
            eng,
            repair_messages,
            opt_cfg=base_opt,
            desuppress_sidecar=desuppress_sidecar,
            subspace_intervention=subspace_intervention,
            max_tokens=acfg.low_max_tokens,
            enable_thinking=True,
            reasoning_effort="low",
            answer_reserve=reserve,
            post_rescue_min_answer_tokens=max(post_rescue_min, 1024),
            rescue_answer_prefix=high_prefix,
            rescue_cfg=rcfg,
        )
        total_tokens_acc += res_rep.total_tokens
        rep_ok, rep_err = blind_code_smoke_check(
            prompt_text, res_rep.answer_text or res_rep.text, extra_probes=self_probes
        )
        if rep_ok or (
            _is_structurally_complete(res_rep, "code", expected_fn_name=target_fn)
            and not _is_structurally_complete(chosen, "code", expected_fn_name=target_fn)
        ):
            chosen = res_rep
            chosen_rescue = rescue_rep
            chosen_smoke_err = rep_err
            repaired = True

    chosen.wall_s = round(time.perf_counter() - t0, 3)
    chosen.total_tokens = total_tokens_acc
    return chosen, {
        "route": "repaired_high" if repaired else "escalated_high",
        "escalated": True,
        "repaired": repaired,
        "smoke_error": chosen_smoke_err,
        "direct_margin": round(direct_margin, 3),
        "direct_entropy": round(direct_ent, 3),
        "low_ans_conf": round(ans_conf_low, 3),
        "high_ans_conf": round(ans_conf_high, 3),
        "low_rescue": rescue_low,
        "high_rescue": rescue_high,
        "rescued": chosen_rescue["rescued"],
        "rescue_reason": chosen_rescue["rescue_reason"],
        "rescue_at_token": chosen_rescue["rescue_at_token"],
    }


__all__ = [
    "BudgetRescueConfig",
    "blind_code_smoke_check",
    "detect_thinking_stall",
    "extract_code_candidate",
    "generate_adaptive_compute_v2",
    "generate_with_budget_rescue",
    "resolve_answer_reserve",
]
