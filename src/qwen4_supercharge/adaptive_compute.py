"""Option A: Margin-Gated Adaptive Effort + Confidence-Cartography Escalation (`T=1` Metal speed).

Replaces uniform per-token layer-looping with compute-frontier test-time routing grounded in two
prior empirical findings:
1. `Margin-Gated Thinking` (0.826 AUROC on Qwen): 1-pass `<think></think>` direct-answer
   logit margin identifies trivial high-certainty queries so they exit fast without over-thinking.
2. `Confidence Cartography` (targeted resampling/escalation at low-confidence outputs): runs `T=1`
   `reasoning_effort="low"` first, measures intrinsic post-`</think>` answer-token logit margin and
   structural completion health (`</think>` closure + AST syntax / answer-tag presence, zero external
   test oracle!), and escalates ONLY uncertain items to `reasoning_effort="high"`.
"""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx

from .desuppress import AnchoredSwiGLUSidecar, GrassmannSubspaceIntervention
from .engine import (
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    GenerationResult,
    Qwen4SuperchargeEngine,
    top2_logit_margin,
)
from .loop_sidecar import LoopOptimizationConfig


@dataclass
class AdaptiveComputeConfig:
    # 1-pass `<think></think>` direct-answer top-2 logit margin threshold for instant non-thinking exit
    direct_fast_margin_gate: float = 11.5
    allow_direct_on_math: bool = True
    allow_direct_on_code: bool = False  # Code benefits from structured planning even on simpler specs

    # Post-`</think>` intrinsic answer-token mean logit margin threshold below which we escalate `low -> high`
    answer_confidence_gate: float = 3.2
    code_answer_confidence_gate: Optional[float] = None
    low_max_tokens: int = 1664
    high_max_tokens: int = 3072


def measure_direct_prompt_margin(
    eng: Qwen4SuperchargeEngine,
    messages: Sequence[Dict[str, str]],
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
) -> Tuple[float, float]:
    """Run 1-pass `<think></think>` prefill and return `(top2_logit_margin, predictive_entropy)`."""
    if desuppress_sidecar is not None and hasattr(desuppress_sidecar, "set_prompt_context"):
        desuppress_sidecar.set_prompt_context(messages)
    p_ids = eng.format_prompt_ids(messages, enable_thinking=False)
    inp = mx.array([p_ids], dtype=mx.int32)
    if subspace_intervention is not None:
        subspace_intervention.reset_state()
    logits, _, _ = eng.forward_step(
        inp,
        cache=None,
        active_passes=1,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        prompt_end_idx=len(p_ids) - 1,
        return_logits=True,
    )
    assert logits is not None
    last = logits[0, -1].astype(mx.float32)
    margin = top2_logit_margin(last)
    probs = mx.softmax(last, axis=-1)
    ent = -mx.sum(probs * mx.log(mx.maximum(probs, 1e-12)))
    mx.eval(ent)
    return margin, float(ent.item())


def measure_answer_span_confidence(
    eng: Qwen4SuperchargeEngine,
    messages: Sequence[Dict[str, str]],
    gen: GenerationResult,
    *,
    enable_thinking: bool,
    reasoning_effort: Optional[str],
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
) -> float:
    """Measure mean top-2 logit margin across the final answer tokens (`Confidence Cartography` signal)."""
    if not gen.token_ids or gen.answer_tokens == 0:
        return 0.0
    if desuppress_sidecar is not None and hasattr(desuppress_sidecar, "set_prompt_context"):
        desuppress_sidecar.set_prompt_context(messages)
    p_ids = eng.format_prompt_ids(
        messages,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort if enable_thinking else None,
    )
    starts_in_thinking = bool(enable_thinking and p_ids and p_ids[-1] == THINK_OPEN_ID)
    tc_idx = (
        len(p_ids) + gen.token_ids.index(THINK_CLOSE_ID)
        if (starts_in_thinking and THINK_CLOSE_ID in gen.token_ids)
        else None
    )
    full = p_ids + gen.token_ids
    inp = mx.array([full[:-1]], dtype=mx.int32)
    if subspace_intervention is not None:
        subspace_intervention.reset_state()
    _, post_mixer, _ = eng.forward_step(
        inp,
        cache=None,
        active_passes=1,
        desuppress_sidecar=None,
        subspace_intervention=subspace_intervention,
        prompt_end_idx=len(p_ids) - 1,
        think_close_idx=tc_idx,
        return_logits=False,
    )
    # Slice ONLY positions predicting the last up-to-32 answer tokens (never `<think>` tokens!)
    ans_len = min(gen.answer_tokens, 32)
    ans_h = post_mixer[:, -ans_len:, :]
    if desuppress_sidecar is not None:
        spin_on = subspace_intervention is None or subspace_intervention.gate_triggered
        if spin_on:
            ans_h = desuppress_sidecar(ans_h)
        elif (
            subspace_intervention is not None
            and bool(getattr(subspace_intervention, "syc_triggered", False))
            and getattr(desuppress_sidecar, "syc_sidecar", None) is not None
        ):
            ans_h = desuppress_sidecar(ans_h, lang="syc")
    ans_logits = eng.project_logits(ans_h)[0].astype(mx.float32)
    # Vectorized top-2 margin per token
    part = mx.argpartition(-ans_logits, kth=1, axis=-1)[:, :2]
    top2 = mx.take_along_axis(ans_logits, part, axis=-1)
    margins = mx.abs(top2[:, 0] - top2[:, 1])
    mean_m = mx.mean(margins)
    mx.eval(mean_m)
    return float(mean_m.item())


def infer_target_function_name(prompt_text: str) -> str:
    """Infer expected Python entry-point function name from `prompt_text` (defaults to `'solve'`)."""
    defs = [
        name
        for name in re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt_text)
        if not name.startswith("__")
    ]
    if defs:
        return defs[-1]
    if re.search(r"\bsolve\s*\(", prompt_text):
        return "solve"
    backtick_calls = [
        name
        for name in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt_text)
        if not name.startswith("__") and name not in ("int", "str", "float", "bool", "list", "dict", "set", "tuple")
    ]
    if backtick_calls:
        return backtick_calls[0]
    return "solve"


def _is_structurally_complete(
    gen: GenerationResult,
    task_kind: str,
    expected_fn_name: Optional[str] = None,
) -> bool:
    """Blind structural validity check (zero ground-truth or test-suite information!)."""
    ans = gen.answer_text.strip()
    if not ans:
        return False
    if task_kind == "math":
        cleaned = ans.replace(",", "")
        if re.search(r"FINAL_ANSWER\s*[:=]\s*[-+]?\d+", cleaned, re.IGNORECASE):
            return True
        if re.search(
            r"\\boxed\s*\{\s*(?:\\(?:text|mathbf|mathrm|textbf)\s*\{\s*)?[-+]?\d+\s*(?:\^\s*\{?\s*\\circ\s*\}?|°)?\s*\}?\s*\}",
            cleaned,
        ):
            return True
        return False
    if task_kind == "code":
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            cand = blocks[-1].strip()
            if expected_fn_name:
                for blk in reversed(blocks):
                    if re.search(rf"\bdef\s+{re.escape(expected_fn_name)}\s*\(", blk):
                        cand = blk.strip()
                        break
        else:
            cand = ans
        try:
            tree = ast.parse(cand)
        except SyntaxError:
            return False
        fn_names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        if not fn_names:
            return False
        if expected_fn_name is not None:
            return expected_fn_name in fn_names
        return True
    return True


def generate_adaptive_compute(
    eng: Qwen4SuperchargeEngine,
    messages: Sequence[Dict[str, str]],
    *,
    task_kind: str = "math",
    cfg: Optional[AdaptiveComputeConfig] = None,
    desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
) -> Tuple[GenerationResult, Dict[str, Any]]:
    """Route across `off -> low -> high` at `T=1` using 1-pass & answer-span confidence margins."""
    acfg = cfg if cfg is not None else AdaptiveComputeConfig()
    t0 = time.perf_counter()
    base_t1 = LoopOptimizationConfig(num_passes=1)

    # Step 1: 1-pass `<think></think>` direct-answer confidence probe (~0.04s)
    direct_margin, direct_ent = measure_direct_prompt_margin(
        eng,
        messages,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
    )
    can_direct = (task_kind == "math" and acfg.allow_direct_on_math) or (
        task_kind == "code" and acfg.allow_direct_on_code
    )

    if can_direct and direct_margin >= acfg.direct_fast_margin_gate and direct_ent <= 0.45:
        res_fast = eng.generate(
            messages,
            opt_cfg=base_t1,
            desuppress_sidecar=desuppress_sidecar,
            subspace_intervention=subspace_intervention,
            max_tokens=256,
            enable_thinking=False,
        )
        if _is_structurally_complete(res_fast, task_kind):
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
                }

    # Step 2: Standard `T=1` `reasoning_effort="low"`
    res_low = eng.generate(
        messages,
        opt_cfg=base_t1,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        max_tokens=acfg.low_max_tokens,
        enable_thinking=True,
        reasoning_effort="low",
    )
    struct_ok = _is_structurally_complete(res_low, task_kind)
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
        return res_low, {
            "route": "low",
            "escalated": False,
            "direct_margin": round(direct_margin, 3),
            "direct_entropy": round(direct_ent, 3),
            "low_ans_conf": round(ans_conf_low, 3),
        }

    # Step 3: Confidence-Cartography Escalation to `reasoning_effort="high"` on uncertain/incomplete items!
    res_high = eng.generate(
        messages,
        opt_cfg=base_t1,
        desuppress_sidecar=desuppress_sidecar,
        subspace_intervention=subspace_intervention,
        max_tokens=acfg.high_max_tokens,
        enable_thinking=True,
        reasoning_effort="high",
    )
    struct_high = _is_structurally_complete(res_high, task_kind)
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

    # Select structurally valid & higher-confidence candidate
    chosen = res_high if (struct_high and (not struct_ok or ans_conf_high >= ans_conf_low - 0.25)) else res_low
    chosen.wall_s = round(time.perf_counter() - t0, 3)
    chosen.total_tokens = res_low.total_tokens + res_high.total_tokens
    return chosen, {
        "route": "escalated_high",
        "escalated": True,
        "direct_margin": round(direct_margin, 3),
        "direct_entropy": round(direct_ent, 3),
        "low_ans_conf": round(ans_conf_low, 3),
        "high_ans_conf": round(ans_conf_high, 3),
    }
