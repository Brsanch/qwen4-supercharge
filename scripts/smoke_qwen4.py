#!/usr/bin/env python3
"""Phase-0 smoke test: verify exact T=1 logit parity, T=3 loop execution, and decode throughput."""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx

from qwen4_supercharge.engine import Qwen4SuperchargeEngine, load_qwen4_language_model
from qwen4_supercharge.loop_sidecar import LoopOptimizationConfig, SuperchargedLoopAdapter


def main() -> None:
    t0 = time.perf_counter()
    lm, tokenizer = load_qwen4_language_model()
    load_s = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    print(f"[load] Loaded Qwen4-35B-A3B-oQ6e-mtp in {load_s:.2f}s | active_mem={active_gb:.2f} GB", flush=True)

    sidecar_dir = Path(__file__).resolve().parent.parent / "sidecars" / "default_t3"
    loop_ad = SuperchargedLoopAdapter.from_dir(sidecar_dir)
    eng = Qwen4SuperchargeEngine(lm, tokenizer, loop_adapter=loop_ad)

    # 1. Verify exact T=1 parity against native LanguageModel.__call__
    prompt_ids = eng.format_prompt_ids(
        [{"role": "user", "content": "Find the remainder when 7^100 is divided by 13."}],
        enable_thinking=False,
    )
    inp = mx.array([prompt_ids], dtype=mx.int32)
    ref_out = lm(inp)
    eng_logits, _, _ = eng.forward_step(inp, cache=None, active_passes=1, return_logits=True)
    mx.eval(ref_out.logits, eng_logits)
    max_diff = float(mx.max(mx.abs(ref_out.logits.astype(mx.float32) - eng_logits.astype(mx.float32))).item())
    print(f"[parity] T=1 max_abs_logit_diff vs native LanguageModel: {max_diff:.6f}", flush=True)
    assert max_diff < 1e-2, f"T=1 logit parity failed: {max_diff}"

    # 2. Compare T=1, Stock T=3, and Supercharged T=3->1 on a short math problem
    msgs = [{"role": "user", "content": "Find the remainder when 7^100 is divided by 13. Give the final integer."}]
    for label, cfg in [
        ("Stock T=1", LoopOptimizationConfig(num_passes=1)),
        ("Looped T=3", LoopOptimizationConfig(num_passes=3)),
        (
            "Supercharged (T=3->1 + Vel + AdaptCD)",
            LoopOptimizationConfig(
                num_passes=3,
                stepdown_after_think=True,
                velocity_beta=0.05,
                loop_cd_omega=0.15,
                adaptive_loop_cd=True,
            ),
        ),
    ]:
        res = eng.generate(msgs, opt_cfg=cfg, max_tokens=512, enable_thinking=True, reasoning_effort="low")
        print(
            f"[{label}] tok={res.total_tokens} (think={res.thinking_tokens}, ans={res.answer_tokens}) "
            f"mean_T={res.mean_effective_passes} tok/s={res.decode_tok_per_s} margin={res.prompt_margin} "
            f"ans={res.answer_text[:120]!r}",
            flush=True,
        )


if __name__ == "__main__":
    main()
