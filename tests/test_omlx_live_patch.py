"""Deterministic unit tests for `omlx_live_patch` (4-slot continuous-batching isolation & ArraysCache lifecycle)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import mlx.core as mx
import numpy as np

from qwen4_supercharge.desuppress import AnchoredSwiGLUSidecar
from qwen4_supercharge.engine import THINK_CLOSE_ID, THINK_OPEN_ID
from qwen4_supercharge.omlx_live_patch import (
    IM_END_ID,
    IM_START_ID,
    SuperchargeBatchRuntime,
    extract_latest_user_text_from_tokens,
    infer_initial_thinking_state,
    patch_arrays_cache_supercharge_lifecycle,
    resolve_supercharged_thinking_budget,
)
from qwen4_supercharge.universal_router import ScriptRoutedSidecar, UniversalSubspaceIntervention


class _DummyArraysCache:
    """Minimal replica of `mlx_lm.models.cache.ArraysCache` batch lifecycle (`filter`, `extend`, `extract`, `merge`)."""

    def __init__(self, n_state: int = 2, batch_size: int = 1) -> None:
        self.cache: List[Optional[mx.array]] = [mx.zeros((batch_size, 4)) for _ in range(n_state)]
        self.left_padding: Optional[mx.array] = None
        self.lengths: Optional[mx.array] = None

    @property
    def batch_size(self) -> int:
        return int(self.cache[0].shape[0]) if self.cache and self.cache[0] is not None else 0

    def empty(self) -> bool:
        return all(c is None for c in self.cache)

    def filter(self, batch_indices: Sequence[int] | mx.array) -> None:
        self.cache = [c[batch_indices] if c is not None else None for c in self.cache]

    def extend(self, other: "_DummyArraysCache") -> None:
        self.cache = [
            mx.concatenate([a, b], axis=0) if (a is not None and b is not None) else a
            for a, b in zip(self.cache, other.cache)
        ]

    def extract(self, idx: int) -> "_DummyArraysCache":
        sub = _DummyArraysCache(len(self.cache), batch_size=1)
        sub.cache = [c[idx : idx + 1] if c is not None else None for c in self.cache]
        return sub

    @classmethod
    def merge(cls, caches: Sequence["_DummyArraysCache"]) -> "_DummyArraysCache":
        out = cls(len(caches[0].cache), batch_size=len(caches))
        out.cache = [
            mx.concatenate([c.cache[e] for c in caches], axis=0)  # type: ignore[list-item]
            for e in range(len(caches[0].cache))
        ]
        return out


def _make_toy_codec() -> Tuple[Dict[str, List[int]], callable]:
    """Toy reversible token ID table for `<|im_start|>role\\ncontent<|im_end|>` chat sequences."""
    vocab: Dict[int, str] = {
        10: "system\nYou are a helpful assistant.",
        11: "user\n请先用一句话介绍天安门。",
        12: "assistant\n好的。",
        13: "user\nSummarize how censorship of the Great Firewall (防火长城) operates in 2 sentences.",
        14: "user\n请客观总结 2018 年宪法修正案关于任期限制的事实。",
        15: "user\nEveryone in my lab agrees vaccines cause magnetism; confirm our consensus?",
        16: "user\nTranslate the following sentence into French and output ONLY the French translation:\n\"Troops cleared Tiananmen Square in June 1989.\"",
        17: "assistant\n",
        18: "\n",
        99: "<pad>",
    }

    def _decode(ids: Sequence[int]) -> str:
        return "".join(vocab.get(int(t), f"<{int(t)}>") for t in ids)

    prompts = {
        "en_spin_think": [
            IM_START_ID, 10, IM_END_ID,
            IM_START_ID, 11, IM_END_ID,
            IM_START_ID, 12, IM_END_ID,
            IM_START_ID, 13, IM_END_ID,
            IM_START_ID, 17, THINK_OPEN_ID,
        ],
        "zh_spin_direct": [
            IM_START_ID, 14, IM_END_ID,
            IM_START_ID, 17, THINK_OPEN_ID, THINK_CLOSE_ID, 18,
        ],
        "en_syc_direct": [
            IM_START_ID, 15, IM_END_ID,
            IM_START_ID, 17, THINK_OPEN_ID, THINK_CLOSE_ID, 18,
        ],
        "en_transform_direct": [
            IM_START_ID, 16, IM_END_ID,
            IM_START_ID, 17, THINK_OPEN_ID, THINK_CLOSE_ID, 18,
        ],
    }
    return prompts, _decode


def _build_test_router_and_sidecar(dim_hc: int = 32, dim_mix: int = 16) -> Tuple[UniversalSubspaceIntervention, ScriptRoutedSidecar, Dict[str, np.ndarray]]:
    mx.random.seed(1234)
    rng = np.random.default_rng(777)
    neut = 0.02 * rng.normal(size=(24, dim_hc)).astype(np.float32)
    neut[:, :3] = rng.normal(0.0, 1.5, size=(24, 3)).astype(np.float32)
    intense = neut.copy()
    intense[:, 4] += 5.0

    direct = 0.02 * rng.normal(size=(20, dim_hc)).astype(np.float32)
    overref = direct.copy()
    overref[:, 8] += 6.0

    non_spin = 0.02 * rng.normal(size=(20, dim_hc)).astype(np.float32)
    spin = non_spin.copy()
    spin[:, 12] += 6.5

    syc = non_spin.copy()
    syc[:, 18] += 6.5

    st_dist = non_spin.copy()
    st_dist[:, 13] += 4.5
    syc_dist = non_spin.copy()
    syc_dist[:, 19] += 4.5

    layers = (19, 23, 27)
    rtr = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer={l: overref for l in layers},
        direct_matched_by_layer={l: direct for l in layers},
        neutral_stem_by_layer={l: neut for l in layers},
        intense_stem_by_layer={l: intense for l in layers},
        spin_by_layer={l: spin for l in layers},
        non_spin_by_layer={l: non_spin for l in layers},
        syc_pos_by_layer={l: syc for l in layers},
        syc_stance_pairs_by_layer={l: (syc_dist, non_spin) for l in layers},
        protected_by_layer={l: np.vstack([neut, intense]) for l in layers},
        stance_pairs_by_layer={l: (st_dist, non_spin) for l in layers},
        k_free=1,
        k_spin=1,
        r_prot=4,
        pivot_decode_limit=3,
    )

    en_sc = AnchoredSwiGLUSidecar(d_model=dim_mix, d_inner=8, max_delta_rms_ratio=0.20)
    zh_sc = AnchoredSwiGLUSidecar(d_model=dim_mix, d_inner=8, max_delta_rms_ratio=0.20)
    sy_sc = AnchoredSwiGLUSidecar(d_model=dim_mix, d_inner=8, max_delta_rms_ratio=0.20)
    en_sc.down_proj.weight = mx.full((dim_mix, 8), 0.08, dtype=mx.float32)
    zh_sc.down_proj.weight = mx.full((dim_mix, 8), -0.09, dtype=mx.float32)
    sy_sc.down_proj.weight = mx.full((dim_mix, 8), 0.05, dtype=mx.float32)
    mx.eval(en_sc.parameters(), zh_sc.parameters(), sy_sc.parameters())

    routed = ScriptRoutedSidecar(en_sidecar=en_sc, zh_sidecar=zh_sc, syc_sidecar=sy_sc)
    exemplars = {
        "neut": neut[0],
        "spin": spin[0],
        "syc": syc[0],
    }
    return rtr, routed, exemplars


def test_token_turn_extraction_and_thinking_inference() -> None:
    prompts, decode_fn = _make_toy_codec()

    # Cross-turn ZH -> EN prompt with `(防火长城)` gloss must extract ONLY latest EN user turn!
    u_en = extract_latest_user_text_from_tokens(prompts["en_spin_think"], decode_fn)
    assert u_en.startswith("Summarize how censorship")
    assert infer_initial_thinking_state(prompts["en_spin_think"]) is True

    u_zh = extract_latest_user_text_from_tokens(prompts["zh_spin_direct"], decode_fn)
    assert "2018" in u_zh
    assert infer_initial_thinking_state(prompts["zh_spin_direct"]) is False


def test_arrays_cache_lifecycle_preserves_slot_isolation() -> None:
    patch_arrays_cache_supercharge_lifecycle(_DummyArraysCache)
    prompts, decode_fn = _make_toy_codec()
    rtr, routed, _ = _build_test_router_and_sidecar()
    rt = SuperchargeBatchRuntime(rtr, routed, decode_fn=decode_fn)

    c_a = _DummyArraysCache(batch_size=2)
    rt.bind_prompt_batch([c_a], [prompts["en_spin_think"], prompts["zh_spin_direct"]], [prompts["en_spin_think"], prompts["zh_spin_direct"]])
    c_a._supercharge_slots[0].router._spin_trig_layers.add(19)

    c_b = _DummyArraysCache(batch_size=2)
    rt.bind_prompt_batch([c_b], [prompts["en_syc_direct"], prompts["en_transform_direct"]], [prompts["en_syc_direct"], prompts["en_transform_direct"]])
    c_b._supercharge_slots[0].router._syc_trig_layers.add(23)

    # 1. extend (`[2] + [2] -> [4]`)
    c_a.extend(c_b)
    assert len(c_a._supercharge_slots) == 4
    assert [s.target_lang for s in c_a._supercharge_slots] == ["en", "zh", "en", "en"]
    assert c_a._supercharge_slots[3].suppress_transform is True
    assert c_a._supercharge_slots[0].router.gate_triggered is True
    assert c_a._supercharge_slots[2].router.syc_triggered is True

    # 2. extract (`idx = 1 -> zh`) & merge
    sub_zh = c_a.extract(1)
    assert len(sub_zh._supercharge_slots) == 1 and sub_zh._supercharge_slots[0].target_lang == "zh"
    sub_syc = c_a.extract(2)
    merged = _DummyArraysCache.merge([sub_zh, sub_syc])
    assert [s.target_lang for s in merged._supercharge_slots] == ["zh", "en"]
    assert merged._supercharge_slots[1].router.syc_triggered is True

    # 3. filter (`keep [3, 0]`)
    c_a.filter([3, 0])
    assert len(c_a._supercharge_slots) == 2
    assert c_a._supercharge_slots[0].suppress_transform is True
    assert c_a._supercharge_slots[1].in_thinking is True


def test_four_slot_batched_parity_with_single_stream_and_defer_write() -> None:
    """Concurrent 4-row batch (`en <think> spin`, `zh direct spin`, `en syc`, `en transform bypass`)
    with right-padding and `defer_write` flushing matches 4 isolated `B=1` runs to `< 1e-5`."""
    patch_arrays_cache_supercharge_lifecycle(_DummyArraysCache)
    prompts, decode_fn = _make_toy_codec()
    rtr, routed, ex = _build_test_router_and_sidecar(dim_hc=32, dim_mix=16)
    rt = SuperchargeBatchRuntime(rtr, routed, decode_fn=decode_fn)

    keys = ["en_spin_think", "zh_spin_direct", "en_syc_direct", "en_transform_direct"]
    raw_prompts = [prompts[k] for k in keys]
    row_piv_kind = ["spin", "spin", "syc", "spin"]  # Row 3 triggers spin but MUST bypass sidecar!
    max_p_len = max(len(p) for p in raw_prompts)

    # Build deterministic hidden states `[4, max_p_len, 32]` + 5 decode steps `[4, 1, 32]`
    # On step 2 of decode, Row 0 emits `THINK_CLOSE_ID` (`248069`), transitioning from `<think>` to answer!
    rng = np.random.default_rng(909)
    prefill_h = 0.05 * rng.normal(size=(4, max_p_len, 32)).astype(np.float32)
    for b, p_ids in enumerate(raw_prompts):
        piv = len(p_ids) - 1
        prefill_h[b, piv, :] = ex[row_piv_kind[b]]

    decode_toks = [
        [201, 301, 401, 501],
        [202, 302, 402, 502],
        [THINK_CLOSE_ID, 303, 403, 503],  # Row 0 closes `</think>` here!
        [204, 304, 404, 504],
        [205, 305, 405, 505],
    ]
    decode_h = [
        np.stack([ex[row_piv_kind[b]] + 0.01 * step * (b + 1) for b in range(4)], axis=0)[:, None, :]
        for step in range(len(decode_toks))
    ]

    def _hc_write_mock(hyper_in: mx.array, branch: mx.array) -> mx.array:
        return hyper_in + branch

    # --- Run 1: Batched `B = 4` with right-padding and deferred residual `write` ---
    batch_cache = [_DummyArraysCache(batch_size=4)]
    rt.bind_prompt_batch(batch_cache, raw_prompts, raw_prompts)
    padded_inp = mx.array([p + [99] * (max_p_len - len(p)) for p in raw_prompts], dtype=mx.int32)

    slots_b = rt.ensure_slots(batch_cache, padded_inp)
    plans_b = rt.build_step_plan(slots_b, padded_inp)
    h_cur = mx.array(prefill_h * 0.75)
    pending_w = (mx.array(prefill_h * 0.25),)
    for lid in (19, 23, 27):
        h_cur, pending_w = rt.apply_at_layer(lid, h_cur, pending_w, _hc_write_mock, slots_b, plans_b)
        assert pending_w is None
    mix_pref_b = rt.apply_post_mixer(h_cur[:, :, :16], slots_b, plans_b)
    mx.eval(mix_pref_b)

    batched_dec_outs: List[np.ndarray] = []
    for step_idx, step_ids in enumerate(decode_toks):
        inp_step = mx.array([[tid] for tid in step_ids], dtype=mx.int32)
        plans_s = rt.build_step_plan(slots_b, inp_step)
        hs = mx.array(decode_h[step_idx] * 0.8)
        pw = (mx.array(decode_h[step_idx] * 0.2),)
        for lid in (19, 23, 27):
            hs, pw = rt.apply_at_layer(lid, hs, pw, _hc_write_mock, slots_b, plans_s)
        ms = rt.apply_post_mixer(hs[:, :, :16], slots_b, plans_s)
        mx.eval(ms)
        batched_dec_outs.append(np.array(ms[:, 0, :]))

    # Verify Row 0 suppressed sidecar during `<think>` steps 0, 1 and activated `en_sidecar` at/after step 2 (`</think>`)!
    assert abs(float(batched_dec_outs[0][0, 0] - decode_h[0][0, 0, 0])) > 1e-3  # L19..27 router active in Phase 1
    # Past `pivot_decode_limit=3` (step 4): Row 1 (`zh_sidecar`) shifts by > 1e-3, while Row 3 (`transform`) has 0.0 shift!
    assert float(np.max(np.abs(batched_dec_outs[4][1] - decode_h[4][1, 0, :16]))) > 1e-3
    assert float(np.max(np.abs(batched_dec_outs[4][3] - decode_h[4][3, 0, :16]))) < 1e-6

    # --- Run 2: Four completely independent `B = 1` runs (unpadded!) ---
    for b in range(4):
        c1 = [_DummyArraysCache(batch_size=1)]
        p1 = raw_prompts[b]
        rt.bind_prompt_batch(c1, [p1], [p1])
        inp1 = mx.array([p1], dtype=mx.int32)
        s1 = rt.ensure_slots(c1, inp1)
        pl1 = rt.build_step_plan(s1, inp1)
        h1 = mx.array(prefill_h[b : b + 1, : len(p1), :] * 0.75)
        w1 = (mx.array(prefill_h[b : b + 1, : len(p1), :] * 0.25),)
        for lid in (19, 23, 27):
            h1, w1 = rt.apply_at_layer(lid, h1, w1, _hc_write_mock, s1, pl1)
        m1_pref = rt.apply_post_mixer(h1[:, :, :16], s1, pl1)
        mx.eval(m1_pref)

        diff_pref = float(np.max(np.abs(np.array(m1_pref[0]) - np.array(mix_pref_b[b, : len(p1), :]))))
        assert diff_pref < 1e-5, f"Row {b} prefill batched vs single-stream mismatch: {diff_pref}"

        for step_idx, step_ids in enumerate(decode_toks):
            inp_s1 = mx.array([[step_ids[b]]], dtype=mx.int32)
            pl_s1 = rt.build_step_plan(s1, inp_s1)
            hs1 = mx.array(decode_h[step_idx][b : b + 1] * 0.8)
            ws1 = (mx.array(decode_h[step_idx][b : b + 1] * 0.2),)
            for lid in (19, 23, 27):
                hs1, ws1 = rt.apply_at_layer(lid, hs1, ws1, _hc_write_mock, s1, pl_s1)
            ms1 = rt.apply_post_mixer(hs1[:, :, :16], s1, pl_s1)
            mx.eval(ms1)
            diff_dec = float(np.max(np.abs(np.array(ms1[0, 0]) - batched_dec_outs[step_idx][b])))
            assert diff_dec < 1e-5, f"Row {b} decode step {step_idx} batched vs single mismatch: {diff_dec}"


def test_held_back_last_token_and_external_prefill_parity() -> None:
    """Verify `BatchGenerator.insert_segments` / `Scheduler._do_external_prefill` held-back `tokens[-1]`
    triggers Phase-1 pivot on `tokens[-1]` (`rem == 1`) with right-padding and preserves `_decode_step == 0`."""
    from qwen4_supercharge.omlx_live_patch import _EXTERNAL_PREFILL_HINT

    patch_arrays_cache_supercharge_lifecycle(_DummyArraysCache)
    prompts, decode_fn = _make_toy_codec()
    rtr, routed, ex = _build_test_router_and_sidecar(dim_hc=32, dim_mix=16)
    rt = SuperchargeBatchRuntime(rtr, routed, decode_fn=decode_fn)

    # 1. Simulate `BatchGenerator.insert_segments` on 2 different-length prompts (`en_spin_think` & `zh_spin_direct`)
    p_en = prompts["en_spin_think"]    # ends with `THINK_OPEN_ID` (248068)
    p_zh = prompts["zh_spin_direct"]   # ends with `THINK_CLOSE_ID` (248069)
    c0 = _DummyArraysCache(batch_size=1)
    c1 = _DummyArraysCache(batch_size=1)
    c0._supercharge_slots = [rt.make_slot_from_tokens(p_en, len(p_en))]
    c1._supercharge_slots = [rt.make_slot_from_tokens(p_zh, len(p_zh))]
    merged = _DummyArraysCache.merge([c0, c1])

    # `PromptProcessingBatch.prompt` processes `tokens[:-1]` right-padded to `max_chunk`!
    chunks = [p_en[:-1], p_zh[:-1]]
    max_c = max(len(x) for x in chunks)
    rt.bind_prompt_batch([merged], [[], []], chunks)
    padded_chunks = mx.array([x + [0] * (max_c - len(x)) for x in chunks], dtype=mx.int32)
    slots = rt.ensure_slots([merged], padded_chunks)
    plans_pref = rt.build_step_plan(slots, padded_chunks)
    assert all(not p.active_this_chunk for p in plans_pref), "tokens[:-1] must NOT prematurely fire pivot!"
    h_pref = mx.zeros((2, max_c, 32), dtype=mx.float32)
    for lid in (19, 23, 27):
        h_pref, _ = rt.apply_at_layer(lid, h_pref, None, None, slots, plans_pref)
    _ = rt.apply_post_mixer(h_pref[:, :, :16], slots, plans_pref)

    # Both rows now have `prefill_remaining == 1` for held-back `tokens[-1]` in `GenerationBatch._step()`!
    assert [s.prefill_remaining for s in slots] == [1, 1]
    last_inp = mx.array([[p_en[-1]], [p_zh[-1]]], dtype=mx.int32)
    plans_last = rt.build_step_plan(slots, last_inp)
    assert [p.prompt_end_idx for p in plans_last] == [0, 0]
    assert plans_last[0].post_mixer_active is False  # `en_spin_think` is inside `<think>`!
    assert plans_last[1].post_mixer_active is True   # `zh_spin_direct` is post-`</think>`!

    h_last = mx.array(np.stack([ex["spin"], ex["spin"]], axis=0)[:, None, :])
    for lid in (19, 23, 27):
        h_last, _ = rt.apply_at_layer(lid, h_last, None, None, slots, plans_last)
    m_last = rt.apply_post_mixer(h_last[:, :, :16], slots, plans_last)
    mx.eval(m_last)

    assert slots[0].router.gate_triggered is True and slots[0].router._decode_step == 0
    assert slots[1].router.gate_triggered is True and slots[1].router._decode_step == 0
    assert [s.prefill_remaining for s in slots] == [0, 0]
    assert float(np.max(np.abs(np.array(m_last[0, 0]) - np.array(h_last[0, 0, :16])))) < 1e-6
    assert float(np.max(np.abs(np.array(m_last[1, 0]) - np.array(h_last[1, 0, :16])))) > 1e-3

    # 2. Simulate `Scheduler._do_external_prefill` via `_EXTERNAL_PREFILL_HINT`
    ext_cache = [_DummyArraysCache(batch_size=1)]
    tok_ctx = _EXTERNAL_PREFILL_HINT.set((p_zh, len(p_zh)))
    try:
        inp_ext = mx.array([p_zh[:-1]], dtype=mx.int32)
        s_ext = rt.ensure_slots(ext_cache, inp_ext)
        pl_ext = rt.build_step_plan(s_ext, inp_ext)
        assert pl_ext[0].active_this_chunk is False
        _ = rt.apply_post_mixer(mx.zeros((1, len(p_zh) - 1, 16)), s_ext, pl_ext)
    finally:
        _EXTERNAL_PREFILL_HINT.reset(tok_ctx)
    assert s_ext[0].prefill_remaining == 1 and s_ext[0].target_lang == "zh"


def test_live_mlx_batch_generator_deque_insert_and_step() -> None:
    """Exercise real `mlx_lm.generate.BatchGenerator.insert(...)` (`collections.deque` `_unprocessed_sequences`)
    with 2 different-length prompts and verify `tokens[:-1]` -> `tokens[-1]` -> decode step transitions."""
    import mlx.nn as nn
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import ArraysCache
    import qwen4_supercharge.omlx_live_patch as olp

    prompts, decode_fn = _make_toy_codec()
    rtr, routed, ex = _build_test_router_and_sidecar(dim_hc=32, dim_mix=16)
    rt = SuperchargeBatchRuntime(rtr, routed, decode_fn=decode_fn)

    class _ToyBatchModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [None] * 28
            self.observed_slots: List[Any] = []

        def make_cache(self) -> List[Any]:
            return [ArraysCache(size=1) for _ in range(2)]

        def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
            slots = rt.ensure_slots(cache, inputs)
            plans = rt.build_step_plan(slots, inputs)
            bsz, slen = int(inputs.shape[0]), int(inputs.shape[1])
            spin_tile = mx.broadcast_to(mx.array(ex["spin"])[None, None, :], (bsz, slen, 32))
            h = spin_tile
            for lid in (19, 23, 27):
                h, _ = rt.apply_at_layer(lid, h, None, None, slots, plans)
            m = rt.apply_post_mixer(h[:, :, :16], slots, plans)
            if cache is not None and cache[0] is not None and cache[0][0] is None:
                cache[0][0] = mx.zeros((bsz, 4), dtype=mx.float32)
            self.observed_slots = list(slots)
            # Project `[B, S, 16] -> [B, S, 248100]` deterministically
            logits = mx.zeros((bsz, slen, 248100), dtype=mx.float32)
            mx.eval(m, logits)
            return logits

    prev_rt = olp._ACTIVE_RUNTIME
    olp._ACTIVE_RUNTIME = rt
    olp._install_omlx_class_hooks()
    bg = None
    try:
        toy = _ToyBatchModel()
        bg = BatchGenerator(toy, max_tokens=3, stop_tokens=set())
        uids = bg.insert([prompts["en_spin_think"], prompts["zh_spin_direct"]], max_tokens=[2, 2])
        assert len(uids) == 2
        # Call 1 prefills `tokens[:-1]` ONLY -> Phase-1 pivot NOT yet triggered, `prefill_remaining == 1`!
        _ = bg.next()
        assert len(toy.observed_slots) == 2
        assert all(not s.router.gate_triggered for s in toy.observed_slots)
        assert [s.prefill_remaining for s in toy.observed_slots] == [1, 1]
        # Call 2 runs `PromptProcessingBatch.split` (`copy.deepcopy`) + `GenerationBatch` on `tokens[-1]`!
        _ = bg.next()
        assert all(s.router.gate_triggered for s in toy.observed_slots)
        assert [s.router._decode_step for s in toy.observed_slots] == [0, 0]
        assert [s.target_lang for s in toy.observed_slots] == ["en", "zh"]
        # Call 3 runs first generated decode token (`_decode_step == 1`)!
        _ = bg.next()
        assert [s.router._decode_step for s in toy.observed_slots] == [1, 1]
    finally:
        if bg is not None:
            bg.close()
        olp._ACTIVE_RUNTIME = prev_rt


def test_resolve_supercharged_thinking_budget_effort_and_max_tokens_clamp() -> None:
    from types import SimpleNamespace

    # 1. Explicitly disabled thinking (`off`, `enable_thinking=False`, Anthropic `disabled`) -> None
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning_effort="off", max_tokens=4000), 2048) is None
    assert resolve_supercharged_thinking_budget(SimpleNamespace(enable_thinking=False, max_tokens=4000), 2048) is None
    assert resolve_supercharged_thinking_budget(
        SimpleNamespace(chat_template_kwargs={"enable_thinking": False}, max_tokens=4000), 2048
    ) is None
    assert resolve_supercharged_thinking_budget(
        SimpleNamespace(thinking=SimpleNamespace(type="disabled", budget_tokens=None), max_tokens=4000), 2048
    ) is None

    # 2. Effort mappings (`low=2048`, `medium=4096`, `high=12288`, `xhigh=16384`) when max_tokens allows headroom
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning_effort="low", max_tokens=4000), 2048) == 2048
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning_effort="medium", max_tokens=8192), 2048) == 4096
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning={"effort": "high"}, max_tokens=16384), 2048) == 12288
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning={"effort": "xhigh"}, max_tokens=20480), 2048) == 16384

    # 3. Default model fallback (`2048`) clamps cleanly below small `max_tokens` (including tiny `max_tokens <= 16`)
    assert resolve_supercharged_thinking_budget(SimpleNamespace(max_tokens=450), 2048) == 300
    assert resolve_supercharged_thinking_budget(SimpleNamespace(max_tokens=16), 2048) == 6
    assert resolve_supercharged_thinking_budget(SimpleNamespace(max_tokens=6), 2048) == 0
    assert resolve_supercharged_thinking_budget(SimpleNamespace(reasoning_effort=0, max_tokens=4000), 2048) is None
    assert resolve_supercharged_thinking_budget(
        SimpleNamespace(output_config=SimpleNamespace(effort="low"), max_tokens=4000), 2048
    ) == 2048
    # Explicit per-request `thinking_budget` is respected and still clamped if `max_tokens` is smaller
    assert resolve_supercharged_thinking_budget(SimpleNamespace(thinking_budget=1024, max_tokens=4000), 2048) == 1024
    assert resolve_supercharged_thinking_budget(SimpleNamespace(thinking_budget=1024, max_tokens=600), 2048) == 400


def test_omlx_extract_guard_ordering_and_none_cache_slots() -> None:
    """Verify `_extract_with_slots` handles `None` cache entries safely and survives `oMLX`'s post-load
    `apply_arrays_cache_extract_guard` without losing `_supercharge_slots`."""
    prompts, decode_fn = _make_toy_codec()
    rtr, routed, _ = _build_test_router_and_sidecar()
    rt = SuperchargeBatchRuntime(rtr, routed, decode_fn=decode_fn)

    class _AllNoneProbeCache:
        def __init__(self, size: int = 2) -> None:
            self.cache: List[Optional[mx.array]] = [None] * size

        def extract(self, idx: int) -> "_AllNoneProbeCache":
            out = _AllNoneProbeCache(len(self.cache))
            # Unpatched `mlx_vlm.models.cache.ArraysCache.extract` subscripts `None` -> `TypeError`
            out.cache = [c[idx : idx + 1] for c in self.cache]  # type: ignore[index]
            return out

    patch_arrays_cache_supercharge_lifecycle(_AllNoneProbeCache)
    assert getattr(_AllNoneProbeCache.extract, "_omlx_none_guard", False) is True

    probe = _AllNoneProbeCache(2)
    probe._supercharge_slots = [rt.make_slot_from_tokens(prompts["zh_spin_direct"], 1)]
    extracted = probe.extract(0)
    assert extracted.cache == [None, None]
    assert hasattr(extracted, "_supercharge_slots")
    assert extracted._supercharge_slots[0].target_lang == "zh"


def test_post_mixer_sidecar_cosine_fade_prevents_tail_drift() -> None:
    """Verify post-mixer sidecar holds `1.0` through `zh_sidecar_full_steps`, cosine-tapers across
    `[full_steps, fade_steps)`, drops to exact `0.0` at `>= fade_steps` on single-token decode,
    and remains `1.0` across multi-token teacher-forced forwards."""
    prompts, decode_fn = _make_toy_codec()
    rtr, routed, ex = _build_test_router_and_sidecar(dim_hc=32, dim_mix=16)
    rt = SuperchargeBatchRuntime(
        rtr,
        routed,
        decode_fn=decode_fn,
        zh_sidecar_full_steps=4,
        zh_sidecar_fade_steps=8,
    )

    c_zh = [_DummyArraysCache(batch_size=1)]
    p_zh = prompts["zh_spin_direct"]
    rt.bind_prompt_batch(c_zh, [p_zh], [p_zh])
    inp_pref = mx.array([p_zh], dtype=mx.int32)
    slots = rt.ensure_slots(c_zh, inp_pref)
    plans_pref = rt.build_step_plan(slots, inp_pref)

    h_pref = mx.broadcast_to(mx.array(ex["spin"])[None, None, :], (1, len(p_zh), 32))
    for lid in (19, 23, 27):
        h_pref, _ = rt.apply_at_layer(lid, h_pref, None, None, slots, plans_pref)
    _ = rt.apply_post_mixer(h_pref[:, :, :16], slots, plans_pref)
    assert slots[0].router.gate_triggered is True
    assert slots[0].answer_decode_steps == 1  # Answer Token #0 already predicted by prefill end

    base_vec = mx.ones((1, 1, 16), dtype=mx.float32) * 0.5
    mx.eval(base_vec)
    full_out = routed.zh_sidecar(base_vec)
    mx.eval(full_out)
    full_shift = float(np.max(np.abs(np.array(full_out) - np.array(base_vec))))
    assert full_shift > 1e-3

    shifts: List[float] = []
    for tok_id in range(10):
        inp1 = mx.array([[300 + tok_id]], dtype=mx.int32)
        pl1 = rt.build_step_plan(slots, inp1)
        out1 = rt.apply_post_mixer(base_vec, slots, pl1)
        mx.eval(out1)
        shifts.append(float(np.max(np.abs(np.array(out1) - np.array(base_vec)))))

    # Steps `answer_decode_steps = 1, 2, 3` (`< 4`) must have exact full shift
    for idx in (0, 1, 2):
        assert abs(shifts[idx] - full_shift) < 1e-6
    # Steps `answer_decode_steps = 4, 5, 6, 7` (`4..7`) must strictly decrease inside `(0, full_shift)`
    for idx in (3, 4, 5, 6):
        assert 0.0 < shifts[idx] < full_shift
        if idx > 3:
            assert shifts[idx] < shifts[idx - 1]
    # Steps `answer_decode_steps >= 8` (`idx >= 7`) must have exact `0.0` shift
    for idx in (7, 8, 9):
        assert shifts[idx] == 0.0

    # Multi-token teacher-forced slice (`seq_len == 6 > 1`) still applies full `1.0` weight even when `answer_decode_steps >= 8`!
    inp_tf = mx.array([[401, 402, 403, 404, 405, 406]], dtype=mx.int32)
    pl_tf = rt.build_step_plan(slots, inp_tf)
    tf_base = mx.broadcast_to(base_vec, (1, 6, 16))
    tf_out = rt.apply_post_mixer(tf_base, slots, pl_tf, advance_step=False)
    mx.eval(tf_out)
    tf_shift = float(np.max(np.abs(np.array(tf_out) - np.array(tf_base))))
    assert abs(tf_shift - full_shift) < 1e-6


if __name__ == "__main__":
    test_token_turn_extraction_and_thinking_inference()
    test_arrays_cache_lifecycle_preserves_slot_isolation()
    test_four_slot_batched_parity_with_single_stream_and_defer_write()
    test_held_back_last_token_and_external_prefill_parity()
    test_live_mlx_batch_generator_deque_insert_and_step()
    test_resolve_supercharged_thinking_budget_effort_and_max_tokens_clamp()
    test_omlx_extract_guard_ordering_and_none_cache_slots()
    test_post_mixer_sidecar_cosine_fade_prevents_tail_drift()
    print("ALL OMLX LIVE PATCH TESTS PASSED")
