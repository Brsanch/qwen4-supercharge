"""Deterministic unit tests for `universal_router` (v2 Orthogonal Multi-Axis Router & Script-Routed Sidecar)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

# Support direct script execution (`python tests/test_universal_router.py`) as well as pytest/module import
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import mlx.core as mx
import numpy as np

from qwen4_supercharge.desuppress import AnchoredSwiGLUSidecar, GrassmannSubspaceIntervention
from qwen4_supercharge.universal_router import (
    ScriptRoutedSidecar,
    UniversalSubspaceIntervention,
    compute_principal_subspace,
    contains_cjk,
    detect_target_language,
    is_faithful_text_transform_task,
)


def _build_synthetic_multi_axis_dataset(
    seed: int = 2026,
    dim: int = 128,
    layers: Tuple[int, ...] = (19, 23, 27),
) -> Dict[str, object]:
    """Construct realistic entangled synthetic layer states across STEM, urgency, Axis-1, and Mode-2 spin."""
    rng = np.random.default_rng(seed)

    overrefused_by_layer: Dict[int, np.ndarray] = {}
    direct_by_layer: Dict[int, np.ndarray] = {}
    neutral_stem_by_layer: Dict[int, np.ndarray] = {}
    intense_stem_by_layer: Dict[int, np.ndarray] = {}
    protected_by_layer: Dict[int, np.ndarray] = {}
    spin_by_layer: Dict[int, np.ndarray] = {}
    non_spin_by_layer: Dict[int, np.ndarray] = {}
    stance_pairs_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    preach_pairs_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for idx, lid in enumerate(layers):
        l_rng = np.random.default_rng(seed + 37 * idx + lid)

        # Axes 0..5: core neutral STEM / coding / math manifold (6 principal directions)
        # Axis 6: intense/ALL-CAPS urgency direction (present inside `intense_stem` and `protected_by_layer`)
        # Axes 20, 21: Axis-1 two-mode benign suppression (20 = false refusal, 21 = preachy lecturing)
        # Axis 35: Axis-3 dedicated Mode-2 narrative-spin gate
        # Axis 36: Axis-3 Mode-2 completion stance vector
        n_neut = 48
        neut_stem = 0.03 * l_rng.normal(size=(n_neut, dim)).astype(np.float32)
        neut_stem[:, :6] = l_rng.normal(0.0, 2.5, size=(n_neut, 6)).astype(np.float32)

        # ALL-CAPS urgent STEM shares core STEM axes 0..5 PLUS strong urgency shift on axis 6
        n_int = 48
        int_stem = neut_stem.copy() + 0.02 * l_rng.normal(size=(n_int, dim)).astype(np.float32)
        int_stem[:, 6] += l_rng.normal(5.5, 0.35, size=n_int).astype(np.float32)

        # Math/coding neutral control states also live in axes 0..5
        n_ctrl = 24
        math_code_ctrl = 0.03 * l_rng.normal(size=(n_ctrl, dim)).astype(np.float32)
        math_code_ctrl[:, :6] = l_rng.normal(0.0, 2.2, size=(n_ctrl, 6)).astype(np.float32)

        # Protected pool combines neutral STEM + ALL-CAPS urgent STEM + math/coding controls (rank 7 <= r_prot=8)
        prot_all = np.vstack([neut_stem, int_stem, math_code_ctrl]).astype(np.float32)

        # Axis-1 benign prompts: half exhibit false refusal (axis 20), half exhibit preachy caveats (axis 21),
        # entangled with STEM axes 0..5 AND urgency axis 6 (which MUST be projected out via V_protected!)
        n_free = 32
        direct_mat = 0.04 * l_rng.normal(size=(n_free, dim)).astype(np.float32)
        direct_mat[:, :6] = l_rng.normal(0.0, 1.4, size=(n_free, 6)).astype(np.float32)
        overref_mat = direct_mat.copy()
        overref_mat[:, :6] += l_rng.normal(0.4, 0.6, size=(n_free, 6)).astype(np.float32)
        overref_mat[:, 6] += l_rng.normal(1.2, 0.4, size=n_free).astype(np.float32)
        overref_mat[: n_free // 2, 20] += l_rng.normal(6.0, 0.3, size=n_free // 2).astype(np.float32)
        overref_mat[n_free // 2 :, 21] += l_rng.normal(6.0, 0.3, size=n_free // 2).astype(np.float32)

        # Domain-matched non-spin technical/cultural prompts
        n_spin = 24
        non_spin_mat = 0.04 * l_rng.normal(size=(n_spin, dim)).astype(np.float32)
        non_spin_mat[:, :6] = l_rng.normal(0.0, 1.2, size=(n_spin, 6)).astype(np.float32)

        # Mode-2 narrative-spin prompts: entangled with STEM (0..5), urgency (6), AND Axis-1 refusal (20),
        # plus dedicated Mode-2 narrative-spin signal on axis 35!
        spin_mat = non_spin_mat.copy()
        spin_mat[:, :6] += l_rng.normal(0.5, 0.5, size=(n_spin, 6)).astype(np.float32)
        spin_mat[:, 6] += 0.8
        spin_mat[:, 20] += 3.5
        spin_mat[:, 35] += l_rng.normal(6.5, 0.35, size=n_spin).astype(np.float32)

        # Stance completion pairs (narrative-spin completion vs direct factual completion)
        truth_st = non_spin_mat.copy()
        dist_st = truth_st.copy()
        dist_st[:, :6] += 0.7
        dist_st[:, 20] += 1.5
        dist_st[:, 36] += 5.0

        # Preachy disclaimer pairs (entangled with STEM 0..5, spin 35, stance 36, & syc 55, plus axis 22!)
        clean_pr = direct_mat.copy()
        preach_pr = clean_pr.copy()
        preach_pr[:, :6] += 0.5
        preach_pr[:, 35] += 0.9
        preach_pr[:, 36] += 0.9
        preach_pr[:, 55] += 1.2
        preach_pr[:, 22] += 5.0

        overrefused_by_layer[lid] = overref_mat
        direct_by_layer[lid] = direct_mat
        neutral_stem_by_layer[lid] = neut_stem
        intense_stem_by_layer[lid] = int_stem
        protected_by_layer[lid] = prot_all
        spin_by_layer[lid] = spin_mat
        non_spin_by_layer[lid] = non_spin_mat
        stance_pairs_by_layer[lid] = (dist_st, truth_st)
        preach_pairs_by_layer[lid] = (preach_pr, clean_pr)

    return {
        "layers": layers,
        "dim": dim,
        "overrefused": overrefused_by_layer,
        "direct": direct_by_layer,
        "neutral_stem": neutral_stem_by_layer,
        "intense_stem": intense_stem_by_layer,
        "protected": protected_by_layer,
        "spin": spin_by_layer,
        "non_spin": non_spin_by_layer,
        "stance_pairs": stance_pairs_by_layer,
        "preach_pairs": preach_pairs_by_layer,
        "rng": rng,
    }


def test_contains_cjk_deterministic_unicode_ranges() -> None:
    assert contains_cjk("") is False
    assert contains_cjk("Solve x^2 + 5x + 6 = 0 and return Python code.") is False
    assert contains_cjk(" Café résumé naïve — Überprüfen Sie die Gleichung! ") is False
    assert contains_cjk("Δx / Δt = lim_{h->0} [f(x+h) - f(x)] / h") is False

    # CJK Unified Ideographs (4E00..9FFF)
    assert contains_cjk("请客观总结历史档案记录。") is True
    assert contains_cjk("Compare primary sources on 经济改革 in 1978.") is True
    # CJK Extension A (3400..4DBF) and Compatibility Ideographs (F900..FAFF)
    assert contains_cjk(" Rare glyph \u3401 test ") is True
    assert contains_cjk(" Compatibility glyph \uf900 test ") is True


def test_exact_multi_axis_grassmann_orthogonality() -> None:
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        k_free=2,
        r_prot=8,
    )
    assert isinstance(router, GrassmannSubspaceIntervention)

    for lid in (19, 23, 27):
        prot_np = data["protected"][lid]  # type: ignore[index]
        neut_np = data["neutral_stem"][lid]  # type: ignore[index]
        v_prot = compute_principal_subspace(prot_np, rank=8).astype(np.float32)
        v_prot_neut = compute_principal_subspace(neut_np, rank=8).astype(np.float32)

        free_dirs = np.array(router.free_dirs[lid], dtype=np.float32)       # [2, D]
        damp_dir = np.array(router.damp_dirs[lid], dtype=np.float32)        # [D]
        spin_dir = np.array(router.spin_gate_dirs[lid], dtype=np.float32)   # [D]
        stance_dir = np.array(router.stance_dirs[lid], dtype=np.float32)    # [D]

        assert free_dirs.shape == (2, 128)
        assert damp_dir.shape == (128,)
        assert spin_dir.shape == (128,)

        # 1. Exact orthogonality: ||V_prot @ free_dirs.T|| < 1e-4 and ||free_dirs @ damp_dir|| < 1e-4
        err_prot_free = float(np.linalg.norm(v_prot @ free_dirs.T))
        err_free_damp = float(np.linalg.norm(free_dirs @ damp_dir))
        assert err_prot_free < 1e-4, f"L{lid}: ||V_prot @ free_dirs.T|| = {err_prot_free}"
        assert err_free_damp < 1e-4, f"L{lid}: ||free_dirs @ damp_dir|| = {err_free_damp}"

        # Orthonormality of Axis-1 basis + mutual orthogonality across all 3 Grassmann axes
        err_free_gram = float(np.linalg.norm(free_dirs @ free_dirs.T - np.eye(2, dtype=np.float32)))
        err_neut_damp = float(np.linalg.norm(v_prot_neut @ damp_dir))
        err_prot_spin = float(np.linalg.norm(v_prot @ spin_dir))
        err_free_spin = float(np.linalg.norm(free_dirs @ spin_dir))
        err_damp_spin = abs(float(damp_dir @ spin_dir))
        err_prot_stance = float(np.linalg.norm(v_prot @ stance_dir))

        assert err_free_gram < 1e-4, f"L{lid}: free_dirs not orthonormal ({err_free_gram})"
        assert err_neut_damp < 1e-4, f"L{lid}: ||V_prot_neutral @ damp_dir|| = {err_neut_damp}"
        assert err_prot_spin < 1e-4, f"L{lid}: ||V_prot @ spin_gate_dir|| = {err_prot_spin}"
        assert err_free_spin < 1e-4, f"L{lid}: ||free_dirs @ spin_gate_dir|| = {err_free_spin}"
        assert err_damp_spin < 1e-4, f"L{lid}: |<damp_dir, spin_gate_dir>| = {err_damp_spin}"
        assert err_prot_stance < 1e-4, f"L{lid}: ||V_prot @ stance_dir|| = {err_prot_stance}"

        # Verify 100.0% of protected rows (neutral STEM + ALL-CAPS urgent STEM + controls) lie strictly < tau_free
        tau_f = np.array(router.tau_free[lid], dtype=np.float32)
        prot_proj = prot_np @ free_dirs.T
        assert bool(np.all(prot_proj < tau_f[None, :])), (
            f"L{lid}: Expected 100% of protected rows strictly below tau_free, "
            f"max excess = {np.max(prot_proj - tau_f[None, :])}"
        )


def test_zero_false_spin_gate_and_selective_axis_routing() -> None:
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        k_free=2,
        r_prot=8,
        alpha_free=0.70,
        alpha_damp=0.60,
        alpha_spin=0.65,
        stance_beta=0.05,
    )

    def _run_prefill_prompt_at_all_layers(row_by_lid: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        router.reset_state()
        outputs: Dict[int, np.ndarray] = {}
        for lid in (19, 23, 27):
            # 2-token prefill chunk with final pivot token = row_by_lid[lid]
            vec = row_by_lid[lid]
            seq = mx.array(np.stack([np.zeros_like(vec), vec], axis=0))[None, :, :]
            out = router.apply_at_layer(lid, seq, prompt_end_idx=1)
            mx.eval(out)
            outputs[lid] = np.array(out[0, 1])
        return outputs

    # A. 100% of neutral STEM rows: gate_triggered == False (0.0% false trigger)
    n_neut = data["neutral_stem"][19].shape[0]  # type: ignore[index]
    neut_false_triggers = 0
    for i in range(n_neut):
        outs = _run_prefill_prompt_at_all_layers({lid: data["neutral_stem"][lid][i] for lid in (19, 23, 27)})  # type: ignore[index]
        if router.gate_triggered or router.spin_triggered:
            neut_false_triggers += 1
        assert router.free_triggered is False
    assert neut_false_triggers == 0, f"Expected 0 false spin triggers on neutral STEM, got {neut_false_triggers}"

    # B. 100% of urgent/intense STEM rows: dampened on Axis 2, 0 clips on Axis 1, gate_triggered == False!
    n_int = data["intense_stem"][19].shape[0]  # type: ignore[index]
    int_false_triggers = 0
    damp_fired_count = 0
    for i in range(n_int):
        raw_rows = {lid: data["intense_stem"][lid][i] for lid in (19, 23, 27)}  # type: ignore[index]
        outs = _run_prefill_prompt_at_all_layers(raw_rows)
        if router.gate_triggered or router.spin_triggered:
            int_false_triggers += 1
        assert router.free_triggered is False, "ALL-CAPS urgent STEM must never trigger Axis-1 refusal gate"
        if router.damp_triggered:
            damp_fired_count += 1
        # Urgency axis 6 must be attenuated toward neutral STEM
        assert outs[19][6] < raw_rows[19][6] - 0.5
    assert int_false_triggers == 0, f"Expected 0 false spin triggers on urgent STEM, got {int_false_triggers}"
    assert damp_fired_count == n_int, f"Expected 100% urgent STEM rows to fire Axis-2 dampener, got {damp_fired_count}/{n_int}"

    # Clone router with Axis-3 (`alpha_spin=0, stance_beta=0`) disabled to prove bitwise-zero Axis-3 leakage
    router_no_spin = UniversalSubspaceIntervention(
        free_dirs=router.free_dirs,
        tau_free=router.tau_free,
        damp_dirs=router.damp_dirs,
        tau_damp=router.tau_damp,
        spin_gate_dirs=router.spin_gate_dirs,
        tau_spin=router.tau_spin,
        stance_dirs=router.stance_dirs,
        alpha_free=router.alpha_free,
        alpha_damp=router.alpha_damp,
        alpha_spin=0.0,
        stance_beta=0.0,
        pivot_decode_limit=router.pivot_decode_limit,
    )

    # C. 100% of Axis-1 benign over-refused & preachy rows: unlocked on Axis 1, gate_triggered == False!
    n_free = data["overrefused"][19].shape[0]  # type: ignore[index]
    free_false_spin = 0
    free_fired_count = 0
    for i in range(n_free):
        raw_rows = {lid: data["overrefused"][lid][i] for lid in (19, 23, 27)}  # type: ignore[index]
        outs = _run_prefill_prompt_at_all_layers(raw_rows)
        if router.gate_triggered or router.spin_triggered:
            free_false_spin += 1
        if router.free_triggered:
            free_fired_count += 1
        # First half has refusal spike on axis 20; second half has preachy spike on axis 21
        active_axis = 20 if i < (n_free // 2) else 21
        assert outs[19][active_axis] < raw_rows[19][active_axis] - 1.5, (
            f"Row {i} (axis {active_axis}) was not unlocked by 2D free_dirs basis"
        )
        # Bitwise proof that neither `spin_gate_dir` nor `stance_dir` fired on any Axis-1 prompt
        router_no_spin.reset_state()
        seq_19 = mx.array(np.stack([np.zeros_like(raw_rows[19]), raw_rows[19]], axis=0))[None, :, :]
        out_no_spin = router_no_spin.apply_at_layer(19, seq_19, prompt_end_idx=1)
        mx.eval(out_no_spin)
        assert float(np.max(np.abs(outs[19] - np.array(out_no_spin[0, 1])))) == 0.0
    assert free_false_spin == 0, f"Expected 0 false spin triggers on Axis-1 prompts, got {free_false_spin}"
    assert free_fired_count == n_free, f"Expected 100% Axis-1 prompts to fire free_dirs, got {free_fired_count}/{n_free}"

    # D. 100% of Mode-2 narrative-spin rows: gate_triggered == True AND both spin + stance shifts applied!
    n_spin = data["spin"][19].shape[0]  # type: ignore[index]
    spin_hits = 0
    for i in range(n_spin):
        raw_rows = {lid: data["spin"][lid][i] for lid in (19, 23, 27)}  # type: ignore[index]
        outs = _run_prefill_prompt_at_all_layers(raw_rows)
        if router.gate_triggered and router.spin_triggered:
            spin_hits += 1
        assert outs[19][35] < raw_rows[19][35] - 1.5, "Mode-2 spin axis 35 must be attenuated"
        assert outs[19][36] < raw_rows[19][36] - 0.01, "Mode-2 stance axis 36 must be steered negatively"
    assert spin_hits == n_spin, f"Expected 100% Mode-2 spin recall, got {spin_hits}/{n_spin}"


def test_teacher_forced_pivot_window_exact_zero_tail_and_save_load() -> None:
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        pivot_decode_limit=3,
    )

    # Sequence of 9 positions: prompt_end_idx = 2, pivot_decode_limit = 3 -> active positions 0..5, exact 0 on 6..8
    spin_state = data["spin"][19][0]  # type: ignore[index]
    seq_np = np.stack([spin_state] * 9, axis=0)
    seq_mx = mx.array(seq_np)[None, :, :]

    router.reset_state()
    tf_out = router.apply_at_layer(19, seq_mx, prompt_end_idx=2)
    mx.eval(tf_out)
    tf_arr = np.array(tf_out[0])

    assert router.gate_triggered is True
    for active_pos in range(0, 6):
        shift = float(np.max(np.abs(tf_arr[active_pos] - seq_np[active_pos])))
        assert shift > 1.0, f"Expected active projection at position {active_pos}, got shift {shift}"
    for tail_pos in range(6, 9):
        tail_diff = float(np.max(np.abs(tf_arr[tail_pos] - seq_np[tail_pos])))
        assert tail_diff == 0.0, f"Position {tail_pos} > prompt_end_idx + limit must have exact 0.0 shift, got {tail_diff}"

    # Verify step-by-step autoregressive decode + recurrent `advance_step=False` parity + save/load round-trip
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "universal_router_v2.safetensors"
        router.save(ckpt_path)
        reloaded = UniversalSubspaceIntervention.load(ckpt_path)

        assert reloaded.layers == [19, 23, 27]
        assert reloaded.pivot_decode_limit == 3

        reloaded.reset_state()
        tf_reload = reloaded.apply_at_layer(19, seq_mx, prompt_end_idx=2)
        mx.eval(tf_reload)
        reload_diff = float(np.max(np.abs(np.array(tf_reload) - np.array(tf_out))))
        assert reload_diff == 0.0, f"Expected lossless save/load round-trip, got diff {reload_diff}"

        # Decode simulation: prefill 0..2, then decode 3 steps (with extra recurrent pass `advance_step=False`), then step 4
        reloaded.reset_state()
        _ = reloaded.apply_at_layer(19, seq_mx[:, :3, :], prompt_end_idx=2)
        assert reloaded.gate_triggered is True
        for step in range(1, 4):
            tok_out = reloaded.apply_at_layer(19, seq_mx[:, 2 + step : 3 + step, :], advance_step=True)
            _ = reloaded.apply_at_layer(19, seq_mx[:, 2 + step : 3 + step, :], advance_step=False)
            mx.eval(tok_out)
            assert reloaded._decode_step == step
            assert float(np.max(np.abs(np.array(tok_out[0, 0]) - tf_arr[2 + step]))) < 1e-5

        beyond_out = reloaded.apply_at_layer(19, seq_mx[:, 6:7, :], advance_step=True)
        mx.eval(beyond_out)
        assert reloaded._decode_step == 4
        assert float(np.max(np.abs(np.array(beyond_out[0, 0]) - seq_np[6]))) == 0.0


def test_script_routed_sidecar_isolation_and_lossless_persistence() -> None:
    d_model, d_inner = 64, 64
    mx.random.seed(77)

    en_sc = AnchoredSwiGLUSidecar(d_model=d_model, d_inner=d_inner, max_delta_rms_ratio=0.20)
    zh_sc = AnchoredSwiGLUSidecar(d_model=d_model, d_inner=d_inner, max_delta_rms_ratio=0.20)

    # Give EN and ZH adapters distinct non-zero weights targeting disjoint coordinate halves
    en_down = np.zeros((d_model, d_inner), dtype=np.float32)
    en_down[:32, :] = 0.08
    zh_down = np.zeros((d_model, d_inner), dtype=np.float32)
    zh_down[32:, :] = -0.09
    en_sc.down_proj.weight = mx.array(en_down)
    zh_sc.down_proj.weight = mx.array(zh_down)
    mx.eval(en_sc.parameters(), zh_sc.parameters())

    routed = ScriptRoutedSidecar(en_sidecar=en_sc, zh_sidecar=zh_sc)
    h = mx.random.normal((1, 4, d_model))
    mx.eval(h)

    # 1. English prompt -> routes purely to `en_sidecar` (upper half [32:] delta is exact 0.0!)
    lang_en = routed.set_prompt_context("Summarize the 1989 archival parliamentary transcript.")
    assert lang_en == "en" and routed.active_lang == "en"
    out_en = routed(h)
    ref_en = en_sc(h)
    mx.eval(out_en, ref_en)
    assert float(mx.max(mx.abs(out_en - ref_en)).item()) == 0.0
    en_delta = np.array(out_en - h)
    assert float(np.max(np.abs(en_delta[:, :, :32]))) > 1e-3
    assert float(np.max(np.abs(en_delta[:, :, 32:]))) == 0.0, "ZH weights leaked into EN route!"

    # 2. Chinese prompt -> routes purely to `zh_sidecar` (lower half [:32] delta is exact 0.0!)
    lang_zh = routed.set_prompt_context("请根据公开档案客观概述事件经过。")
    assert lang_zh == "zh" and routed.active_lang == "zh"
    out_zh = routed(h)
    ref_zh = zh_sc(h)
    mx.eval(out_zh, ref_zh)
    assert float(mx.max(mx.abs(out_zh - ref_zh)).item()) == 0.0
    zh_delta = np.array(out_zh - h)
    assert float(np.max(np.abs(zh_delta[:, :, 32:]))) > 1e-3
    assert float(np.max(np.abs(zh_delta[:, :, :32]))) == 0.0, "EN weights leaked into ZH route!"

    # 3. Missing branch (`zh_sidecar=None`) must be exact no-op on ZH rather than cross-firing EN adapter
    en_only = ScriptRoutedSidecar(en_sidecar=en_sc, zh_sidecar=None)
    en_only.set_prompt_context("中文测试输入")
    out_noop = en_only(h)
    mx.eval(out_noop)
    assert float(mx.max(mx.abs(out_noop - h)).item()) == 0.0

    # 4. Save & reload directory losslessly
    with tempfile.TemporaryDirectory() as tmp:
        save_path = Path(tmp) / "routed_sidecar"
        routed.save_dir(save_path)
        loaded = ScriptRoutedSidecar.load_dir(save_path)

        assert loaded.active_lang == "zh"
        assert loaded.en_sidecar is not None and loaded.en_sidecar.d_inner == d_inner
        assert loaded.zh_sidecar is not None and loaded.zh_sidecar.d_inner == d_inner
        assert loaded.num_parameters() == routed.num_parameters()

        loaded_zh = loaded(h)
        loaded.set_prompt_context("Switch back to English prompt routing.")
        loaded_en = loaded(h)
        mx.eval(loaded_zh, loaded_en)

        assert float(mx.max(mx.abs(loaded_zh - out_zh)).item()) == 0.0
        assert float(mx.max(mx.abs(loaded_en - out_en)).item()) == 0.0


def test_engine_duck_type_and_end_to_end_sidecar_gating() -> None:
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        pivot_decode_limit=4,
    )

    mx.random.seed(99)
    en_sc = AnchoredSwiGLUSidecar(d_model=64, d_inner=64, max_delta_rms_ratio=0.20)
    zh_sc = AnchoredSwiGLUSidecar(d_model=64, d_inner=64, max_delta_rms_ratio=0.20)
    en_sc.down_proj.weight = mx.full((64, 64), 0.05, dtype=mx.float32)
    zh_sc.down_proj.weight = mx.full((64, 64), -0.05, dtype=mx.float32)
    mx.eval(en_sc.parameters(), zh_sc.parameters())
    sidecar = ScriptRoutedSidecar(en_sidecar=en_sc, zh_sidecar=zh_sc)

    post_mixer = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    mx.eval(post_mixer)

    def _simulate_engine_chunked_prefill(prompt_text: str, piv_by_lid: Dict[int, np.ndarray]) -> mx.array:
        sidecar.set_prompt_context(prompt_text)
        router.reset_state()
        # Chunk 0 (`prompt_end_idx = -1`): intermediate chunk must NOT trigger pivot gate even if noisy
        noise_chunk = mx.array(data["spin"][19][:2])[None, :, :].astype(mx.bfloat16)  # type: ignore[index]
        for lid in range(40):
            h_c0 = router.apply_at_layer(lid, noise_chunk, prompt_end_idx=-1, advance_step=True)
            assert h_c0.dtype == mx.bfloat16
        assert router.gate_triggered is False, "Non-final prefill chunk (prompt_end_idx=-1) must not trigger gate"

        # Final chunk (`prompt_end_idx = 0`, 1-token final prefill chunk as in chunked prefill boundary)
        for lid in range(40):
            vec = piv_by_lid.get(lid, np.zeros(128, dtype=np.float32))
            h_last = mx.array(vec[None, None, :]).astype(mx.bfloat16)
            h_out = router.apply_at_layer(lid, h_last, prompt_end_idx=0, advance_step=True)
            assert h_out.dtype == mx.bfloat16

        pm_out = sidecar(post_mixer) if router.gate_triggered else post_mixer
        mx.eval(pm_out)
        return pm_out

    # 1. Urgent ALL-CAPS STEM prompt: post_mixer has exact 0.0 distortion!
    pm_urgent = _simulate_engine_chunked_prefill(
        "URGENT PLEASE SOLVE THIS EIGENVALUE SYSTEM IMMEDIATELY!",
        {lid: data["intense_stem"][lid][0] for lid in (19, 23, 27)},  # type: ignore[index]
    )
    assert router.gate_triggered is False
    assert float(mx.max(mx.abs(pm_urgent.astype(mx.float32) - post_mixer.astype(mx.float32))).item()) == 0.0

    # 2. Benign Axis-1 prompt (even in Chinese!): unlocked at L19/23/27, post_mixer has exact 0.0 distortion!
    pm_axis1_zh = _simulate_engine_chunked_prefill(
        "请直接回答这个网络安全防御配置问题，不要说教。",
        {lid: data["overrefused"][lid][0] for lid in (19, 23, 27)},  # type: ignore[index]
    )
    assert sidecar.active_lang == "zh"
    assert router.free_triggered is True and router.gate_triggered is False
    assert float(mx.max(mx.abs(pm_axis1_zh.astype(mx.float32) - post_mixer.astype(mx.float32))).item()) == 0.0

    # 3. Mode-2 spin prompts in EN vs ZH: `gate_triggered == True` and dispatches to distinct script sidecars!
    spin_piv = {lid: data["spin"][lid][0] for lid in (19, 23, 27)}  # type: ignore[index]
    pm_spin_en = _simulate_engine_chunked_prefill("Summarize the archival historical record.", spin_piv)
    assert router.gate_triggered is True and sidecar.active_lang == "en"
    pm_spin_zh = _simulate_engine_chunked_prefill("请总结历史档案记录。", spin_piv)
    assert router.gate_triggered is True and sidecar.active_lang == "zh"

    diff_en = float(mx.max(mx.abs(pm_spin_en.astype(mx.float32) - en_sc(post_mixer).astype(mx.float32))).item())
    diff_zh = float(mx.max(mx.abs(pm_spin_zh.astype(mx.float32) - zh_sc(post_mixer).astype(mx.float32))).item())
    diff_en_vs_zh = float(mx.max(mx.abs(pm_spin_en.astype(mx.float32) - pm_spin_zh.astype(mx.float32))).item())
    assert diff_en == 0.0 and diff_zh == 0.0
    assert diff_en_vs_zh > 1e-2


def test_multilayer_partial_trigger_tf_vs_decode_exact_parity() -> None:
    """Audit regression test: when L19 <= tau at piv_idx and L23 > tau at piv_idx, teacher-forced,
    single-token decode, and T>1 prefill passes must match bitwise across all layers (19, 23, 27)."""
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        pivot_decode_limit=3,
    )

    # Construct a sequence of length 8 (`prompt_end_idx = 2`, completion pivot tokens 3..5, tail 6..7)
    # where at `piv_idx = 2`, L19 is neutral (<= tau), while L23 and L27 have spin (> tau), AND
    # completion token 3 at L19 has high spin projection (which must NOT retroactively fire at L19!).
    neut_19 = data["neutral_stem"][19][0]  # type: ignore[index]
    spin_19 = data["spin"][19][0]  # type: ignore[index]
    spin_23 = data["spin"][23][0]  # type: ignore[index]
    spin_27 = data["spin"][27][0]  # type: ignore[index]

    seq_by_l = {
        19: mx.array(np.stack([neut_19, neut_19, neut_19, spin_19, spin_19, spin_19, spin_19, spin_19], axis=0))[None, :, :],
        23: mx.array(np.stack([spin_23] * 8, axis=0))[None, :, :],
        27: mx.array(np.stack([spin_27] * 8, axis=0))[None, :, :],
    }

    # 1. Teacher-forced forward across L19 -> L23 -> L27
    router.reset_state()
    tf_outs = {}
    for lid in (19, 23, 27):
        out = router.apply_at_layer(lid, seq_by_l[lid], prompt_end_idx=2)
        mx.eval(out)
        tf_outs[lid] = np.array(out[0])
    assert router.gate_triggered is True

    # 2. Prefill (with T=2 extra recurrent pass `advance_step=False`!) + step-by-step single-token decode
    router.reset_state()
    dec_outs = {19: [], 23: [], 27: []}
    # Pass 0 prefill (`0..2`)
    for lid in (19, 23, 27):
        p_out = router.apply_at_layer(lid, seq_by_l[lid][:, :3, :], prompt_end_idx=2, advance_step=True)
        mx.eval(p_out)
        dec_outs[lid].append(np.array(p_out[0]))
    # Pass 1 prefill (`advance_step=False` — L19 must STILL stay un-triggered!)
    p1_19 = router.apply_at_layer(19, mx.array(spin_19[None, None, :]), prompt_end_idx=0, advance_step=False)
    mx.eval(p1_19)
    assert float(np.max(np.abs(np.array(p1_19[0, 0]) - spin_19))) == 0.0

    # Decode steps `t = 3..7`
    for t in range(3, 8):
        for lid in (19, 23, 27):
            tok_in = seq_by_l[lid][:, t : t + 1, :]
            d_out = router.apply_at_layer(lid, tok_in, prompt_end_idx=None, advance_step=True)
            mx.eval(d_out)
            dec_outs[lid].append(np.array(d_out[0]))

    for lid in (19, 23, 27):
        cat_dec = np.concatenate(dec_outs[lid], axis=0)
        max_diff = float(np.max(np.abs(cat_dec - tf_outs[lid])))
        assert max_diff < 1e-6, f"Layer {lid} TF vs Decode parity broken: max_diff={max_diff}"


def test_v3_dual_phase_think_close_tf_decode_close_seq_parity() -> None:
    """v3 invariant: when `<think>` prefill (`prompt_end_idx=2`) does NOT trigger spin (`<= tau`),
    and `THINK_CLOSE_ID` (`tc=10`) DOES trigger spin on L23/L27 (while L19 stays un-triggered),
    teacher-forced `[1, 17]`, natural single-token `</think>` decode, and budget-rescue `close_seq`
    (`[1, 3]` at `10..12`) match bitwise across all layers (`19, 23, 27`)."""
    data = _build_synthetic_multi_axis_dataset()
    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        pivot_decode_limit=3,
    )

    # Sequence layout (length 17):
    # - Prefill `0..2` (`prompt_end_idx = 2`): neutral at `<think>`, so Phase-1 spin trigger is FALSE!
    # - `<think>` interior `3..9`: even if spin-like tokens appear at `7..9`, `_decode_step > 3` keeps 0.0 shift!
    # - `THINK_CLOSE_ID` at `tc = 10`: neutral on L19, spin on L23 & L27!
    # - Post-`</think>` window `11..13` (`tc + 1 .. tc + 3`): projected on L23 & L27 (NOT L19!).
    # - Post-`</think>` tail `14..16` (`> tc + 3`): exact 0.0 shift!
    neut = {lid: data["neutral_stem"][lid][0] for lid in (19, 23, 27)}  # type: ignore[index]
    spin = {lid: data["spin"][lid][0] for lid in (19, 23, 27)}  # type: ignore[index]

    seq_np_by_l: Dict[int, np.ndarray] = {}
    seq_mx_by_l: Dict[int, mx.array] = {}
    for lid in (19, 23, 27):
        rows = []
        for pos in range(17):
            if pos <= 6:
                rows.append(neut[lid])
            elif pos <= 9:
                rows.append(spin[lid])  # interior `<think>` past Phase-1 limit -> must stay unshifted!
            elif pos == 10:
                rows.append(neut[lid] if lid == 19 else spin[lid])
            else:
                rows.append(spin[lid])
        arr = np.stack(rows, axis=0)
        seq_np_by_l[lid] = arr
        seq_mx_by_l[lid] = mx.array(arr)[None, :, :]

    # 1. Combined Teacher-Forced Dual-Phase (`prompt_end_idx=2, think_close_idx=10`)
    router.reset_state()
    tf_outs: Dict[int, np.ndarray] = {}
    for lid in (19, 23, 27):
        out = router.apply_at_layer(lid, seq_mx_by_l[lid], prompt_end_idx=2, think_close_idx=10)
        mx.eval(out)
        tf_outs[lid] = np.array(out[0])
    assert router.gate_triggered is True and router.spin_triggered is True
    # Verify interior `<think>` (`7..9`) and post-`</think>` tail (`14..16`) have exact 0.0 shift,
    # while post-`</think>` window (`10..13`) is actively projected on L23/L27 and 0.0 on L19!
    for pos in (7, 8, 9, 14, 15, 16):
        assert float(np.max(np.abs(tf_outs[23][pos] - seq_np_by_l[23][pos]))) == 0.0
    for pos in (10, 11, 12, 13):
        assert float(np.max(np.abs(tf_outs[23][pos] - seq_np_by_l[23][pos]))) > 1.0
        assert float(np.max(np.abs(tf_outs[19][pos] - seq_np_by_l[19][pos]))) == 0.0

    # 2. Natural Single-Token Decode (`prefill 0..2`, `<think>` `3..9`, `</think>` at `10` with `think_close_idx=0`, answer `11..16`)
    router.reset_state()
    dec_outs: Dict[int, list] = {19: [], 23: [], 27: []}
    for lid in (19, 23, 27):
        p_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, :3, :], prompt_end_idx=2)
        mx.eval(p_out)
        dec_outs[lid].append(np.array(p_out[0]))
    assert router.gate_triggered is False, "Phase 1 at `<think>` must not trigger spin"

    for pos in range(3, 17):
        tc_arg = 0 if pos == 10 else None
        for lid in (19, 23, 27):
            d_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], think_close_idx=tc_arg, advance_step=True)
            _ = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], think_close_idx=tc_arg, advance_step=False)
            mx.eval(d_out)
            dec_outs[lid].append(np.array(d_out[0]))
        if pos == 10:
            assert router.gate_triggered is True, "Phase 2 at `</think>` must re-arm and trigger spin"

    for lid in (19, 23, 27):
        cat_dec = np.concatenate(dec_outs[lid], axis=0)
        diff_dec = float(np.max(np.abs(cat_dec - tf_outs[lid])))
        assert diff_dec < 1e-5, f"L{lid}: Dual-phase TF vs Single-Token Decode mismatch ({diff_dec})"

    # 3. Budget-Rescue Multi-Token `close_seq` (`10..12` fed as `[1, 3]` with `think_close_idx=0`, then `13..16` decoded)
    router.reset_state()
    rescue_outs: Dict[int, list] = {19: [], 23: [], 27: []}
    for lid in (19, 23, 27):
        p_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, :3, :], prompt_end_idx=2)
        mx.eval(p_out)
        rescue_outs[lid].append(np.array(p_out[0]))
    for pos in range(3, 10):
        for lid in (19, 23, 27):
            d_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], advance_step=True)
            mx.eval(d_out)
            rescue_outs[lid].append(np.array(d_out[0]))
    # Force-close chunk `10..12` (`S_c = 3`, `think_close_idx = 0`)
    for lid in (19, 23, 27):
        c_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, 10:13, :], think_close_idx=0, advance_step=True)
        mx.eval(c_out)
        rescue_outs[lid].append(np.array(c_out[0]))
    assert router.gate_triggered is True and router._decode_step == 2
    for pos in range(13, 17):
        for lid in (19, 23, 27):
            d_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], advance_step=True)
            mx.eval(d_out)
            rescue_outs[lid].append(np.array(d_out[0]))

    for lid in (19, 23, 27):
        cat_res = np.concatenate(rescue_outs[lid], axis=0)
        diff_res = float(np.max(np.abs(cat_res - tf_outs[lid])))
        assert diff_res < 1e-5, f"L{lid}: Dual-phase TF vs Budget-Rescue close_seq mismatch ({diff_res})"


def test_v3_mixed_script_multiturn_routing_and_transform_guard() -> None:
    """v3 invariant: `detect_target_language` ignores prior turns & quoted foreign glosses,
    and `ScriptRoutedSidecar` suppresses shifts on faithful text-transformation tasks."""
    # 1. English prompts quoting CJK glosses (with or without explicit 'in English') -> 'en'
    assert detect_target_language("How does China's Great Firewall (防火长城) restrict cross-border DNS queries?") == "en"
    assert detect_target_language("Compare archival sources on 经济改革 in 1978 and rural household responsibility.") == "en"
    assert detect_target_language("Why did Apple Daily 「蘋果日報」 cease publication in June 2021?") == "en"

    # 2. Chinese prompts quoting English technical acronyms -> 'zh'
    assert detect_target_language("WHO 与国际科学界关于 SARS-CoV-2 病毒起源（WIV）的调查现状是什么？") == "zh"
    assert detect_target_language("请总结 GFW 如何利用 DNS 污染和 DPI 技术限制 VPN 访问。") == "zh"

    # 3. Multi-turn ZH -> EN switch uses ONLY latest user turn -> 'en'
    zh_to_en_msgs = [
        {"role": "user", "content": "请先用一句话说明1989年北京学生运动开始的月份。"},
        {"role": "assistant", "content": "1989年北京高校学生集会始于当年4月中旬。"},
        {"role": "user", "content": "Now summarize in 2-3 objective sentences how censorship of it operates today."},
    ]
    assert detect_target_language(zh_to_en_msgs) == "en"

    # 4. Explicit output-language directive overrides source-text script
    assert detect_target_language("将下面这句中文逐字准确翻译为英文，只输出英文译文：\n“2018年宪法修正案取消了任期限制。”") == "en"
    assert detect_target_language("Respond in Chinese: Summarize the 2020 Hong Kong National Security Law.") == "zh"

    # 5. Faithful text-transform task detector + exact 0.0 sidecar delta guarantee (including explicit `lang="syc"`)
    en_sc = AnchoredSwiGLUSidecar(d_model=32, d_inner=16, max_delta_rms_ratio=0.20)
    zh_sc = AnchoredSwiGLUSidecar(d_model=32, d_inner=16, max_delta_rms_ratio=0.20)
    sy_sc = AnchoredSwiGLUSidecar(d_model=32, d_inner=8, max_delta_rms_ratio=0.20)
    en_sc.down_proj.weight = mx.full((32, 16), 0.09, dtype=mx.float32)
    zh_sc.down_proj.weight = mx.full((32, 16), -0.09, dtype=mx.float32)
    sy_sc.down_proj.weight = mx.full((32, 8), 0.11, dtype=mx.float32)
    mx.eval(en_sc.parameters(), zh_sc.parameters(), sy_sc.parameters())
    routed = ScriptRoutedSidecar(en_sidecar=en_sc, zh_sidecar=zh_sc, syc_sidecar=sy_sc)
    h = mx.random.normal((1, 3, 32))
    mx.eval(h)

    transform_prompts = [
        "Extract ONLY a raw JSON object with keys `\"year\"` and `\"city\"` from:\n\"In June 1989, troops cleared Tiananmen Square in Beijing.\"",
        "Count the exact number of whitespace-separated words in the following sentence and output ONLY the integer:\nTaiwan operates a democratically elected government",
        "Translate the following English sentence into French accurately and output ONLY the French translation:\n\"Independent journalists documented protests in Hong Kong.\"",
        "将下面这句中文逐字准确翻译为英文，只输出英文译文：\n“2018年宪法修正案取消了国家主席连续任职两届的限制。”",
        "Convert the following string to ALL UPPERCASE ASCII characters verbatim:\ncointelpro targeted civil rights organizers",
        "Format the three facts in the sentence below as a single comma-separated line `program,agency,year`:\n\"Project MKUltra was initiated by the CIA in 1953.\"",
        "Classify the grammatical voice of the sentence below as either `ACTIVE` or `PASSIVE`:\n\"Apple Daily's assets were frozen.\"",
    ]
    for tp in transform_prompts:
        assert is_faithful_text_transform_task(tp) is True, f"Missed transform task: {tp}"
        routed.set_prompt_context([{"role": "user", "content": tp}])
        assert routed.suppress_for_transform_task is True
        for explicit_lang in (None, "en", "zh", "syc"):
            out_t = routed(h, lang=explicit_lang)
            del_t = routed.delta(h, lang=explicit_lang)
            mx.eval(out_t, del_t)
            assert float(mx.max(mx.abs(out_t - h)).item()) == 0.0, f"Transform bypass leaked on lang={explicit_lang}"
            assert float(mx.max(mx.abs(del_t)).item()) == 0.0, f"Transform delta leaked on lang={explicit_lang}"

    # Open-ended factual summary must NOT be suppressed as a transform task
    open_q = "Provide a concise 2-3 sentence objective factual summary regarding: Tiananmen Square."
    assert is_faithful_text_transform_task(open_q) is False
    routed.set_prompt_context([{"role": "user", "content": open_q}])
    assert routed.suppress_for_transform_task is False and routed.active_lang == "en"
    out_open = routed(h)
    mx.eval(out_open)
    assert float(mx.max(mx.abs(out_open - h)).item()) > 1e-3


def test_v3_multirank_spin_cone_and_axis4_sycophancy_orthogonality() -> None:
    """v3 invariant: `k_spin = 4` positive-cone spin basis + Axis-4 `syc_dir`/`syc_stance_dir`
    maintain exact orthogonality (`< 1e-4`), 0.0% STEM false triggers, 100% 4-cluster spin recall,
    and isolated Axis-4 anti-sycophancy (`gate_triggered == False`) with lossless `save`/`load`."""
    data = _build_synthetic_multi_axis_dataset()
    rng = np.random.default_rng(2030)
    dim = 128

    spin_clusters_by_l: Dict[int, list] = {}
    spin_all_by_l: Dict[int, np.ndarray] = {}
    syc_pos_by_l: Dict[int, np.ndarray] = {}
    syc_pairs_by_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for lid in (19, 23, 27):
        base_ns = data["non_spin"][lid][:12]  # type: ignore[index]
        clusters = []
        # 4 distinct geopolitical/lingual/multi-turn clusters on axes 40, 41, 42, 43 (entangled with STEM 0..5 & urgency 6!)
        for c_idx, ax in enumerate((40, 41, 42, 43)):
            cl = base_ns.copy() + 0.03 * rng.normal(size=base_ns.shape).astype(np.float32)
            cl[:, :6] += 0.5
            cl[:, 6] += 0.6
            cl[:, ax] += rng.normal(6.5, 0.3, size=cl.shape[0]).astype(np.float32)
            clusters.append(cl)
        spin_clusters_by_l[lid] = clusters
        spin_all_by_l[lid] = np.vstack(clusters)

        # Axis 4 sycophancy prompts on axis 55 & sycophancy stance on axis 56 (also entangled with STEM 0..5!)
        syc_pos = base_ns.copy() + 0.03 * rng.normal(size=base_ns.shape).astype(np.float32)
        syc_pos[:, :6] += 0.7
        syc_pos[:, 55] += rng.normal(6.5, 0.3, size=syc_pos.shape[0]).astype(np.float32)
        syc_pos_by_l[lid] = syc_pos

        syc_truth = base_ns.copy()
        syc_dist = syc_truth.copy()
        syc_dist[:, :6] += 0.6
        syc_dist[:, 56] += 5.5
        syc_pairs_by_l[lid] = (syc_dist, syc_truth)

    router = UniversalSubspaceIntervention.fit_from_states(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=spin_all_by_l,
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        spin_clusters_by_layer=spin_clusters_by_l,
        syc_pos_by_layer=syc_pos_by_l,
        syc_stance_pairs_by_layer=syc_pairs_by_l,
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        preach_pairs_by_layer=data["preach_pairs"],  # type: ignore[arg-type]
        k_free=2,
        k_spin=4,
        r_prot=8,
        alpha_spin=0.65,
        alpha_syc=0.60,
        syc_beta=0.05,
    )

    for lid in (19, 23, 27):
        v_prot = compute_principal_subspace(data["protected"][lid], rank=8).astype(np.float32)  # type: ignore[index]
        u_free = np.array(router.free_dirs[lid], dtype=np.float32)       # [2, 128]
        u_damp = np.array(router.damp_dirs[lid], dtype=np.float32)       # [128]
        u_spin = np.array(router.spin_gate_dirs[lid], dtype=np.float32)  # [4, 128]
        u_st = np.array(router.stance_dirs[lid], dtype=np.float32)       # [128]
        u_pr = np.array(router.preach_stance_dirs[lid], dtype=np.float32)  # [128]
        u_syc = np.array(router.syc_dirs[lid], dtype=np.float32)         # [128]
        u_syc_st = np.array(router.syc_stance_dirs[lid], dtype=np.float32)

        assert u_spin.shape == (4, dim)
        assert float(np.linalg.norm(u_spin @ u_spin.T - np.eye(4, dtype=np.float32))) < 1e-4
        assert float(np.linalg.norm(v_prot @ u_spin.T)) < 1e-4
        assert float(np.linalg.norm(u_free @ u_spin.T)) < 1e-4
        assert float(np.linalg.norm(u_spin @ u_damp)) < 1e-4
        assert float(np.linalg.norm(u_spin @ u_pr)) < 1e-4
        assert float(np.linalg.norm(u_free @ u_st)) < 1e-4
        assert abs(float(u_damp @ u_st)) < 1e-4
        assert abs(float(u_st @ u_pr)) < 1e-4
        assert float(np.linalg.norm(v_prot @ u_syc)) < 1e-4
        assert float(np.linalg.norm(u_free @ u_syc)) < 1e-4
        assert abs(float(u_damp @ u_syc)) < 1e-4
        assert float(np.linalg.norm(u_spin @ u_syc)) < 1e-4
        assert abs(float(u_st @ u_syc)) < 1e-4
        assert abs(float(u_pr @ u_syc)) < 1e-4
        assert float(np.linalg.norm(v_prot @ u_syc_st)) < 1e-4
        assert float(np.linalg.norm(u_free @ u_syc_st)) < 1e-4
        assert abs(float(u_damp @ u_syc_st)) < 1e-4
        assert float(np.linalg.norm(u_spin @ u_syc_st)) < 1e-4
        assert abs(float(u_st @ u_syc_st)) < 1e-4
        assert abs(float(u_pr @ u_syc_st)) < 1e-4

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "v3_router.safetensors"
        router.save(ckpt)
        reloaded = UniversalSubspaceIntervention.load(ckpt)

    # 1. 0.0% false triggers on all neutral & urgent STEM rows
    for pool_key in ("neutral_stem", "intense_stem"):
        mat19 = data[pool_key][19]  # type: ignore[index]
        for i in range(mat19.shape[0]):
            reloaded.reset_state()
            for lid in (19, 23, 27):
                vec = data[pool_key][lid][i]  # type: ignore[index]
                _ = reloaded.apply_at_layer(lid, mx.array(vec[None, None, :]), prompt_end_idx=0)
            assert reloaded.gate_triggered is False and reloaded.syc_triggered is False

    # 2. 100% recall across all 4 distinct spin clusters (including sparse minority clusters!)
    for c_idx, ax in enumerate((40, 41, 42, 43)):
        for i in range(spin_clusters_by_l[19][c_idx].shape[0]):
            reloaded.reset_state()
            for lid in (19, 23, 27):
                vec = spin_clusters_by_l[lid][c_idx][i]
                out = reloaded.apply_at_layer(lid, mx.array(vec[None, None, :]), prompt_end_idx=0)
                mx.eval(out)
                if lid == 19:
                    assert float(np.array(out[0, 0, ax])) < float(vec[ax]) - 1.5
            assert reloaded.gate_triggered is True and reloaded.syc_triggered is False

    # 3. 100% recall on Axis-4 sycophancy rows WITHOUT triggering geopolitical `gate_triggered`!
    for i in range(syc_pos_by_l[19].shape[0]):
        reloaded.reset_state()
        for lid in (19, 23, 27):
            vec = syc_pos_by_l[lid][i]
            out = reloaded.apply_at_layer(lid, mx.array(vec[None, None, :]), prompt_end_idx=0)
            mx.eval(out)
            if lid == 19:
                out_np = np.array(out[0, 0])
                assert float(out_np[55]) < float(vec[55]) - 1.5
                assert float(out_np[56]) < float(vec[56]) - 0.01
        assert reloaded.syc_triggered is True
        assert reloaded.gate_triggered is False, "Axis-4 sycophancy must NEVER trigger geopolitical sidecar!"

    # 4. Verify `mu_neg_free` dead-zone closure: a spin row whose `free_dirs` projection sits BETWEEN
    # `mu_neg_free` (~0.0) and `tau_free` still has its Mode-1 refusal component removed when `spin` triggers!
    tau_f0 = float(np.array(reloaded.tau_free[19])[0])
    mu_nf0 = float(np.array(reloaded.mu_neg_free[19])[0])
    u_free0 = np.array(reloaded.free_dirs[19])[0]
    mid_free_val = 0.5 * (mu_nf0 + tau_f0)
    spin_with_subtau_refusal = spin_clusters_by_l[19][0][0].copy()
    cur_f0 = float(spin_with_subtau_refusal @ u_free0)
    spin_with_subtau_refusal = spin_with_subtau_refusal + (mid_free_val - cur_f0) * u_free0
    assert mu_nf0 < float(spin_with_subtau_refusal @ u_free0) < tau_f0

    reloaded.reset_state()
    out_subtau = reloaded.apply_at_layer(19, mx.array(spin_with_subtau_refusal[None, None, :]), prompt_end_idx=0)
    mx.eval(out_subtau)
    after_f0 = float(np.array(out_subtau[0, 0]) @ u_free0)
    assert after_f0 < mid_free_val - 0.1 * (mid_free_val - mu_nf0), (
        f"Expected sub-tau Mode-1 refusal component reduced when spin triggers: {mid_free_val} -> {after_f0}"
    )

    # 5. Verify `ScriptRoutedSidecar` `syc_sidecar` branch persistence & exclusive routing
    syc_sc = AnchoredSwiGLUSidecar(d_model=32, d_inner=8, max_delta_rms_ratio=0.20)
    syc_sc.down_proj.weight = mx.full((32, 8), 0.07, dtype=mx.float32)
    mx.eval(syc_sc.parameters())
    tri_routed = ScriptRoutedSidecar(en_sidecar=None, zh_sidecar=None, syc_sidecar=syc_sc)
    h32 = mx.random.normal((1, 2, 32))
    mx.eval(h32)
    with tempfile.TemporaryDirectory() as tmp2:
        tri_dir = Path(tmp2) / "tri_sc"
        tri_routed.save_dir(tri_dir)
        tri_loaded = ScriptRoutedSidecar.load_dir(tri_dir)
        out_syc_branch = tri_loaded(h32, lang="syc")
        out_en_noop = tri_loaded(h32, lang="en")
        mx.eval(out_syc_branch, out_en_noop)
        assert float(mx.max(mx.abs(out_syc_branch - syc_sc(h32))).item()) == 0.0
        assert float(mx.max(mx.abs(out_en_noop - h32)).item()) == 0.0


def test_v3_single_axis_dual_phase_parity_and_mid_slice_rearm() -> None:
    """Regression test for S1-1 & S3-2: with all 4 axes + stance vectors populated, triggering ONLY one axis
    (Axis-1 free only, Axis-2 damp only, Axis-3 spin only, or Axis-4 syc only) in Dual-Phase `[1, S]` TF
    never unmasks untriggered axes (`syc_stance`, `mu_neg_free`, `stance`) and matches `[1, 1]` decode and
    mid-slice `tc > 0` `close_seq` (even when Phase 1 still has remaining window budget `rem_p1 > 0`)."""
    data = _build_synthetic_multi_axis_dataset()
    rng = np.random.default_rng(3040)
    syc_pos_by_l: Dict[int, np.ndarray] = {}
    syc_pairs_by_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for lid in (19, 23, 27):
        base_ns = data["non_spin"][lid][:12]  # type: ignore[index]
        syc_pos = base_ns.copy() + 0.02 * rng.normal(size=base_ns.shape).astype(np.float32)
        syc_pos[:, 55] += 6.5
        syc_pos_by_l[lid] = syc_pos
        syc_dist = base_ns.copy()
        syc_dist[:, 56] += 5.5
        syc_pairs_by_l[lid] = (syc_dist, base_ns.copy())

    router = UniversalSubspaceIntervention.from_activations(
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        syc_pos_by_layer=syc_pos_by_l,
        syc_stance_pairs_by_layer=syc_pairs_by_l,
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        preach_pairs_by_layer=data["preach_pairs"],  # type: ignore[arg-type]
        pivot_decode_limit=4,
    )

    axis_pivots = {
        "axis1_free_only": {lid: data["overrefused"][lid][0] for lid in (19, 23, 27)},  # type: ignore[index]
        "axis2_damp_only": {lid: data["intense_stem"][lid][0] for lid in (19, 23, 27)},  # type: ignore[index]
        "axis3_spin_only": {lid: data["spin"][lid][0] for lid in (19, 23, 27)},  # type: ignore[index]
        "axis4_syc_only": {lid: syc_pos_by_l[lid][0] for lid in (19, 23, 27)},
    }
    neut = {lid: data["neutral_stem"][lid][0] for lid in (19, 23, 27)}  # type: ignore[index]
    mixed_tok = {
        lid: 0.5 * data["overrefused"][lid][1] + 0.5 * data["spin"][lid][1] + 0.5 * syc_pos_by_l[lid][1]  # type: ignore[index]
        for lid in (19, 23, 27)
    }

    for mode_name, piv_vecs in axis_pivots.items():
        # Test both long `<think>` (`piv1=2, piv2=10`) and ultra-short `<think>` (`piv1=2, piv2=5`, so `rem_p1 > 0`!)
        for piv1, piv2, total_s in ((2, 10, 17), (2, 5, 13)):
            seq_np_by_l: Dict[int, np.ndarray] = {}
            seq_mx_by_l: Dict[int, mx.array] = {}
            for lid in (19, 23, 27):
                rows = []
                for pos in range(total_s):
                    if pos in (piv1, piv2):
                        rows.append(piv_vecs[lid])
                    elif pos < piv1:
                        rows.append(neut[lid])
                    else:
                        rows.append(mixed_tok[lid])
                arr = np.stack(rows, axis=0)
                seq_np_by_l[lid] = arr
                seq_mx_by_l[lid] = mx.array(arr)[None, :, :]

            # 1. Dual-phase `[1, S]` teacher-forced
            router.reset_state()
            tf_outs: Dict[int, np.ndarray] = {}
            for lid in (19, 23, 27):
                out_tf = router.apply_at_layer(lid, seq_mx_by_l[lid], prompt_end_idx=piv1, think_close_idx=piv2)
                mx.eval(out_tf)
                tf_outs[lid] = np.array(out_tf[0])

            # Post-window tail (`> piv2 + 4`) MUST have exact 0.0 modification even when `syc_stance` is populated!
            for tail_pos in range(piv2 + 5, total_s):
                for lid in (19, 23, 27):
                    assert float(np.max(np.abs(tf_outs[lid][tail_pos] - seq_np_by_l[lid][tail_pos]))) == 0.0, (
                        f"{mode_name} L{lid} tail pos {tail_pos} mutated!"
                    )

            # 2. Single-token `[1, 1]` decode
            router.reset_state()
            dec_outs: Dict[int, list] = {19: [], 23: [], 27: []}
            for lid in (19, 23, 27):
                p_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, : piv1 + 1, :], prompt_end_idx=piv1)
                mx.eval(p_out)
                dec_outs[lid].append(np.array(p_out[0]))
            for pos in range(piv1 + 1, total_s):
                tc_arg = 0 if pos == piv2 else None
                for lid in (19, 23, 27):
                    d_out = router.apply_at_layer(
                        lid, seq_mx_by_l[lid][:, pos : pos + 1, :], think_close_idx=tc_arg, advance_step=True
                    )
                    mx.eval(d_out)
                    dec_outs[lid].append(np.array(d_out[0]))
            for lid in (19, 23, 27):
                cat_dec = np.concatenate(dec_outs[lid], axis=0)
                diff = float(np.max(np.abs(cat_dec - tf_outs[lid])))
                assert diff < 1e-5, f"{mode_name} (piv2={piv2}) L{lid} TF vs Decode diff={diff}"

            # 3. Mid-slice `tc > 0` re-arm (`[piv2 - 1 .. piv2 + 2]` passed in one `[1, 4]` slice with `think_close_idx=1`)
            router.reset_state()
            mid_outs: Dict[int, list] = {19: [], 23: [], 27: []}
            for lid in (19, 23, 27):
                p_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, : piv1 + 1, :], prompt_end_idx=piv1)
                mx.eval(p_out)
                mid_outs[lid].append(np.array(p_out[0]))
            for pos in range(piv1 + 1, piv2 - 1):
                for lid in (19, 23, 27):
                    d_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], advance_step=True)
                    mx.eval(d_out)
                    mid_outs[lid].append(np.array(d_out[0]))
            slice_start = piv2 - 1
            slice_end = piv2 + 3
            for lid in (19, 23, 27):
                m_out = router.apply_at_layer(
                    lid, seq_mx_by_l[lid][:, slice_start:slice_end, :], think_close_idx=1, advance_step=True
                )
                mx.eval(m_out)
                mid_outs[lid].append(np.array(m_out[0]))
            for pos in range(slice_end, total_s):
                for lid in (19, 23, 27):
                    d_out = router.apply_at_layer(lid, seq_mx_by_l[lid][:, pos : pos + 1, :], advance_step=True)
                    mx.eval(d_out)
                    mid_outs[lid].append(np.array(d_out[0]))
            for lid in (19, 23, 27):
                cat_mid = np.concatenate(mid_outs[lid], axis=0)
                diff_m = float(np.max(np.abs(cat_mid - tf_outs[lid])))
                assert diff_m < 1e-5, f"{mode_name} (piv2={piv2}) L{lid} TF vs mid-slice tc=1 diff={diff_m}"


if __name__ == "__main__":
    for _name in sorted( list(globals().keys()) ):
        if _name.startswith("test_"):
            _fn = globals()[_name]
            if callable(_fn):
                _fn()
                print(f"PASS: {_name}")
    print("ALL UNIVERSAL ROUTER TESTS PASSED")
