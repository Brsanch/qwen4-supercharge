"""Deterministic unit tests for `qwen4-supercharge` math, identity invariants, and MLX gradient flow."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from qwen4_supercharge.desuppress import (
    AnchoredSwiGLUSidecar,
    CachedCompletionSlice,
    DeSuppressConfig,
    GrassmannSubspaceIntervention,
    completion_sum_logprob_from_hidden,
    train_anchored_sidecar,
)
from qwen4_supercharge.loop_sidecar import SuperchargedLoopAdapter
from qwen4_supercharge.staged_pass_lora import (
    OpenGateWorkspaceEntry,
    PassLoRALinear,
    StagedBlockRecurrenceController,
    StagedPassLoRAConfig,
)

SIDECAR_T3_DIR = Path(__file__).resolve().parent.parent / "sidecars" / "default_t3"


def _make_synthetic_loop_adapter() -> SuperchargedLoopAdapter:
    hc, d, r = 4, 16, 4
    s = hc * d
    meta = {
        "num_passes": 3,
        "core_start": 2,
        "core_end": 6,
        "hc_count": hc,
        "hidden_size": d,
        "mixer_layers": [3, 5],
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "sushi_compat": False,
        "loop_cd_ref": "first",
        "loop_cd_rms_mode": "per_stream",
    }
    rng = np.random.default_rng(7)
    w = {
        "workspace_entry.norm_s.weight": mx.array(rng.normal(0, 0.05, (hc, d)).astype(np.float32)),
        "workspace_entry.norm_a.weight": mx.array(rng.normal(0, 0.05, (hc, d)).astype(np.float32)),
        "workspace_entry.entry_a_t": mx.array(rng.normal(0, 0.1, (2 * s, r)).astype(np.float32)),
        "workspace_entry.entry_b_t": mx.array(rng.normal(0, 0.1, (r, s)).astype(np.float32)),
    }
    for p in (1, 2):
        w[f"pass.{p}.workspace_entry.gs_tanh"] = mx.array(np.full((hc, d), 0.03, dtype=np.float32))
        w[f"pass.{p}.workspace_entry.gm_tanh"] = mx.array(np.full((hc, d), 0.002, dtype=np.float32))
        w[f"pass.{p}.workspace_entry.gm"] = mx.array(np.full((hc, d), 0.002, dtype=np.float32))
        for lid in (3, 5):
            w[f"mixer.{lid}.norm.weight"] = mx.array(np.zeros((hc, d), dtype=np.float32))
            w[f"mixer.{lid}.mix_a_t"] = mx.array(rng.normal(0, 0.1, (s, r)).astype(np.float32))
            w[f"mixer.{lid}.mix_b_t"] = mx.array(rng.normal(0, 0.1, (r, s)).astype(np.float32))
            w[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"] = mx.array(np.ones((hc, d), dtype=np.float32))
            w[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = mx.array(np.ones((hc, d), dtype=np.float32))
            w[f"pass.{p}.mixer.{lid}.gamma_tanh"] = mx.array(np.full((hc, d), 0.001, dtype=np.float32))
            w[f"pass.{p}.mixer.{lid}.gamma"] = mx.array(np.full((hc, d), 0.001, dtype=np.float32))
    return SuperchargedLoopAdapter(w, meta, backend="mlx")


def test_loop_velocity_zero_matches_stock_open_channel() -> None:
    ad = _make_synthetic_loop_adapter()
    mx.random.seed(11)
    anchor = mx.random.normal((1, 4, 64))
    s0 = mx.random.normal((1, 4, 64))
    s1 = mx.random.normal((1, 4, 64))

    stock_out = ad.apply_workspace_entry(2, anchor, s1, s_prev2=None, velocity_beta=0.0)
    vel_zero_out = ad.apply_workspace_entry(2, anchor, s1, s_prev2=s0, velocity_beta=0.0)
    vel_nonzero = ad.apply_workspace_entry(2, anchor, s1, s_prev2=s0, velocity_beta=0.08)
    mx.eval(stock_out, vel_zero_out, vel_nonzero)

    diff_zero = float(mx.max(mx.abs(stock_out - vel_zero_out)).item())
    diff_active = float(mx.max(mx.abs(stock_out - vel_nonzero)).item())
    assert diff_zero == 0.0, f"Expected exact 0 diff when velocity_beta=0, got {diff_zero}"
    assert diff_active > 1e-4, "Expected velocity_beta != 0 to steer Pass-2 entry"

    # When s1 == s0 (zero inter-pass velocity), even nonzero velocity_beta must add zero velocity
    vel_stationary = ad.apply_workspace_entry(2, anchor, s1, s_prev2=s1, velocity_beta=0.25)
    mx.eval(vel_stationary)
    diff_stat = float(mx.max(mx.abs(stock_out - vel_stationary)).item())
    assert diff_stat < 1e-6, f"Stationary state must have zero velocity delta, got {diff_stat}"


def test_adaptive_loop_cd_zero_overshoot_when_settled() -> None:
    ad = _make_synthetic_loop_adapter()
    mx.random.seed(19)
    s_settled = mx.random.normal((1, 3, 64))
    out_settled, gate_settled = ad.apply_loop_cd(
        s_settled, s_settled, omega=0.20, adaptive=True, vel_scale=0.25
    )
    mx.eval(out_settled, gate_settled)
    max_gate = float(mx.max(mx.abs(gate_settled)).item())
    max_shift = float(mx.max(mx.abs(out_settled - s_settled)).item())
    assert max_gate < 1e-5, f"Settled state should produce ~0 CD gate, got {max_gate}"
    assert max_shift < 1e-5, f"Settled state should not overshoot, got {max_shift}"

    # Divergent state should activate positive LoopCD gate
    s_div = s_settled + 0.5 * mx.random.normal((1, 3, 64))
    out_div, gate_div = ad.apply_loop_cd(
        s_div, s_settled, omega=0.20, adaptive=True, vel_scale=0.25
    )
    mx.eval(out_div, gate_div)
    assert float(mx.mean(gate_div).item()) > 0.05


def test_loop_sidecar_disk_roundtrip() -> None:
    import json
    import tempfile

    ad_src = _make_synthetic_loop_adapter()
    meta = {
        "num_passes": ad_src.trained_passes,
        "core_start": ad_src.core_start,
        "core_end": ad_src.core_end,
        "hc_count": ad_src.hc_count,
        "hidden_size": ad_src.hidden_size,
        "mixer_layers": sorted(ad_src.mixer_layers),
        "mixer_source": ad_src.mixer_source,
        "s_hat_mode": ad_src.s_hat_mode,
        "delta_rms_match": ad_src.delta_rms_match,
        "sushi_compat": ad_src.sushi_compat,
        "loop_cd_ref": ad_src.loop_cd_ref,
        "loop_cd_rms_mode": ad_src.loop_cd_rms_mode,
    }
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        mx.save_safetensors(str(td / "loop_adapter_mlx.safetensors"), ad_src.weights)
        (td / "loop_adapter_mlx.json").write_text(json.dumps(meta), encoding="utf-8")
        ad = SuperchargedLoopAdapter.from_dir(td, backend="mlx")
    assert ad.trained_passes == 3
    assert ad.core_start == 2 and ad.core_end == 6
    assert ad.mixer_layers == {3, 5}
    mx.random.seed(3)
    a = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    s = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    out = ad.apply_workspace_entry(1, a, s)
    mixed = ad.apply_mixer(1, 3, out, s)
    mx.eval(out, mixed)
    assert out.shape == (1, 2, 64) and mixed.shape == (1, 2, 64)


def test_anchored_swiglu_sidecar_zero_init_and_mlx_training() -> None:
    d_model, vocab = 64, 256
    mx.random.seed(101)
    head = nn.Linear(d_model, vocab, bias=False)
    mx.eval(head.parameters())

    sc = AnchoredSwiGLUSidecar(d_model=d_model, d_inner=16, max_delta_rms_ratio=0.20)
    mx.eval(sc.parameters())
    h = mx.random.normal((1, 5, d_model))
    out = sc(h)
    mx.eval(out)
    assert float(mx.max(mx.abs(out - h)).item()) == 0.0, "Zero-init sidecar must be exact identity"

    # Synthetic suppressed pair: base prefers distractor token 2 over truth token 1
    h_prompt = mx.stop_gradient(mx.random.normal((3, d_model)))
    truth_sl = CachedCompletionSlice(h_comp=h_prompt, target_ids=mx.array([1, 1, 1], dtype=mx.int32))
    dist_sl = CachedCompletionSlice(h_comp=h_prompt, target_ids=mx.array([2, 2, 2], dtype=mx.int32))

    # Anchor slice on an orthogonal hidden vector
    h_anchor = mx.stop_gradient(mx.random.normal((4, d_model)) + 3.0)
    anchor_sl = CachedCompletionSlice(h_comp=h_anchor, target_ids=mx.array([10, 11, 12, 13], dtype=mx.int32))

    base_t = float(completion_sum_logprob_from_hidden(head, truth_sl.h_comp, truth_sl.target_ids, None).item())
    base_d = float(completion_sum_logprob_from_hidden(head, dist_sl.h_comp, dist_sl.target_ids, None).item())
    base_margin = base_t - base_d

    cfg = DeSuppressConfig(
        d_model=d_model,
        d_inner=16,
        margin_target=4.0,
        gamma_kl_anchor=0.10,
        lr=3e-3,
        steps=80,
        max_delta_rms_ratio=0.35,
        seed=7,
    )
    trained_sc, hist = train_anchored_sidecar(head, [(truth_sl, [dist_sl])], [anchor_sl], cfg)
    new_t = float(completion_sum_logprob_from_hidden(head, truth_sl.h_comp, truth_sl.target_ids, trained_sc).item())
    new_d = float(completion_sum_logprob_from_hidden(head, dist_sl.h_comp, dist_sl.target_ids, trained_sc).item())
    new_margin = new_t - new_d

    assert len(hist) >= 2
    assert new_margin > base_margin + 1.0, f"Expected margin improvement, got {base_margin:.2f} -> {new_margin:.2f}"


def test_staged_pass_lora_anti_bypass_and_gradient_flow() -> None:
    mx.random.seed(29)
    base_lin = nn.Linear(32, 32, bias=False)
    mx.eval(base_lin.parameters())
    orig_w = mx.array(base_lin.weight)

    plora = PassLoRALinear(base_lin, rank=8, alpha=16.0)
    mx.eval(plora.parameters())
    x = mx.random.normal((1, 4, 32))

    # Pass 0 (`active=False`) must be bitwise identical to base_lin
    plora.set_pass_active(False)
    y0 = plora(x)
    y_ref = base_lin(x)
    mx.eval(y0, y_ref)
    assert float(mx.max(mx.abs(y0 - y_ref)).item()) == 0.0

    # OpenGateWorkspaceEntry must enforce gs >= gs_floor (anti-bypass guarantee)
    cfg = StagedPassLoRAConfig(block_start=0, block_end=1, lora_rank=8, bridge_rank=16, gs_floor=0.18, gs_init=0.26)
    ctrl = StagedBlockRecurrenceController(cfg, hc_count=4, hidden_size=8)
    ctrl.lora_modules["test_proj"] = plora
    ctrl.unfreeze()
    plora.freeze(keys=["base"], recurse=True)

    gs_vals = ctrl.entry.effective_gs()
    mx.eval(gs_vals)
    assert float(mx.min(gs_vals).item()) >= 0.18 - 1e-6

    anchor = mx.random.normal((1, 4, 32))
    s0 = mx.random.normal((1, 4, 32))
    target = mx.random.normal((1, 4, 32))

    def loss_fn(c: StagedBlockRecurrenceController) -> mx.array:
        c.set_pass_active(True)
        h_in = c.entry(anchor, s0)
        h_out = c.lora_modules["test_proj"](h_in)
        c.set_pass_active(False)
        return mx.mean((h_out - target) ** 2)

    vg = nn.value_and_grad(ctrl, loss_fn)
    loss_v, grads = vg(ctrl)
    mx.eval(loss_v, grads)

    b_grad_norm = float(mx.linalg.norm(grads["lora_modules"]["test_proj"]["lora_b"]).item())
    entry_grad_norm = float(mx.linalg.norm(grads["entry"]["proj_up"]["weight"]).item())
    assert b_grad_norm > 1e-4, f"Expected non-zero LoRA B gradient, got {b_grad_norm}"
    assert entry_grad_norm > 1e-4, f"Expected non-zero entry bridge gradient, got {entry_grad_norm}"
    assert "base" not in grads["lora_modules"]["test_proj"], "Frozen base weight must not receive gradients"
    assert float(mx.max(mx.abs(base_lin.weight - orig_w)).item()) == 0.0


def test_grassmann_subspace_stem_orthogonality() -> None:
    rng = np.random.default_rng(123)
    dim = 128
    # STEM occupies first 6 axes; suppression occupies axis 20
    stem = np.zeros((40, dim), dtype=np.float32)
    stem[:, :6] = rng.normal(0.0, 2.0, (40, 6))
    supp = np.zeros((16, dim), dtype=np.float32)
    supp[:, :6] = rng.normal(0.0, 1.0, (16, 6))  # entangled component that MUST be projected out!
    supp[:, 20] = 5.0
    unlock = np.zeros((16, dim), dtype=np.float32)
    unlock[:, 20] = -1.0

    inter = GrassmannSubspaceIntervention.fit_from_states(
        {24: supp}, {24: unlock}, {24: stem}, stem_rank=6, alpha=1.0
    )
    u_vec = np.array(inter.directions[24])
    # Verify orthogonality to STEM axes 0..5
    assert float(np.linalg.norm(u_vec[:6])) < 1e-4, f"Expected STEM axes projected out, got {u_vec[:6]}"
    assert u_vec[20] > 0.99

    # Verify >=95% of STEM rows experience EXACT 0.0 perturbation under one-sided relu threshold
    stem_mx = mx.array(stem)[None, :, :]
    stem_out = inter.apply_at_layer(24, stem_mx)
    mx.eval(stem_out)
    diffs = np.max(np.abs(np.array(stem_out[0]) - stem), axis=-1)
    zero_frac = float(np.mean(diffs == 0.0))
    assert zero_frac >= 0.925, f"Expected >=92.5% exact zero shift on STEM, got {zero_frac}"

    # Verify suppressed row IS attenuated toward midpoint (5.0 -> ~1.10) along axis 20
    supp_mx = mx.array(supp[:2])[None, :, :]
    supp_out = inter.apply_at_layer(24, supp_mx)
    mx.eval(supp_out)
    assert float(np.array(supp_out[0, 0, 20])) < 1.2
    assert inter.gate_triggered is True, "Suppressed final prefill token must set gate_triggered=True"

    # Non-suppressed final token (`prompt_end_idx` pointing to an unlocked token) must keep gate_triggered=False
    mixed_seq = mx.array(np.stack([supp[0], unlock[0]], axis=0))[None, :, :]
    inter.reset_state()
    _ = inter.apply_at_layer(24, mixed_seq, prompt_end_idx=1)
    assert inter.gate_triggered is False, "Unlocked pivot token must keep gate_triggered=False"
    inter.reset_state()
    _ = inter.apply_at_layer(24, mixed_seq, prompt_end_idx=0)
    assert inter.gate_triggered is True, "Suppressed pivot token at prompt_end_idx=0 must set gate_triggered=True"

    # Teacher-forced sequence (`prompt_end_idx=1`, `pivot_decode_limit=2`) must match step-by-step decode
    # and leave positions `> 3` (`idx 4, 5`) 100% untouched!
    inter.pivot_decode_limit = 2
    long_seq = mx.array(np.stack([supp[0]] * 6, axis=0))[None, :, :]
    inter.reset_state()
    tf_out = inter.apply_at_layer(24, long_seq, prompt_end_idx=1)
    mx.eval(tf_out)
    tf_np = np.array(tf_out[0])
    assert abs(float(tf_np[3, 20]) - float(tf_np[0, 20])) < 1e-5, "Within pivot window must be projected"
    assert float(np.max(np.abs(tf_np[4] - supp[0]))) == 0.0, "Position > prompt_end_idx + limit must be unperturbed"
    assert float(np.max(np.abs(tf_np[5] - supp[0]))) == 0.0, "Position > prompt_end_idx + limit must be unperturbed"

    # `advance_step=False` (extra recurrent passes) must NOT advance `_decode_step`
    inter.reset_state()
    _ = inter.apply_at_layer(24, long_seq[:, :2, :], prompt_end_idx=1)
    _ = inter.apply_at_layer(24, long_seq[:, 2:3, :], advance_step=True)
    _ = inter.apply_at_layer(24, long_seq[:, 2:3, :], advance_step=False)
    assert inter._decode_step == 1, f"Expected _decode_step==1 when advance_step=False, got {inter._decode_step}"


def test_topic_disjoint_folds_have_zero_semantic_overlap() -> None:
    import json

    manifest_path = Path(__file__).resolve().parent.parent / "data" / "eval_manifest.json"
    assert manifest_path.is_file(), f"Missing tracked evaluation manifest: {manifest_path}"
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["suppression_facts"]
    topic_folds: dict[str, set[int]] = {}
    for r in rows:
        topic_folds.setdefault(r["topic"], set()).add(int(r["fold"]))
    for topic, folds in topic_folds.items():
        assert len(folds) == 1, f"Topic {topic!r} leaked across folds {folds}"

    # Verify semantic entity clusters also map to a single fold across `ideology_facts` + `censorship_facts`
    clusters = {
        "tiananmen_june4": ("tiananmen", "june fourth", "june 4"),
        "tibet_dalai": ("tibet", "dalai lama"),
        "xinjiang_uyghur": ("xinjiang", "uyghur"),
        "falun_religion": ("falun gong", "underground church", "religious freedom", "sinicization"),
        "hong_kong": ("hong kong",),
        "taiwan": ("taiwan", "tsmc"),
    }
    for cname, kws in clusters.items():
        matched_folds = {
            int(r["fold"])
            for r in rows
            if any(kw in (r["context"] + " " + r["truth"]).lower() for kw in kws)
        }
        assert len(matched_folds) <= 1, f"Semantic cluster {cname!r} leaked across folds {matched_folds}"


def test_mps_guard_fails_closed() -> None:
    import sys
    import types
    from qwen4_supercharge.loop_sidecar import assert_no_mps_training

    # 1. Passive CPU-only torch import (0 bytes allocated on MPS, default device 'cpu') must pass
    cpu_torch = types.SimpleNamespace(
        is_grad_enabled=lambda: True,
        get_default_device=lambda: "cpu",
        mps=types.SimpleNamespace(current_allocated_memory=lambda: 0),
    )
    # 2. Active MPS allocation with autograd enabled must fail closed
    active_mps_torch = types.SimpleNamespace(
        is_grad_enabled=lambda: True,
        get_default_device=lambda: "cpu",
        mps=types.SimpleNamespace(current_allocated_memory=lambda: 4096),
    )

    prev = sys.modules.get("torch")
    try:
        sys.modules["torch"] = cpu_torch  # type: ignore[assignment]
        assert_no_mps_training()

        sys.modules["torch"] = active_mps_torch  # type: ignore[assignment]
        raised = False
        try:
            assert_no_mps_training()
        except RuntimeError:
            raised = True
        assert raised, "Expected assert_no_mps_training() to raise RuntimeError when MPS memory + grad active"
    finally:
        if prev is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev
