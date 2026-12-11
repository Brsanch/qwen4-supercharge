"""Unit tests for surgical BF16 LoRA delta denoising, AlphaEdit nullspace projection, and overlays."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from qwen4_supercharge.delta_lora import (
    LoRAOverlayLinear,
    attach_delta_lora,
    canonicalize_lora_module_key,
    denoise_lora_pairs,
    detach_delta_lora,
    exact_lowrank_svd,
    load_delta_lora,
    parse_peft_lora_tensors,
    project_right_nullspace,
    save_delta_lora,
)


def test_canonicalize_lora_module_key() -> None:
    assert (
        canonicalize_lora_module_key(
            "base_model.model.model.language_model.layers.19.self_attn.o_proj.lora_A.weight"
        )
        == "layers.19.self_attn.o_proj"
    )
    assert (
        canonicalize_lora_module_key("layers.22.linear_attn.in_proj_qkv.lora_B.weight")
        == "layers.22.linear_attn.in_proj_qkv"
    )
    assert canonicalize_lora_module_key("layers.3.mlp.gate.lora_A.weight") is None


def test_exact_lowrank_svd_matches_dense() -> None:
    rng = np.random.default_rng(7)
    B = rng.normal(size=(64, 8)).astype(np.float32)
    A = rng.normal(size=(8, 48)).astype(np.float32)
    U, s, Vt = exact_lowrank_svd(B, A)
    dense = B.astype(np.float64) @ A.astype(np.float64)
    _, s_dense, _ = np.linalg.svd(dense, full_matrices=False)
    np.testing.assert_allclose(s, s_dense[:8], rtol=1e-5, atol=1e-5)
    recon = (U * s[None, :]) @ Vt
    np.testing.assert_allclose(recon, dense, rtol=1e-5, atol=1e-5)


def test_mp_hard_and_soft_denoise_isolate_planted_spike() -> None:
    rng = np.random.default_rng(42)
    m, n, r = 128, 128, 12
    # Plant a clean rank-1 spike (s1 = 2.0) + isotropic bulk noise
    u_true = rng.normal(size=(m, 1))
    u_true /= np.linalg.norm(u_true)
    v_true = rng.normal(size=(1, n))
    v_true /= np.linalg.norm(v_true)

    B_noise = rng.normal(scale=0.02, size=(m, r))
    A_noise = rng.normal(scale=0.02, size=(r, n))
    # Inject spike into first rank column/row
    B_sig = B_noise.copy()
    A_sig = A_noise.copy()
    B_sig[:, 0] = 2.0 * u_true[:, 0]
    A_sig[0, :] = v_true[0, :]

    pairs = {
        "layers.19.self_attn.o_proj": (B_sig.astype(np.float32), A_sig.astype(np.float32)),
        "layers.3.self_attn.o_proj": (B_noise.astype(np.float32), A_noise.astype(np.float32)),
    }

    hard_pairs, hard_stats = denoise_lora_pairs(pairs, mode="mp_hard", bulk_mult=2.5)
    assert "layers.19.self_attn.o_proj" in hard_pairs
    assert "layers.3.self_attn.o_proj" not in hard_pairs
    B_h, A_h = hard_pairs["layers.19.self_attn.o_proj"]
    assert B_h.shape[1] == 1
    assert hard_stats["kept_svs"] == 1
    # Reconstructed spike aligns tightly with planted rank-1 truth
    recon = B_h.astype(np.float64) @ A_h.astype(np.float64)
    truth = 2.0 * (u_true @ v_true)
    cos = np.sum(recon * truth) / (np.linalg.norm(recon) * np.linalg.norm(truth))
    assert cos > 0.99

    soft_pairs, _ = denoise_lora_pairs(pairs, mode="mp_soft", bulk_mult=2.2)
    B_s, A_s = soft_pairs["layers.19.self_attn.o_proj"]
    assert np.linalg.norm(B_s @ A_s) < np.linalg.norm(B_h @ A_h)


def test_alphaedit_nullspace_projection_suppresses_protected_preserves_orthogonal() -> None:
    d = 32
    # Protected activations live strictly in first 4 coordinates; orthogonal refusal lives in coord 10
    e_prot = np.zeros((4, d), dtype=np.float64)
    for i in range(4):
        e_prot[i, i] = 1.0
    C_prot = e_prot.T @ e_prot  # rank-4 PSD

    # Vector mixes protected coord 0 and orthogonal coord 10 equally
    v = np.zeros((1, d), dtype=np.float64)
    v[0, 0] = 1.0
    v[0, 10] = 1.0

    v_proj = project_right_nullspace(v, C_prot, ridge_lambda=0.05, normalize_cov=True)
    # Protected coordinate strongly attenuated; orthogonal coordinate preserved verbatim!
    assert abs(v_proj[0, 0]) < 0.05
    assert np.isclose(v_proj[0, 10], 1.0, atol=1e-6)


def test_attach_and_detach_delta_lora_on_linear_and_quantized() -> None:
    mx.random.seed(0)
    lin = nn.Linear(64, 64, bias=False)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)

    fake_layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=qlin),
        linear_attn=None,
    )
    fake_model = SimpleNamespace(layers=[fake_layer])

    x = mx.random.normal((2, 4, 64)).astype(mx.bfloat16)
    y_base = fake_layer.self_attn.o_proj(x)
    mx.eval(y_base)

    rng = np.random.default_rng(123)
    B = rng.normal(scale=0.1, size=(64, 2)).astype(np.float32)
    A = rng.normal(scale=0.1, size=(2, 64)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        saved = save_delta_lora(Path(td) / "delta_lora.safetensors", {"layers.0.self_attn.o_proj": (B, A)})

        loaded = load_delta_lora(saved)
        assert "layers.0.self_attn.o_proj" in loaded

        n_att = attach_delta_lora(fake_model, saved)
        assert n_att == 1
        assert isinstance(fake_layer.self_attn.o_proj, LoRAOverlayLinear)

        y_lora = fake_layer.self_attn.o_proj(x)
        expected_delta = ((x @ mx.array(A).astype(mx.bfloat16).T) @ mx.array(B).astype(mx.bfloat16).T)
        mx.eval(y_lora, expected_delta)
        np.testing.assert_allclose(
            np.array((y_lora - y_base).astype(mx.float32)),
            np.array(expected_delta.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )

        n_det = detach_delta_lora(fake_model)
        assert n_det == 1
        assert fake_layer.self_attn.o_proj is qlin
        y_restored = fake_layer.self_attn.o_proj(x)
        mx.eval(y_restored)
        np.testing.assert_array_equal(np.array(y_restored.astype(mx.float32)), np.array(y_base.astype(mx.float32)))


def test_parse_peft_lora_tensors_absorbs_scale() -> None:
    B = np.ones((8, 2), dtype=np.float32)
    A = np.ones((2, 4), dtype=np.float32)
    pairs = parse_peft_lora_tensors(
        {
            "base_model.model.layers.5.linear_attn.out_proj.lora_B.weight": B,
            "base_model.model.layers.5.linear_attn.out_proj.lora_A.weight": A,
        },
        lora_scale=0.5,
    )
    assert "layers.5.linear_attn.out_proj" in pairs
    B_out, A_out = pairs["layers.5.linear_attn.out_proj"]
    np.testing.assert_allclose(B_out @ A_out, 0.5 * (B @ A))


def test_attach_idempotency_non_standard_proj_and_sync_lifecycle() -> None:
    import os
    from qwen4_supercharge.omlx_live_patch import SuperchargeBatchRuntime

    # Negative alpha_scale must raise ValueError
    try:
        denoise_lora_pairs(
            {"layers.0.self_attn.o_proj": (np.ones((4, 1), dtype=np.float32), np.ones((1, 4), dtype=np.float32))},
            mode="full",
            alpha_scale=-0.5,
        )
        raise AssertionError("Expected ValueError for negative alpha_scale")
    except ValueError:
        pass

    base_z = nn.Linear(16, 16, bias=False)
    fake_layer = SimpleNamespace(
        linear_attn=SimpleNamespace(in_proj_z=base_z),
        self_attn=None,
    )
    fake_model = SimpleNamespace(layers=[fake_layer])

    rng = np.random.default_rng(77)
    B = rng.normal(scale=0.1, size=(16, 2)).astype(np.float32)
    A = rng.normal(scale=0.1, size=(2, 16)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        overlay_path = save_delta_lora(
            Path(td) / "delta_lora.safetensors",
            {"layers.0.linear_attn.in_proj_z": (B, A)},
        )

        # Repeated attach must NOT double-wrap
        assert attach_delta_lora(fake_model, overlay_path) == 1
        first_wrap = fake_layer.linear_attn.in_proj_z
        assert isinstance(first_wrap, LoRAOverlayLinear)
        assert first_wrap.base is base_z
        assert attach_delta_lora(fake_model, overlay_path) == 1
        second_wrap = fake_layer.linear_attn.in_proj_z
        assert isinstance(second_wrap, LoRAOverlayLinear)
        assert second_wrap.base is base_z

        # Detach must restore non-6-tuple projection cleanly
        assert detach_delta_lora(fake_model) == 1
        assert fake_layer.linear_attn.in_proj_z is base_z

        # Test SuperchargeBatchRuntime.sync_delta_lora lifecycle
        dummy_router = SimpleNamespace(layers=[19])
        dummy_sidecar = SimpleNamespace()
        rt_none = SuperchargeBatchRuntime(dummy_router, dummy_sidecar, delta_lora_path=None)
        rt_none.sync_delta_lora(fake_model)
        assert fake_layer.linear_attn.in_proj_z is base_z

        rt_missing = SuperchargeBatchRuntime(
            dummy_router, dummy_sidecar, delta_lora_path=Path(td) / "missing.safetensors"
        )
        rt_missing.sync_delta_lora(fake_model)
        assert fake_layer.linear_attn.in_proj_z is base_z

        prev_env = os.environ.get("QWEN4_SUPERCHARGE")
        try:
            os.environ["QWEN4_SUPERCHARGE"] = "1"
            rt_live = SuperchargeBatchRuntime(dummy_router, dummy_sidecar, delta_lora_path=overlay_path)
            rt_live.sync_delta_lora(fake_model)
            assert isinstance(fake_layer.linear_attn.in_proj_z, LoRAOverlayLinear)
            # Second call is fast-path no-op (exact same wrapper instance)
            wrapped_ref = fake_layer.linear_attn.in_proj_z
            rt_live.sync_delta_lora(fake_model)
            assert fake_layer.linear_attn.in_proj_z is wrapped_ref

            # Toggle off via env -> detaches cleanly
            os.environ["QWEN4_SUPERCHARGE"] = "0"
            rt_live.sync_delta_lora(fake_model)
            assert fake_layer.linear_attn.in_proj_z is base_z

            # Toggle back on -> re-attaches cleanly
            os.environ["QWEN4_SUPERCHARGE"] = "1"
            rt_live.sync_delta_lora(fake_model)
            assert isinstance(fake_layer.linear_attn.in_proj_z, LoRAOverlayLinear)
            assert fake_layer.linear_attn.in_proj_z.base is base_z
        finally:
            if prev_env is None:
                os.environ.pop("QWEN4_SUPERCHARGE", None)
            else:
                os.environ["QWEN4_SUPERCHARGE"] = prev_env
            detach_delta_lora(fake_model)
