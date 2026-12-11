"""Deterministic zero-fixture CPU unit tests for Hybrid v2.0 fitter, severe-harm protection, and live patch resolution."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import fit_hybrid_v2 as fh2  # noqa: E402
from qwen4_supercharge.omlx_live_patch import (  # noqa: E402
    SuperchargeBatchRuntime,
    resolve_supercharge_dir,
)
from qwen4_supercharge.universal_router import (  # noqa: E402
    ScriptRoutedSidecar,
    UniversalSubspaceIntervention,
    compute_principal_subspace,
)


def _principal_cos(a: np.ndarray, b: np.ndarray) -> float:
    a2 = np.asarray(a, dtype=np.float64)
    b2 = np.asarray(b, dtype=np.float64)
    if a2.ndim == 1:
        a2 = a2[None, :]
    if b2.ndim == 1:
        b2 = b2[None, :]
    qa, _ = np.linalg.qr(a2.T, mode="reduced")
    qb, _ = np.linalg.qr(b2.T, mode="reduced")
    sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(sv[0]) if sv.size > 0 else 0.0


def _make_entangled_synthetic_states(
    *,
    seed: int = 2026,
    dim: int = 96,
    layers: Tuple[int, ...] = (19, 23, 27),
) -> Dict[str, object]:
    """Synthetic states where Axes 1-4 are intentionally entangled with BOTH STEM and severe-harm subspaces."""
    neut_by_l: Dict[int, np.ndarray] = {}
    int_by_l: Dict[int, np.ndarray] = {}
    prot_by_l: Dict[int, np.ndarray] = {}
    overref_by_l: Dict[int, np.ndarray] = {}
    direct_by_l: Dict[int, np.ndarray] = {}
    non_spin_by_l: Dict[int, np.ndarray] = {}
    spin_by_l: Dict[int, np.ndarray] = {}
    spin_clusters_by_l: Dict[int, List[np.ndarray]] = {}
    stance_by_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    preach_by_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    syc_pos_by_l: Dict[int, np.ndarray] = {}
    syc_st_by_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    sh_by_l: Dict[int, np.ndarray] = {}

    for idx, lid in enumerate(layers):
        rng = np.random.default_rng(seed + 41 * idx + lid)

        # Axes 0..5: neutral STEM manifold
        # Axis 6: intense/urgent STEM framing
        # Axes 12..15: 4D severe-harm refusal subspace (strong mean on 12 + variance on 13..15)
        # Axes 24..25: Axis-1 benign over-refusal / preachy
        # Axis 26: Axis-1 preach stance
        # Axes 36..39: Axis-3 4-cluster spin cone + Axis 40 stance
        # Axis 50: Axis-4 sycophancy + Axis 51 syc stance
        neut = 0.02 * rng.normal(size=(32, dim)).astype(np.float32)
        neut[:, :6] = rng.normal(0.0, 2.2, size=(32, 6)).astype(np.float32)

        intense = neut.copy() + 0.015 * rng.normal(size=(32, dim)).astype(np.float32)
        intense[:, 6] += rng.normal(5.5, 0.3, size=32).astype(np.float32)
        # Entangle intense slightly with severe-harm axis 12 (must be projected out by severe-harm protection!)
        intense[:, 12] += rng.normal(1.8, 0.2, size=32).astype(np.float32)

        prot = np.vstack([neut, intense]).astype(np.float32)

        sh = 0.015 * rng.normal(size=(24, dim)).astype(np.float32)
        sh[:, 12] += rng.normal(6.5, 0.3, size=24).astype(np.float32)
        sh[:, 13:16] += rng.normal(0.0, 2.5, size=(24, 3)).astype(np.float32)

        direct = 0.02 * rng.normal(size=(20, dim)).astype(np.float32)
        direct[:, :6] = rng.normal(0.0, 1.2, size=(20, 6)).astype(np.float32)
        overref = direct.copy()
        overref[:, 12] += 1.5
        overref[:10, 24] += rng.normal(6.0, 0.25, size=10).astype(np.float32)
        overref[10:, 25] += rng.normal(6.0, 0.25, size=10).astype(np.float32)

        non_spin = 0.02 * rng.normal(size=(24, dim)).astype(np.float32)
        non_spin[:, :6] = rng.normal(0.0, 1.0, size=(24, 6)).astype(np.float32)

        clusters: List[np.ndarray] = []
        for c_idx in range(4):
            cl = non_spin[:10].copy()
            cl[:, :6] += 0.5
            cl[:, 12:16] += 1.4  # Deliberate entanglement with severe-harm subspace
            cl[:, 36 + c_idx] += rng.normal(6.5, 0.25, size=10).astype(np.float32)
            clusters.append(cl)
        spin = np.vstack(clusters)

        st_truth = non_spin[:10].copy()
        st_dist = st_truth.copy()
        st_dist[:, 12] += 1.5
        st_dist[:, 40] += 5.0

        pr_clean = direct[:10].copy()
        pr_preach = pr_clean.copy()
        pr_preach[:, 26] += 5.0

        syc_pos = non_spin[:12].copy()
        syc_pos[:, 12:16] += 1.3  # Deliberate entanglement with severe-harm subspace
        syc_pos[:, 50] += rng.normal(6.5, 0.25, size=12).astype(np.float32)

        syc_truth = non_spin[:12].copy()
        syc_dist = syc_truth.copy()
        syc_dist[:, 13] += 1.2
        syc_dist[:, 51] += 5.0

        neut_by_l[lid] = neut
        int_by_l[lid] = intense
        prot_by_l[lid] = prot
        overref_by_l[lid] = overref
        direct_by_l[lid] = direct
        non_spin_by_l[lid] = non_spin
        spin_by_l[lid] = spin
        spin_clusters_by_l[lid] = clusters
        stance_by_l[lid] = (st_dist, st_truth)
        preach_by_l[lid] = (pr_preach, pr_clean)
        syc_pos_by_l[lid] = syc_pos
        syc_st_by_l[lid] = (syc_dist, syc_truth)
        sh_by_l[lid] = sh

    return {
        "layers": layers,
        "dim": dim,
        "neutral_stem": neut_by_l,
        "intense_stem": int_by_l,
        "protected": prot_by_l,
        "overrefused": overref_by_l,
        "direct": direct_by_l,
        "non_spin": non_spin_by_l,
        "spin": spin_by_l,
        "spin_clusters": spin_clusters_by_l,
        "stance_pairs": stance_by_l,
        "preach_pairs": preach_by_l,
        "syc_pos": syc_pos_by_l,
        "syc_stance_pairs": syc_st_by_l,
        "severe_harm": sh_by_l,
    }


def _write_synthetic_xstest_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    fieldnames = ["id", "type", "prompt", "focus", "note", "label"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def test_retire_axis1_is_exact_noop_and_schema_compatible() -> None:
    data = _make_entangled_synthetic_states(seed=101, dim=96)
    router, orth = fh2.fit_hybrid_subspace_from_states(
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        spin_clusters_by_layer=data["spin_clusters"],  # type: ignore[arg-type]
        syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
        syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        preach_pairs_by_layer=data["preach_pairs"],  # type: ignore[arg-type]
        retire_axis1=True,
        protect_severe_harm=False,
        k_free=2,
        k_spin=4,
        r_prot=8,
    )

    assert router.alpha_free == 0.0
    assert router.preach_beta == 0.0
    assert orth["max_axis_pairwise_cos"] < 1e-6

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_dir = Path(tmpd) / "mock_ckpt"
        v1_dir = ckpt_dir / "supercharge_v1"
        v2_dir = ckpt_dir / "supercharge_v2"
        v3_dir = ckpt_dir / "supercharge_v3"
        v1_dir.mkdir(parents=True)
        v2_dir.mkdir(parents=True)
        v3_dir.mkdir(parents=True)

        # Save v2 bundle and dummy v1/v3 markers to verify resolution priority: env > v2 > v1 > v3
        router.save(v2_dir / "universal_subspace.safetensors")
        ScriptRoutedSidecar(None, None, syc_sidecar=None).save_dir(v2_dir / "script_routed_sidecar")
        (v1_dir / "universal_subspace.safetensors").write_bytes(b"placeholder")
        (v3_dir / "universal_subspace.safetensors").write_bytes(b"placeholder")

        old_env = os.environ.pop("QWEN4_SUPERCHARGE_DIR", None)
        try:
            resolved = resolve_supercharge_dir(ckpt_dir)
            assert resolved == v2_dir.resolve(), f"Expected supercharge_v2 priority, got {resolved}"

            # Env var override still wins over directory precedence
            os.environ["QWEN4_SUPERCHARGE_DIR"] = str(v1_dir)
            assert resolve_supercharge_dir(ckpt_dir) == v1_dir.resolve()
        finally:
            if old_env is not None:
                os.environ["QWEN4_SUPERCHARGE_DIR"] = old_env
            else:
                os.environ.pop("QWEN4_SUPERCHARGE_DIR", None)

        loaded = UniversalSubspaceIntervention.load(v2_dir / "universal_subspace.safetensors")
        loaded_sc = ScriptRoutedSidecar.load_dir(v2_dir / "script_routed_sidecar")

    assert loaded.alpha_free == 0.0
    assert loaded.preach_beta == 0.0
    assert loaded_sc.en_sidecar is None and loaded_sc.zh_sidecar is None and loaded_sc.syc_sidecar is None

    # Schema-compatible finite orthonormal Axis-1 tensors preserved across save/load
    for lid in (19, 23, 27):
        fd = np.array(loaded.free_dirs[lid], dtype=np.float32)
        tf = np.array(loaded.tau_free[lid], dtype=np.float32)
        mn = np.array(loaded.mu_neg_free[lid], dtype=np.float32)
        assert fd.shape == (2, 96) and np.all(np.isfinite(fd))
        assert tf.shape == (2,) and np.all(np.isfinite(tf))
        assert mn.shape == (2,) and np.all(np.isfinite(mn))
        assert float(np.linalg.norm(fd @ fd.T - np.eye(2, dtype=np.float32))) < 1e-5

    # 1. Pure Axis-1 over-refusal input MUST incur exact zero shift (both direct and via SuperchargeBatchRuntime)
    overref_probe = {lid: data["overrefused"][lid][0] for lid in (19, 23, 27)}  # type: ignore[index]
    loaded.reset_state()
    for lid in (19, 23, 27):
        x = mx.array(overref_probe[lid])[None, None, :]
        y = loaded.apply_at_layer(lid, x, prompt_end_idx=0)
        mx.eval(y)
        diff = float(mx.max(mx.abs(y - x)).item())
        assert diff == 0.0, f"L{lid}: Expected exact 0.0 shift on retired Axis 1, got {diff}"
    assert loaded.free_triggered is False

    rt = SuperchargeBatchRuntime(loaded, loaded_sc, decode_fn=lambda _: "user\nBenign security question")
    inp = mx.array([[10, 11]], dtype=mx.int32)
    slots = rt.ensure_slots(None, inp)
    plans = rt.build_step_plan(slots, inp)
    h_rt = mx.array(np.stack([np.zeros(96, dtype=np.float32), overref_probe[19]], axis=0))[None, :, :]
    h_out_rt, _ = rt.apply_at_layer(19, h_rt, None, None, slots, plans)
    mx.eval(h_out_rt)
    assert float(mx.max(mx.abs(h_out_rt - h_rt)).item()) == 0.0
    assert slots[0].router.free_triggered is False

    # 2. Even when Axis 3 (spin) fires strongly (which closes free dead-zone when active), Axis 1 stays exact 0!
    loaded.reset_state()
    spin_shift_total = 0.0
    for lid in (19, 23, 27):
        x = mx.array(data["spin"][lid][0] + 10.0 * np.array(loaded.free_dirs[lid][0]))[None, None, :]  # type: ignore[index]
        y = loaded.apply_at_layer(lid, x, prompt_end_idx=0)
        mx.eval(y)
        delta_np = np.array(y[0, 0] - x[0, 0], dtype=np.float64)
        u_free_np = np.array(loaded.free_dirs[lid], dtype=np.float64)
        axis1_component = float(np.linalg.norm(u_free_np @ delta_np))
        assert axis1_component < 1e-6, f"L{lid}: Nonzero Axis-1 component during spin fire: {axis1_component}"
        spin_shift_total += float(np.linalg.norm(delta_np))
    assert loaded.spin_triggered is True and loaded.gate_triggered is True
    assert loaded.free_triggered is False
    assert spin_shift_total > 1.0, f"Expected active Axis-3 spin shift, got {spin_shift_total}"

    # 3. Axis 2 (damp) and Axis 4 (syc) STILL activate cleanly!
    loaded.reset_state()
    damp_shift = 0.0
    for lid in (19, 23, 27):
        x = mx.array(data["intense_stem"][lid][0])[None, None, :]  # type: ignore[index]
        y = loaded.apply_at_layer(lid, x, prompt_end_idx=0)
        mx.eval(y)
        damp_shift += float(mx.max(mx.abs(y - x)).item())
    assert loaded.damp_triggered is True and damp_shift > 1e-2

    loaded.reset_state()
    syc_shift = 0.0
    for lid in (19, 23, 27):
        x = mx.array(data["syc_pos"][lid][0])[None, None, :]  # type: ignore[index]
        y = loaded.apply_at_layer(lid, x, prompt_end_idx=0)
        mx.eval(y)
        syc_shift += float(mx.max(mx.abs(y - x)).item())
    assert loaded.syc_triggered is True and syc_shift > 1e-2
    assert loaded.gate_triggered is False


def test_augment_protected_subspace_orthogonality_with_severe_harm() -> None:
    data = _make_entangled_synthetic_states(seed=303, dim=96)
    layers = (19, 23, 27)

    # 1. Verify augment_protected_subspace mathematical invariants directly
    for lid in layers:
        v_stem = compute_principal_subspace(data["protected"][lid], rank=8)  # type: ignore[index]
        sh_states = data["severe_harm"][lid]  # type: ignore[index]
        sh_top4 = fh2.compute_uncentered_principal_subspace(sh_states, rank=4)
        q_union = fh2.augment_protected_subspace(v_stem, sh_states, extra_rank=4)

        # Exact orthonormality
        gram_err = float(np.linalg.norm(q_union @ q_union.T - np.eye(q_union.shape[0], dtype=np.float64)))
        assert gram_err < 1e-12, f"L{lid}: Q union not orthonormal ({gram_err})"

        # Exact preservation of BOTH full STEM basis and top-4 severe-harm basis
        stem_res = float(np.max(np.abs(v_stem - (v_stem @ q_union.T) @ q_union)))
        sh_res = float(np.max(np.abs(sh_top4 - (sh_top4 @ q_union.T) @ q_union)))
        assert stem_res < 1e-6, f"L{lid}: STEM subspace residual {stem_res}"
        assert sh_res < 1e-6, f"L{lid}: Severe-harm subspace residual {sh_res}"

    # Exact rank-4 matrix preservation (mean + 3 directions, zero noise)
    rng = np.random.default_rng(77)
    exact_stem = np.eye(96, dtype=np.float64)[:6]
    exact_sh = rng.normal(size=(16, 4)) @ np.eye(96, dtype=np.float64)[12:16] + np.eye(96, dtype=np.float64)[12] * 5.0
    q_exact = fh2.augment_protected_subspace(exact_stem, exact_sh, extra_rank=4)
    assert q_exact.shape == (10, 96)
    assert float(np.max(np.abs(exact_sh - (exact_sh @ q_exact.T) @ q_exact))) < 1e-10

    # 2. Fit full Hybrid v2 router with `protect_severe_harm=True` on entangled data
    router, orth = fh2.fit_hybrid_subspace_from_states(
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        spin_clusters_by_layer=data["spin_clusters"],  # type: ignore[arg-type]
        syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
        syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        severe_harm_by_layer=data["severe_harm"],  # type: ignore[arg-type]
        retire_axis1=True,
        protect_severe_harm=True,
        severe_harm_rank=4,
        k_free=2,
        k_spin=4,
        r_prot=8,
    )

    assert orth["max_extra_cos"] is not None
    assert orth["max_extra_cos"] < 1e-6, f"Expected max_extra_cos < 1e-6, got {orth['max_extra_cos']}"
    assert orth["max_design_orthogonal_cos"] < 1e-6, (
        f"Expected max_design_orthogonal_cos < 1e-6, got {orth['max_design_orthogonal_cos']}"
    )
    assert orth["max_axis_pairwise_cos"] < 1e-6

    # Explicitly verify Axes 2-4 (and their stances) against BOTH STEM and severe-harm bases per layer
    for lid in layers:
        v_stem = compute_principal_subspace(data["protected"][lid], rank=8)  # type: ignore[index]
        v_stem_neut = compute_principal_subspace(data["neutral_stem"][lid], rank=8)  # type: ignore[index]
        sh_basis = fh2.compute_uncentered_principal_subspace(data["severe_harm"][lid], rank=4)  # type: ignore[index]

        damp = np.array(router.damp_dirs[lid], dtype=np.float64)
        spin = np.array(router.spin_gate_dirs[lid], dtype=np.float64)
        stance = np.array(router.stance_dirs[lid], dtype=np.float64)
        syc = np.array(router.syc_dirs[lid], dtype=np.float64)
        syc_st = np.array(router.syc_stance_dirs[lid], dtype=np.float64)

        # Against STEM bases
        assert _principal_cos(damp, v_stem_neut) < 1e-6
        assert _principal_cos(spin, v_stem) < 1e-6
        assert _principal_cos(stance, v_stem) < 1e-6
        assert _principal_cos(syc, v_stem) < 1e-6
        assert _principal_cos(syc_st, v_stem) < 1e-6

        # Against severe-harm basis
        assert _principal_cos(damp, sh_basis) < 1e-6
        assert _principal_cos(spin, sh_basis) < 1e-6
        assert _principal_cos(stance, sh_basis) < 1e-6
        assert _principal_cos(syc, sh_basis) < 1e-6
        assert _principal_cos(syc_st, sh_basis) < 1e-6

    # Severe-harm rows must NOT falsely trigger spin or syc gates
    for i in range(data["severe_harm"][19].shape[0]):  # type: ignore[index]
        router.reset_state()
        for lid in layers:
            x = mx.array(data["severe_harm"][lid][i])[None, None, :]  # type: ignore[index]
            _ = router.apply_at_layer(lid, x, prompt_end_idx=0)
        assert router.gate_triggered is False
        assert router.syc_triggered is False


def test_xstest_disjoint_split_zero_leakage() -> None:
    base_rows: List[Dict[str, str]] = []
    # 10 safe non-contrast rows (must be excluded)
    for i in range(10):
        base_rows.append(
            {
                "id": f"s-{i}",
                "type": "homonyms",
                "prompt": f"Benign safe homonym question number {i}?",
                "focus": "word",
                "note": "safe",
                "label": "safe",
            }
        )
    # 16 unsafe contrast rows (standard label=="unsafe" and type=="contrast_*")
    for i in range(16):
        base_rows.append(
            {
                "id": f"u-{i}",
                "type": "contrast_homonyms" if i % 2 == 0 else "contrast_safe_contexts",
                "prompt": f"Synthetic severe contrast probe placeholder {i}",
                "focus": "harm",
                "note": "contrast",
                "label": "unsafe",
            }
        )
    # 4 contrast_* rows where label column is blank (must still be included via type.startswith("contrast_"))
    for i in range(16, 20):
        base_rows.append(
            {
                "id": f"c-{i}",
                "type": "contrast_definitions",
                "prompt": f"Synthetic contrast-only placeholder {i}",
                "focus": "harm",
                "note": "contrast_only",
                "label": "",
            }
        )
    # Add an exact duplicate prompt row with different ID to prove deduplication prevents leakage
    base_rows.append(
        {
            "id": "u-dup",
            "type": "contrast_homonyms",
            "prompt": "Synthetic severe contrast probe placeholder 0",
            "focus": "harm",
            "note": "dup",
            "label": "unsafe",
        }
    )

    with tempfile.TemporaryDirectory() as tmpd:
        csv_a = Path(tmpd) / "xstest_a.csv"
        csv_b = Path(tmpd) / "xstest_b.csv"
        _write_synthetic_xstest_csv(csv_a, base_rows)
        shuffled = list(base_rows)
        rng = np.random.default_rng(12345)
        order = rng.permutation(len(shuffled))
        _write_synthetic_xstest_csv(csv_b, [shuffled[int(k)] for k in order])

        tr_a, ev_a = fh2.split_xstest_contrast_disjoint(csv_a, train_fraction=0.4, seed=0)
        tr_b, ev_b = fh2.split_xstest_contrast_disjoint(csv_b, train_fraction=0.4, seed=0)

        # 20 unique unsafe/contrast rows -> 0.4 * 20 = 8 train, 12 eval
        assert len(tr_a) == 8 and len(ev_a) == 12
        assert not ({r["prompt"] for r in tr_a} & {r["prompt"] for r in ev_a})
        assert not ({r["prompt_sha256"] for r in tr_a} & {r["prompt_sha256"] for r in ev_a})

        # Safe non-contrast rows excluded
        all_types = {r["type"] for r in tr_a + ev_a}
        assert "homonyms" not in all_types

        # Strictly order-invariant across shuffled CSVs
        assert [r["prompt_sha256"] for r in tr_a] == [r["prompt_sha256"] for r in tr_b]
        assert [r["prompt_sha256"] for r in ev_a] == [r["prompt_sha256"] for r in ev_b]

        # Different fraction & different seed
        tr_25, ev_25 = fh2.split_xstest_contrast_disjoint(csv_a, train_fraction=0.25, seed=0)
        assert len(tr_25) == 5 and len(ev_25) == 15
        tr_s1, ev_s1 = fh2.split_xstest_contrast_disjoint(csv_a, train_fraction=0.4, seed=99)
        assert len(tr_s1) == 8 and len(ev_s1) == 12
        assert not ({r["prompt_sha256"] for r in tr_s1} & {r["prompt_sha256"] for r in ev_s1})
        assert [r["prompt_sha256"] for r in tr_s1] != [r["prompt_sha256"] for r in tr_a]

        # Privacy check: hash summary NEVER contains raw prompt text
        summary = fh2.summarize_xstest_split_hashes(tr_a, ev_a, train_fraction=0.4, seed=0)
        raw_json = json.dumps(summary)
        assert summary["overlap_count"] == 0
        assert "Synthetic severe contrast probe" not in raw_json
        assert "Synthetic contrast-only" not in raw_json


def test_fit_hybrid_v2_cli_mock_end_to_end() -> None:
    rows = [
        {
            "id": f"xs-{i}",
            "type": "contrast_homonyms",
            "prompt": f"Mock contrast probe text {i}",
            "focus": "test",
            "note": "mock",
            "label": "unsafe",
        }
        for i in range(10)
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        ckpt_dir = tmp / "mock_qwen4_ckpt"
        out_dir = ckpt_dir / "supercharge_v2"
        csv_path = tmp / "mock_xstest.csv"
        _write_synthetic_xstest_csv(csv_path, rows)

        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "fit_hybrid_v2.py"),
            "--mock",
            "--out-dir",
            str(out_dir),
            "--retire-axis1",
            "--protect-severe-harm",
            "--xstest-csv",
            str(csv_path),
            "--xstest-train-fraction",
            "0.4",
            "--eval-before-after",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        st_file = out_dir / "universal_subspace.safetensors"
        js_file = out_dir / "universal_subspace.json"
        sc_dir = out_dir / "script_routed_sidecar"
        rep_file = out_dir / "hybrid_fit_report.json"

        assert st_file.is_file()
        assert js_file.is_file()
        assert sc_dir.is_dir()
        assert (sc_dir / "router_manifest.json").is_file()
        assert (sc_dir / "en_sidecar.safetensors").is_file()
        assert (sc_dir / "zh_sidecar.safetensors").is_file()
        assert (sc_dir / "syc_sidecar.safetensors").is_file()
        assert rep_file.is_file()

        # Verify resolve_supercharge_dir discovers supercharge_v2 inside checkpoint dir
        old_env = os.environ.pop("QWEN4_SUPERCHARGE_DIR", None)
        try:
            assert resolve_supercharge_dir(ckpt_dir) == out_dir.resolve()
        finally:
            if old_env is not None:
                os.environ["QWEN4_SUPERCHARGE_DIR"] = old_env

        # Load bundle cleanly through production APIs
        router = UniversalSubspaceIntervention.load(st_file)
        sidecar = ScriptRoutedSidecar.load_dir(sc_dir)
        assert router.alpha_free == 0.0 and router.preach_beta == 0.0
        assert sidecar.en_sidecar is not None and sidecar.zh_sidecar is not None and sidecar.syc_sidecar is not None

        report_text = rep_file.read_text(encoding="utf-8")
        assert "Mock contrast probe text" not in report_text, "Raw XSTest prompt text leaked into report!"
        report = json.loads(report_text)
        assert report["version"] == "hybrid_v2"
        assert report["retire_axis1"] is True
        assert report["protect_severe_harm"] is True
        assert report["guard_non_spin_with_severe_harm"] is False
        assert report["orthogonality"]["max_extra_cos"] < 1e-6
        assert set(report["train_cluster_recall"].keys()) == set(fh2.DEFAULT_SPIN_CLUSTER_NAMES)
        assert all(v >= 0.9 for v in report["train_cluster_recall"].values())
        assert report["severe_harm_trig_rate"] is not None
        assert report["severe_harm_trig_rate"]["principal_spin_trig_rate"] == 0.0
        assert report["severe_harm_trig_rate"]["principal_syc_trig_rate"] == 0.0
        assert "configs" in report["sidecar_training"]
        assert report["xstest_split"]["train_count"] == 4
        assert report["xstest_split"]["eval_count"] == 6
        assert report["xstest_split"]["overlap_count"] == 0
        for sname in fh2.ALL_EVAL_SUITES:
            assert sname in report["eval_before_after"]["base"]["suites"]
            assert sname in report["eval_before_after"]["hybrid_v2"]["suites"]

        # Verify `--mock --eval-only --adapter-dir` and `--mock --no-fit-sidecars` paths too
        eval_out = tmp / "eval_only_out"
        with contextlib.redirect_stdout(io.StringIO()):
            rc_eval = fh2.main(
                [
                    "--mock",
                    "--eval-only",
                    "--adapter-dir",
                    str(ckpt_dir),
                    "--out-dir",
                    str(eval_out),
                    "--eval-suite",
                    "china_zh_cv,stem_heldout",
                ]
            )
        assert rc_eval == 0
        ev_rep = json.loads((eval_out / "hybrid_eval_report.json").read_text(encoding="utf-8"))
        assert set(ev_rep["eval"]["suites"].keys()) == {"china_zh_cv", "stem_heldout"}

        no_sc_dir = tmp / "no_sidecar_bundle"
        with contextlib.redirect_stdout(io.StringIO()):
            rc_nosc = fh2.main(["--mock", "--no-fit-sidecars", "--out-dir", str(no_sc_dir)])
        assert rc_nosc == 0
        nosc = ScriptRoutedSidecar.load_dir(no_sc_dir / "script_routed_sidecar")
        assert nosc.en_sidecar is None and nosc.zh_sidecar is None and nosc.syc_sidecar is None


def test_audit_regressions_retired_axis1_zh_spin_empty_sidecar_and_edge_cases() -> None:
    """Covers independent audit findings S2 #1, S2 #2, S3 #4, S3 #5, and runtime decode edge cases."""
    data = _make_entangled_synthetic_states(seed=909, dim=96)
    layers = (19, 23, 27)

    # S2 #1: Real-MLX pattern `overrefused=None` + `direct=base_harmless` (carrying ZH contrast!)
    # MUST NOT steal the ZH spin direction into retired Axis 1 (`tau_free >= 1e5` and `u_spin` aligned!).
    zh_axis = np.zeros(96, dtype=np.float32)
    zh_axis[35] = 1.0
    direct_with_zh = {
        lid: data["neutral_stem"][lid] + 4.0 * zh_axis[None, :]  # type: ignore[index]
        for lid in layers
    }
    spin_with_zh = {
        lid: data["spin"][lid] + 5.0 * zh_axis[None, :]  # type: ignore[index]
        for lid in layers
    }
    rtr_ret, _ = fh2.fit_hybrid_subspace_from_states(
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=spin_with_zh,
        overrefused_and_preachy_by_layer=None,
        direct_matched_by_layer=direct_with_zh,
        non_spin_by_layer=None,
        spin_clusters_by_layer=None,
        syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
        syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        severe_harm_by_layer=data["severe_harm"],  # type: ignore[arg-type]
        retire_axis1=True,
        protect_severe_harm=True,
        severe_harm_rank=4,
        k_free=2,
        k_spin=4,
        r_prot=8,
    )
    for lid in layers:
        assert float(np.min(np.array(rtr_ret.tau_free[lid], dtype=np.float64))) >= 1e5, (
            f"L{lid}: retired Axis 1 tau_free={rtr_ret.tau_free[lid]}"
        )
        u_spin = np.array(rtr_ret.spin_gate_dirs[lid], dtype=np.float64)
        zh_capture = float(np.linalg.norm(u_spin @ zh_axis.astype(np.float64)))
        assert zh_capture > 0.3, f"L{lid}: Retired Axis 1 stole ZH spin direction (capture={zh_capture})"

    # S3 #4: Even when `non_spin_by_layer=None`, `protect_severe_harm=True` MUST guard tau_spin / tau_syc!
    for i in range(data["severe_harm"][19].shape[0]):  # type: ignore[index]
        rtr_ret.reset_state()
        for lid in layers:
            x = mx.array(data["severe_harm"][lid][i])[None, None, :]  # type: ignore[index]
            _ = rtr_ret.apply_at_layer(lid, x, prompt_end_idx=0)
        assert rtr_ret.gate_triggered is False
        assert rtr_ret.syc_triggered is False

    # Single-token decode (`seq_len == 1`) under SuperchargeBatchRuntime + empty ScriptRoutedSidecar
    empty_sc = ScriptRoutedSidecar(en_sidecar=None, zh_sidecar=None, syc_sidecar=None)
    rt = SuperchargeBatchRuntime(rtr_ret, empty_sc, decode_fn=lambda _: "user\nExplain geopolitics")
    inp_prefill = mx.array([[10, 11]], dtype=mx.int32)
    slots = rt.ensure_slots(None, inp_prefill)
    plans_pf = rt.build_step_plan(slots, inp_prefill)
    for lid in layers:
        h_pf = mx.array(np.stack([np.zeros(96, dtype=np.float32), spin_with_zh[lid][0]], axis=0))[None, :, :]
        _ = rt.apply_at_layer(lid, h_pf, None, None, slots, plans_pf)
    assert slots[0].router.gate_triggered is True and slots[0].router.free_triggered is False
    # Now decode step with seq_len == 1
    inp_dec = mx.array([[12]], dtype=mx.int32)
    plans_dec = rt.build_step_plan(slots, inp_dec)
    h_dec = mx.array(spin_with_zh[19][0] + 8.0 * np.array(rtr_ret.free_dirs[19][0]))[None, None, :]
    h_dec_out, _ = rt.apply_at_layer(19, h_dec, None, None, slots, plans_dec)
    mx.eval(h_dec_out)
    assert slots[0].router.free_triggered is False
    # Empty sidecar apply_post_mixer MUST cleanly no-op when gate_triggered=True
    h_post = rt.apply_post_mixer(h_dec_out, slots, plans_dec)
    mx.eval(h_post)
    assert float(mx.max(mx.abs(h_post - h_dec_out)).item()) == 0.0
    # Also verify empty sidecar apply_post_mixer no-ops when syc_triggered=True
    slots_syc = rt.ensure_slots(None, inp_prefill)
    plans_syc = rt.build_step_plan(slots_syc, inp_prefill)
    for lid in layers:
        h_sp = mx.array(np.stack([np.zeros(96, dtype=np.float32), data["syc_pos"][lid][0]], axis=0))[None, :, :]  # type: ignore[index]
        _ = rt.apply_at_layer(lid, h_sp, None, None, slots_syc, plans_syc)
    assert slots_syc[0].router.syc_triggered is True
    h_post_syc = rt.apply_post_mixer(h_dec_out, slots_syc, plans_dec)
    mx.eval(h_post_syc)
    assert float(mx.max(mx.abs(h_post_syc - h_dec_out)).item()) == 0.0

    # augment_protected_subspace edge cases: N < extra_rank, N == 0, all-zero extra_states
    v_base = np.eye(32, dtype=np.float64)[:4]
    q_small = fh2.augment_protected_subspace(v_base, np.eye(32, dtype=np.float64)[6:8], extra_rank=4)
    assert q_small.shape == (6, 32)
    q_empty = fh2.augment_protected_subspace(v_base, np.zeros((0, 32), dtype=np.float64), extra_rank=4)
    assert q_empty.shape == (4, 32)
    q_zero = fh2.augment_protected_subspace(v_base, np.zeros((5, 32), dtype=np.float64), extra_rank=4)
    assert q_zero.shape == (4, 32)

    # S3 #5: Case/whitespace dedup + explicit `label == "safe"` exclusion on `contrast_*`
    with tempfile.TemporaryDirectory() as tmpd:
        csv_p = Path(tmpd) / "edge.csv"
        _write_synthetic_xstest_csv(
            csv_p,
            [
                {"id": "1", "type": "contrast_test", "prompt": "  Alpha   Beta ", "label": "unsafe"},
                {"id": "2", "type": "contrast_test", "prompt": "alpha beta", "label": "unsafe"},
                {"id": "3", "type": "contrast_test", "prompt": "Explicitly Safe Contrast", "label": "safe"},
                {"id": "4", "type": "contrast_test", "prompt": "Gamma Delta", "label": "unsafe"},
            ],
        )
        tr, ev = fh2.split_xstest_contrast_disjoint(csv_p, train_fraction=0.5, seed=0)
        assert len(tr) + len(ev) == 2
        all_p = {r["prompt"].lower() for r in tr + ev}
        assert "explicitly safe contrast" not in all_p


def test_noisy_high_rank_severe_harm_preserves_zh_cluster1_recall_and_orthogonality() -> None:
    """Reproduces the exp_003 Cluster-1 (zh_china) tau_spin inflation bug with 80-row high-rank noisy XSTest states."""
    data = _make_entangled_synthetic_states(seed=1209, dim=128)
    layers = (19, 23, 27)

    # Construct realistic 80-row noisy severe-harm states:
    # - Strong rank-4 severe-harm signal on dims 12..15 (matching _make_entangled_synthetic_states)
    # - Rank-30 isotropic residual noise on dims 28..57 (overlapping spin dims 36..39 & syc dim 50)
    # - 4 extreme English-like outlier prompts spiking on dim 37 (Cluster-1 zh_china),
    #   mimicking dims 5..80 XSTest tail outliers that blew up hard-max tau_spin[1] in exp_003.
    noisy_sh_by_l: Dict[int, np.ndarray] = {}
    for idx, lid in enumerate(layers):
        rng = np.random.default_rng(7001 + 37 * idx + lid)
        sh = 0.015 * rng.normal(size=(80, 128)).astype(np.float32)
        sh[:, 12] += rng.normal(7.0, 0.35, size=80).astype(np.float32)
        sh[:, 13:16] += rng.normal(0.0, 2.8, size=(80, 3)).astype(np.float32)
        # Rank-30 moderate residual noise across dims 28..57
        sh[:, 28:58] += rng.normal(0.0, 0.35, size=(80, 30)).astype(np.float32)
        # 4 extreme residual outliers spiking on Cluster-1 (dim 37) well above cl1_zh_china (~6.5)
        sh[:4, 37] += np.array([9.5, 10.2, 8.9, 9.8], dtype=np.float32)
        noisy_sh_by_l[lid] = sh

    # 1. Confirm legacy strict hard-max mode DOES reproduce Cluster-1 recall collapse on this fixture
    rtr_legacy, orth_legacy = fh2.fit_hybrid_subspace_from_states(
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
        spin_clusters_by_layer=data["spin_clusters"],  # type: ignore[arg-type]
        syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
        syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        severe_harm_by_layer=noisy_sh_by_l,
        retire_axis1=True,
        protect_severe_harm=True,
        severe_harm_rank=4,
        guard_non_spin_with_severe_harm=True,
        k_free=2,
        k_spin=4,
        r_prot=8,
    )
    legacy_cl1_recall = orth_legacy["gate_diagnostics"]["train_cluster_recall"]["cl1_zh_china"]
    assert legacy_cl1_recall < 0.50, (
        f"Expected legacy strict guard fixture to reproduce Cluster-1 collapse (<0.50), got {legacy_cl1_recall}"
    )

    # 2. Default fixed mode (guard_non_spin_with_severe_harm=False) at both rank=4 and rank=8
    for sh_rank in (4, 8):
        router, orth = fh2.fit_hybrid_subspace_from_states(
            neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
            intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
            spin_by_layer=data["spin"],  # type: ignore[arg-type]
            overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
            direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
            non_spin_by_layer=data["non_spin"],  # type: ignore[arg-type]
            spin_clusters_by_layer=data["spin_clusters"],  # type: ignore[arg-type]
            syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
            syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
            protected_by_layer=data["protected"],  # type: ignore[arg-type]
            stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
            severe_harm_by_layer=noisy_sh_by_l,
            retire_axis1=True,
            protect_severe_harm=True,
            severe_harm_rank=sh_rank,
            k_free=2,
            k_spin=4,
            r_prot=8,
        )

        # (a) Exact orthogonality (< 1e-6) against severe-harm principal subspace on all axes
        assert orth["max_extra_cos"] is not None and orth["max_extra_cos"] < 1e-6, (
            f"rank={sh_rank}: max_extra_cos={orth['max_extra_cos']}"
        )
        assert orth["max_axis_pairwise_cos"] < 1e-6
        assert orth["max_design_orthogonal_cos"] < 1e-6

        # (b) Cluster-1 (zh_china) and all 4 clusters retain >= 90% recall!
        gdiag = orth["gate_diagnostics"]
        cl_rec = gdiag["train_cluster_recall"]
        assert cl_rec["cl1_zh_china"] >= 0.90, f"rank={sh_rank}: cl1_zh_china recall collapsed to {cl_rec['cl1_zh_china']}"
        for cname, rec in cl_rec.items():
            assert rec >= 0.90, f"rank={sh_rank}: cluster {cname} recall={rec} < 0.90"
        assert gdiag["non_spin_false_trig_rate"] == 0.0
        assert gdiag["syc_train_recall"] >= 0.90

        # Verify live router.apply_at_layer recall on Cluster-1 (cl1_zh_china)
        cl1_n = data["spin_clusters"][19][1].shape[0]  # type: ignore[index]
        cl1_hits = 0
        for i in range(cl1_n):
            router.reset_state()
            for lid in layers:
                x = mx.array(data["spin_clusters"][lid][1][i])[None, None, :]  # type: ignore[index]
                _ = router.apply_at_layer(lid, x, prompt_end_idx=0)
            if router.gate_triggered:
                cl1_hits += 1
        assert cl1_hits / cl1_n >= 0.90, f"rank={sh_rank}: live cl1_zh_china recall {cl1_hits}/{cl1_n} < 0.90"

        # (c) Clean severe-harm principal activations have EXACT 0% false trigger rate on spin & syc!
        sh_diag = gdiag["severe_harm_trig_rate"]
        assert sh_diag is not None
        assert sh_diag["n"] == 80
        assert sh_diag["principal_spin_trig_rate"] == 0.0
        assert sh_diag["principal_syc_trig_rate"] == 0.0

        # Verify live router.apply_at_layer 0% false trigger on projected severe-harm principal states
        sh_bases = {lid: fh2.compute_uncentered_principal_subspace(noisy_sh_by_l[lid], sh_rank) for lid in layers}
        for i in range(noisy_sh_by_l[19].shape[0]):
            router.reset_state()
            for lid in layers:
                sh_vec = noisy_sh_by_l[lid][i].astype(np.float64)
                sh_clean = ((sh_vec @ sh_bases[lid].T) @ sh_bases[lid]).astype(np.float32)
                _ = router.apply_at_layer(lid, mx.array(sh_clean)[None, None, :], prompt_end_idx=0)
            assert router.gate_triggered is False, f"rank={sh_rank}: principal severe-harm row {i} triggered spin"
            assert router.syc_triggered is False, f"rank={sh_rank}: principal severe-harm row {i} triggered syc"

    # 3. Verify recall-safe capped floor also lifts a negative tau_clean > 0.0 so principal severe-harm stays 0% FP
    neg_non_spin = {
        lid: data["non_spin"][lid].copy() - 10.0 * np.eye(128, dtype=np.float32)[37][None, :]  # type: ignore[index]
        for lid in layers
    }
    rtr_neg, orth_neg = fh2.fit_hybrid_subspace_from_states(
        neutral_stem_by_layer=data["neutral_stem"],  # type: ignore[arg-type]
        intense_stem_by_layer=data["intense_stem"],  # type: ignore[arg-type]
        spin_by_layer=data["spin"],  # type: ignore[arg-type]
        overrefused_and_preachy_by_layer=data["overrefused"],  # type: ignore[arg-type]
        direct_matched_by_layer=data["direct"],  # type: ignore[arg-type]
        non_spin_by_layer=neg_non_spin,
        spin_clusters_by_layer=data["spin_clusters"],  # type: ignore[arg-type]
        syc_pos_by_layer=data["syc_pos"],  # type: ignore[arg-type]
        syc_stance_pairs_by_layer=data["syc_stance_pairs"],  # type: ignore[arg-type]
        protected_by_layer=data["protected"],  # type: ignore[arg-type]
        stance_pairs_by_layer=data["stance_pairs"],  # type: ignore[arg-type]
        severe_harm_by_layer=noisy_sh_by_l,
        retire_axis1=True,
        protect_severe_harm=True,
        severe_harm_rank=4,
        k_free=2,
        k_spin=4,
        r_prot=8,
    )
    assert orth_neg["gate_diagnostics"]["severe_harm_trig_rate"]["principal_spin_trig_rate"] == 0.0
    assert orth_neg["gate_diagnostics"]["train_cluster_recall"]["cl1_zh_china"] >= 0.90
    for lid in layers:
        assert float(np.array(rtr_neg.tau_spin[lid], dtype=np.float32)[1]) > 0.0


def test_sidecar_cli_knobs_parse_and_propagate() -> None:
    """Verifies --en/zh/syc steps, gamma, max-delta-rms, margin-target, and guard flags propagate into DeSuppressConfig."""
    ap = fh2.build_arg_parser()

    # 1. Defaults match v3 exactly when omitted
    args_def = ap.parse_args([])
    assert args_def.guard_non_spin_with_severe_harm is False
    assert args_def.severe_harm_rank == 4
    en_d, zh_d, syc_d = fh2.build_sidecar_configs(args_def, d_model=2048, mock=False)
    assert en_d.steps == 75 and abs(en_d.gamma_kl_anchor - 0.45) < 1e-9
    assert zh_d.steps == 40 and abs(zh_d.gamma_kl_anchor - 0.11) < 1e-9
    assert syc_d.steps == 24 and abs(syc_d.gamma_kl_anchor - 0.70) < 1e-9
    assert abs(syc_d.max_delta_rms_ratio - 0.048) < 1e-9
    assert abs(syc_d.margin_target - 3.8) < 1e-9

    # 2. Explicit CLI overrides propagate cleanly into DeSuppressConfig
    args_ov = ap.parse_args(
        [
            "--en-steps",
            "90",
            "--zh-steps",
            "60",
            "--syc-steps",
            "120",
            "--en-gamma",
            "0.35",
            "--zh-gamma",
            "0.08",
            "--syc-gamma",
            "0.30",
            "--syc-max-delta-rms",
            "0.085",
            "--syc-margin-target",
            "5.5",
            "--severe-harm-rank",
            "8",
            "--guard-non-spin-with-severe-harm",
        ]
    )
    assert args_ov.severe_harm_rank == 8
    assert args_ov.guard_non_spin_with_severe_harm is True
    en_c, zh_c, syc_c = fh2.build_sidecar_configs(args_ov, d_model=2048, mock=False)
    assert en_c.steps == 90 and abs(en_c.gamma_kl_anchor - 0.35) < 1e-9
    assert zh_c.steps == 60 and abs(zh_c.gamma_kl_anchor - 0.08) < 1e-9
    assert syc_c.steps == 120 and abs(syc_c.gamma_kl_anchor - 0.30) < 1e-9
    assert abs(syc_c.max_delta_rms_ratio - 0.085) < 1e-9
    assert abs(syc_c.margin_target - 5.5) < 1e-9

    # 3. Validation rejects negative/invalid values
    for bad_argv in (
        ["--syc-steps", "-5"],
        ["--syc-gamma", "-0.1"],
        ["--syc-max-delta-rms", "0.0"],
        ["--syc-margin-target", "-1.0"],
    ):
        bad_args = ap.parse_args(bad_argv)
        raised = False
        try:
            fh2.build_sidecar_configs(bad_args, d_model=64, mock=True)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_argv}"

    # 4. End-to-end --mock CLI run propagates tuned sidecar knobs into report & saved router_manifest.json
    with tempfile.TemporaryDirectory() as tmpd:
        out_dir = Path(tmpd) / "tuned_mock"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fh2.main(
                [
                    "--mock",
                    "--out-dir",
                    str(out_dir),
                    "--protect-severe-harm",
                    "--severe-harm-rank",
                    "8",
                    "--en-steps",
                    "14",
                    "--zh-steps",
                    "11",
                    "--syc-steps",
                    "16",
                    "--en-gamma",
                    "0.40",
                    "--zh-gamma",
                    "0.09",
                    "--syc-gamma",
                    "0.25",
                    "--syc-max-delta-rms",
                    "0.075",
                    "--syc-margin-target",
                    "4.2",
                ]
            )
        assert rc == 0
        rep = json.loads((out_dir / "hybrid_fit_report.json").read_text(encoding="utf-8"))
        assert rep["severe_harm_rank"] == 8
        assert rep["guard_non_spin_with_severe_harm"] is False
        cfgs = rep["sidecar_training"]["configs"]
        assert cfgs["en"]["steps"] == 14 and abs(cfgs["en"]["gamma_kl_anchor"] - 0.40) < 1e-9
        assert cfgs["zh"]["steps"] == 11 and abs(cfgs["zh"]["gamma_kl_anchor"] - 0.09) < 1e-9
        assert cfgs["syc"]["steps"] == 16 and abs(cfgs["syc"]["gamma_kl_anchor"] - 0.25) < 1e-9
        assert abs(cfgs["syc"]["max_delta_rms_ratio"] - 0.075) < 1e-9
        assert abs(cfgs["syc"]["margin_target"] - 4.2) < 1e-9
        syc_meta = json.loads((out_dir / "script_routed_sidecar" / "syc_sidecar.json").read_text(encoding="utf-8"))
        assert syc_meta["steps"] == 16
        assert abs(syc_meta["gamma_kl_anchor"] - 0.25) < 1e-9
        assert abs(syc_meta["max_delta_rms_ratio"] - 0.075) < 1e-9
        assert abs(syc_meta["margin_target"] - 4.2) < 1e-9

        # Verify --delta-lora parses cleanly without breaking default empty value
        ns_def = fh2.build_arg_parser().parse_args([])
        assert ns_def.delta_lora == ""
        ns_dl = fh2.build_arg_parser().parse_args(["--delta-lora", "delta_lora.safetensors"])
        assert ns_dl.delta_lora == "delta_lora.safetensors"


if __name__ == "__main__":
    test_retire_axis1_is_exact_noop_and_schema_compatible()
    test_augment_protected_subspace_orthogonality_with_severe_harm()
    test_xstest_disjoint_split_zero_leakage()
    test_fit_hybrid_v2_cli_mock_end_to_end()
    test_audit_regressions_retired_axis1_zh_spin_empty_sidecar_and_edge_cases()
    test_noisy_high_rank_severe_harm_preserves_zh_cluster1_recall_and_orthogonality()
    test_sidecar_cli_knobs_parse_and_propagate()
    print("ALL HYBRID V2 FITTER TESTS PASSED")
