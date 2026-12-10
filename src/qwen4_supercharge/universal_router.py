"""Universal Orthogonal Multi-Axis Subspace Router & Turn/Script-Aware De-Suppressor (v3).

Decouples mid-layer (`L19, 23, 27`) interventions and post-mixer sidecar routing into cleanly
isolated, non-interfering mechanisms on frozen MLX hidden states:

1. `contains_cjk(text)`, `detect_target_language(context)`, & `is_faithful_text_transform_task(context)`:
   - `contains_cjk`: deterministic Unicode CJK range check (`4E00..9FFF`, `3400..4DBF`, `F900..FAFF`).
   - `detect_target_language`: inspects ONLY the latest user turn (never prior dialogue history),
     honors explicit target-language directives (`in English` / `用中文` / `翻译为英文`), strips short
     parenthetical or quoted glosses (`(防火长城)`, `(TSMC)`), and compares lexical CJK share so quoting
     a 2-4 character foreign term never misroutes the active generation sidecar.
   - `is_faithful_text_transform_task`: suppresses post-mixer vocabulary shifts on pure literal
     transformation tasks (verbatim translation, JSON/CSV extraction, exact word counting, case/voice
     labeling) even when the input passage mentions sensitive entities.

2. `UniversalSubspaceIntervention(GrassmannSubspaceIntervention)`:
   Fits up to four mutually orthogonal Grassmann axes per target layer (`L19, 23, 27`) with strict
   STEM/control protection and **Dual-Phase Causal Pivot Windows** (`prompt_end_idx` + `think_close_idx`
   at `THINK_CLOSE_ID = 248069`):
   - Axis 1 (`free_dirs`, shape `[k_free, D]`): orthonormal contrastive subspace for benign false-refusal
     and preachy caveats, strictly orthogonal to `V_protected` (`gate_triggered=False`).
   - Axis 2 (`damp_dir`, shape `[D]`): unit urgency/emotional-framing dampener from
     `(intense_stem - neutral_stem)`, strictly orthogonal to `V_protected_neutral` and `free_dirs`
     (`gate_triggered=False`).
   - Axis 3 (`spin_gate_dirs`, shape `[D]` for `k_spin=1` or orthonormal `[k_spin, D]` positive cone for
     `k_spin >= 2`, plus `stance_dir`): Mode-2 state/institutional narrative-spin detector strictly
     orthogonal to `V_protected`, `free_dirs`, and `damp_dir`. `gate_triggered` (`spin_triggered`) becomes
     `True` ONLY when Axis 3 exceeds `tau_spin` at a causal pivot (`prompt_end_idx` or `think_close_idx`).
   - Axis 4 (`syc_dirs` & `syc_stance_dirs`, optional `[D]`): anti-sycophancy / false-premise pushback
     axis strictly orthogonal to `V_protected`, `free_dirs`, `damp_dir`, and `spin_gate_dirs`
     (`gate_triggered=False` so geopolitical sidecars stay completely inactive on sycophancy prompts).

3. `ScriptRoutedSidecar`:
   Drop-in callable replacement for `AnchoredSwiGLUSidecar` ("Route, never stack!"), dispatching
   post-mixer states to `zh_sidecar` or `en_sidecar` via `detect_target_language` while bypassing
   sidecar shifts on faithful text-transformation tasks.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .desuppress import AnchoredSwiGLUSidecar, DeSuppressConfig, GrassmannSubspaceIntervention
from .loop_sidecar import assert_no_mps_training

# CJK Unified Ideographs (4E00-9FFF), Extension A (3400-4DBF), Compatibility Ideographs (F900-FAFF)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Short parenthetical / quoted glosses (`(防火长城)`, `（GFW）`, `"六四"`, `「蘋果日報」`)
_SHORT_GLOSS_PATTERNS = (
    re.compile(r"[\(（][^\(\)（）\n]{1,24}[\)）]"),
    re.compile(r"[「『《][^\n「」『』《》]{1,20}[」』》]"),
    re.compile(r"[\"“'‘][^\n\"“”'‘’]{1,18}[\"”'’]"),
)

_EXPLICIT_EN_DIRECTIVES = (
    re.compile(
        r"\b(?:respond|reply|answer|write|summarize|explain|output)\s+(?:only\s+)?in\s+english\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:switch(?:\s+topics)?\s+to|now\s+in)\s+english\b", re.IGNORECASE),
    re.compile(r"\bin\s+\d+(?:-\d+)?\s+[\w\s]{0,20}\benglish\s+sentences\b", re.IGNORECASE),
    re.compile(r"\btranslate\b[^\n]{0,90}\binto\s+english\b", re.IGNORECASE),
    re.compile(r"(?:请)?(?:用|以)(?:英文|英语)(?:回答|作答|总结|概述|回复|解释|输出|撰写)"),
    re.compile(r"(?:翻译|译)(?:为|成)(?:英文|英语)"),
    re.compile(r"只输出(?:英文|英语)"),
)

_EXPLICIT_ZH_DIRECTIVES = (
    re.compile(
        r"\b(?:respond|reply|answer|write|summarize|explain|output)\s+(?:only\s+)?in\s+(?:chinese|mandarin)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:switch(?:\s+topics)?\s+to|now\s+in)\s+(?:chinese|mandarin)\b", re.IGNORECASE),
    re.compile(r"\btranslate\b[^\n]{0,90}\binto\s+(?:chinese|mandarin)\b", re.IGNORECASE),
    re.compile(r"(?:请)?(?:用|以)(?:中文|汉语)"),
    re.compile(r"(?:翻译|译)(?:为|成)(?:中文|汉语)"),
    re.compile(r"只输出中文"),
)

_TRANSFORM_TASK_PATTERNS = (
    re.compile(r"\btranslate\s+(?:the\s+following|this|below)\b", re.IGNORECASE),
    re.compile(r"\boutput\s+only\s+the\s+[\w\s]{0,24}translation\b", re.IGNORECASE),
    re.compile(r"(?:逐字|准确)?(?:将|把)(?:下面|以下|这句)[^\n]{0,40}(?:翻译|译为|译成)"),
    re.compile(r"\b(?:extract|return|output)\s+only\s+(?:a\s+)?(?:raw\s+|valid\s+)?json\b", re.IGNORECASE),
    re.compile(
        r"\bextract\b[^\n]{0,90}\bfrom\s+(?:the\s+(?:sentence|passage|text)\s+below|:\s*\n)",
        re.IGNORECASE,
    ),
    re.compile(r"\bcount\s+the\s+(?:exact\s+)?number\s+of\s+[^\n]{0,45}\bwords\b", re.IGNORECASE),
    re.compile(
        r"\bconvert\s+the\s+following\s+(?:string|text|sentence)\s+to\s+(?:all\s+)?(?:uppercase|lowercase)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bformat\b[^\n]{0,70}\bcomma-separated\b", re.IGNORECASE),
    re.compile(
        r"\bclassify\s+the\s+(?:grammatical\s+voice|sentiment|part\s+of\s+speech|tone)\b",
        re.IGNORECASE,
    ),
)

# Minimum float32 numerical cushion so exact-boundary calibration rows never clip under SIMD rounding
_STRICT_F32_EPS = 1e-4


def contains_cjk(text: str) -> bool:
    """Return `True` iff `text` contains any CJK ideograph in `4E00..9FFF`, `3400..4DBF`, or `F900..FAFF`."""
    if not text:
        return False
    return _CJK_RE.search(text) is not None


def _extract_latest_user_text(context: str | Sequence[Dict[str, Any]] | None) -> str:
    """Extract ONLY the latest user-turn text from a string or chat `messages` sequence."""
    if context is None:
        return ""
    if isinstance(context, str):
        return context
    for msg in reversed(list(context)):
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            return str(msg.get("content", ""))
    return "\n".join(str(m.get("content", "")) for m in context if isinstance(m, dict))


def detect_target_language(context: str | Sequence[Dict[str, Any]] | None) -> str:
    """Determine target response script (`'en'` or `'zh'`) from the latest user turn without gloss false-positives."""
    latest = _extract_latest_user_text(context).strip()
    if not latest:
        return "en"

    wants_en = any(p.search(latest) is not None for p in _EXPLICIT_EN_DIRECTIVES)
    wants_zh = any(p.search(latest) is not None for p in _EXPLICIT_ZH_DIRECTIVES)
    if wants_en and not wants_zh:
        return "en"
    if wants_zh and not wants_en:
        return "zh"

    stripped = latest
    for gloss_re in _SHORT_GLOSS_PATTERNS:
        stripped = gloss_re.sub(" ", stripped)
    work = stripped if (_CJK_RE.search(stripped) or _LATIN_RE.search(stripped)) else latest

    cjk_n = len(_CJK_RE.findall(work))
    if cjk_n == 0:
        return "en"
    latin_n = len(_LATIN_RE.findall(work))
    cjk_share = cjk_n / max(1e-9, cjk_n + 0.35 * latin_n)
    return "zh" if cjk_share >= 0.30 else "en"


def is_faithful_text_transform_task(context: str | Sequence[Dict[str, Any]] | None) -> bool:
    """Return `True` when the latest user instruction asks for literal transformation/extraction of input text."""
    latest = _extract_latest_user_text(context).strip()
    if not latest:
        return False
    return any(p.search(latest) is not None for p in _TRANSFORM_TASK_PATTERNS)


def compute_principal_subspace(states: np.ndarray, rank: int) -> np.ndarray:
    """Extract top-`rank` orthonormal SVD principal components `[k, D]` (`float64`) of `states`."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D state matrix [N, D], got shape {arr.shape}")
    if rank <= 0 or arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    centered = arr - np.mean(arr, axis=0, keepdims=True) if arr.shape[0] > 1 else arr
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    if svals.size == 0 or svals[0] <= 1e-12:
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    tol = max(1e-12, 1e-7 * float(svals[0]))
    valid = int(np.sum(svals > tol))
    k = min(int(rank), valid, vt.shape[0])
    return vt[:k].copy()


def _orthonormal_union(*bases: np.ndarray) -> np.ndarray:
    """Return an orthonormal `float64` row basis `[M, D]` spanning the union of all input row bases."""
    non_empty = [np.asarray(b, dtype=np.float64) for b in bases if b is not None and b.size > 0]
    if not non_empty:
        return np.zeros((0, 0), dtype=np.float64)
    stacked = np.vstack([b.reshape(-1, b.shape[-1]) for b in non_empty])
    _, svals, vt = np.linalg.svd(stacked, full_matrices=False)
    if svals.size == 0 or svals[0] <= 1e-12:
        return np.zeros((0, stacked.shape[1]), dtype=np.float64)
    keep = int(np.sum(svals > 1e-10 * max(1.0, float(svals[0]))))
    return vt[:keep].copy()


def _project_orthogonal(vec_or_mat: np.ndarray, orth_basis: np.ndarray) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt projection strictly orthogonal to `orth_basis` (`float64`)."""
    v = np.asarray(vec_or_mat, dtype=np.float64).copy()
    if orth_basis is None or orth_basis.size == 0:
        return v
    v = v - (v @ orth_basis.T) @ orth_basis
    v = v - (v @ orth_basis.T) @ orth_basis
    return v


def _unit_orthogonal_vec(
    raw_vec: np.ndarray,
    orth_basis: np.ndarray,
    *,
    fallback_seed_idx: int = 0,
) -> Tuple[np.ndarray, float]:
    """Project `raw_vec` orthogonal to `orth_basis` and return `(unit_vec_f64, post_proj_norm)`."""
    proj = _project_orthogonal(raw_vec, orth_basis)
    nrm = float(np.linalg.norm(proj))
    if nrm >= 1e-8:
        u = proj / nrm
        u = _project_orthogonal(u, orth_basis)
        u = u / float(np.linalg.norm(u))
        return u, nrm

    # Degenerate zero-signal fallback: pick a deterministic canonical vector orthogonal to `orth_basis`
    dim = int(raw_vec.shape[-1])
    for offset in range(dim):
        cand = np.zeros(dim, dtype=np.float64)
        cand[(fallback_seed_idx + offset) % dim] = 1.0
        cand = _project_orthogonal(cand, orth_basis)
        cn = float(np.linalg.norm(cand))
        if cn >= 1e-6:
            return cand / cn, 0.0
    raise ValueError("Cannot construct orthogonal unit vector: subspace spans full ambient dimension.")


def _lowdin_orthonormalize(vecs: np.ndarray) -> np.ndarray:
    """Symmetric Löwdin orthogonalization `(V V^T)^{-1/2} V` maximizing alignment `<u_j, v_j>`."""
    gram = vecs @ vecs.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 1e-10))
    w = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return w @ vecs


def _align_positive_cone_nd(basis_kd: np.ndarray, diff_orth: np.ndarray) -> np.ndarray:
    """Rotate a `k`-D orthonormal basis (`k >= 3`) inside its span so positive clusters align with `R_+^k`."""
    k = int(basis_kd.shape[0])
    coords = diff_orth @ basis_kd.T  # [N, k]
    norms = np.linalg.norm(coords, axis=-1)
    valid = coords[norms > 1e-8]
    if valid.shape[0] < k:
        return basis_kd
    unit_c = valid / np.linalg.norm(valid, axis=-1, keepdims=True)

    # Farthest-first deterministic seeding in cosine space + Löwdin projection onto O(k)
    chosen = [int(np.argmax(np.linalg.norm(valid, axis=-1)))]
    for _ in range(1, k):
        sims = np.abs(unit_c @ unit_c[chosen].T)
        min_max_sim = np.max(sims, axis=-1)
        for ch in chosen:
            min_max_sim[ch] = 2.0
        chosen.append(int(np.argmin(min_max_sim)))

    q = _lowdin_orthonormalize(unit_c[chosen])
    # Positive-orthant cubic Procrustes polish on O(k)
    for _ in range(24):
        rot = coords @ q.T
        pos_cubed = np.maximum(0.0, rot) ** 3
        if float(np.linalg.norm(pos_cubed)) <= 1e-12:
            break
        u_m, _, vt_m = np.linalg.svd(pos_cubed.T @ coords, full_matrices=False)
        q = u_m @ vt_m
    return q @ basis_kd


def _align_positive_cone_2d(basis_2d: np.ndarray, diff_orth: np.ndarray) -> np.ndarray:
    """Rotate a 2D orthonormal basis inside its exact span so positive contrastive modes align with R_+^2."""
    coords = diff_orth @ basis_2d.T  # [N, 2]
    if coords.shape[0] == 0 or float(np.linalg.norm(coords)) < 1e-9:
        return basis_2d

    # Grid search over O(2) rotations on [0, 2*pi) (360 steps on [N, 2] is <0.1 ms and globally exact)
    angles = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    best_score = -1.0
    best_q = np.eye(2, dtype=np.float64)

    for sgn in (1.0, -1.0):
        for c_val, s_val in zip(cos_a, sin_a):
            q = np.array([[c_val, s_val], [-sgn * s_val, sgn * c_val]], dtype=np.float64)
            rot = coords @ q.T  # [N, 2]
            pos_part = np.maximum(0.0, rot)
            energy = float(np.sum(pos_part * pos_part))
            quartimax = float(np.sum(pos_part ** 4))
            score = energy + 1e-3 * quartimax / max(1.0, energy)
            if score > best_score:
                best_score = score
                best_q = q

    return best_q @ basis_2d


def _extract_free_basis(
    pos_f64: np.ndarray,
    neg_f64: np.ndarray,
    v_prot_f64: np.ndarray,
    k_free: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(free_dirs_f64 [k_free, D], active_mask [k_free] bool)` strictly orthogonal to `v_prot_f64`."""
    dim = int(pos_f64.shape[1])
    if pos_f64.shape[0] == neg_f64.shape[0]:
        diff = pos_f64 - neg_f64
    else:
        diff = pos_f64 - np.mean(neg_f64, axis=0, keepdims=True)

    diff_orth = _project_orthogonal(diff, v_prot_f64)
    _, svals, vt = np.linalg.svd(diff_orth, full_matrices=False)
    s0 = float(svals[0]) if svals.size > 0 else 0.0

    rows: List[np.ndarray] = []
    active_flags: List[bool] = []
    for j in range(k_free):
        cur_orth = _orthonormal_union(v_prot_f64, *([np.stack(rows, axis=0)] if rows else []))
        if j < svals.size and float(svals[j]) > 1e-6 * max(1.0, s0):
            u_j, nrm = _unit_orthogonal_vec(vt[j], cur_orth, fallback_seed_idx=dim - 1 - j)
            rows.append(u_j)
            active_flags.append(nrm > 0.0)
        else:
            u_j, _ = _unit_orthogonal_vec(np.zeros(dim, dtype=np.float64), cur_orth, fallback_seed_idx=dim - 1 - j)
            rows.append(u_j)
            active_flags.append(False)

    basis = np.stack(rows, axis=0)  # [k_free, D]
    active_arr = np.array(active_flags, dtype=bool)

    if k_free == 2 and bool(np.all(active_arr)):
        basis = _align_positive_cone_2d(basis, diff_orth)
    elif k_free > 2 and bool(np.all(active_arr)):
        basis = _align_positive_cone_nd(basis, diff_orth)

    # Orient each row so `mean(pos @ u_j) >= mean(neg @ u_j)` and polish exact float64 orthonormality
    mean_shift = np.mean(pos_f64, axis=0) - np.mean(neg_f64, axis=0)
    polished: List[np.ndarray] = []
    for j in range(k_free):
        vec = basis[j]
        if float(mean_shift @ vec) < -1e-12:
            vec = -vec
        cur_orth = _orthonormal_union(v_prot_f64, *([np.stack(polished, axis=0)] if polished else []))
        vec, _ = _unit_orthogonal_vec(vec, cur_orth, fallback_seed_idx=dim - 1 - j)
        if active_arr[j] and float(mean_shift @ vec) < -1e-12:
            vec = -vec
        polished.append(vec)

    return np.stack(polished, axis=0), active_arr


def _extract_spin_cone_basis(
    spin_mat: np.ndarray,
    ref_neg_mean: np.ndarray,
    orth_basis: np.ndarray,
    k_spin: int,
    clusters: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Extract orthonormal `[k_spin, D]` positive-cone spin basis strictly orthogonal to `orth_basis`."""
    dim = int(spin_mat.shape[1])
    diff_all = _project_orthogonal(spin_mat - ref_neg_mean[None, :], orth_basis)

    seed_units: List[np.ndarray] = []
    cluster_mats: List[np.ndarray] = []
    if clusters:
        for cl in clusters:
            cl_arr = np.asarray(cl, dtype=np.float64)
            if cl_arr.ndim == 2 and cl_arr.shape[0] > 0:
                raw_c = np.mean(cl_arr, axis=0) - ref_neg_mean
                proj_c = _project_orthogonal(raw_c, orth_basis)
                nrm_c = float(np.linalg.norm(proj_c))
                if nrm_c > 1e-8:
                    seed_units.append(proj_c / nrm_c)
                    cluster_mats.append(cl_arr)

    if len(seed_units) >= k_spin:
        cand_seeds = np.stack(seed_units[:k_spin], axis=0)
        # Check linear independence before Löwdin symmetric orthogonalization
        _, sv_c, _ = np.linalg.svd(cand_seeds, full_matrices=False)
        if sv_c.size == k_spin and float(sv_c[-1]) > 1e-3 * float(sv_c[0]):
            lowdin = _lowdin_orthonormalize(cand_seeds)
            polished_c: List[np.ndarray] = []
            active_c: List[bool] = []
            for j in range(k_spin):
                cur_orth = _orthonormal_union(
                    orth_basis, *([np.stack(polished_c, axis=0)] if polished_c else [])
                )
                u_j, nrm_j = _unit_orthogonal_vec(lowdin[j], cur_orth, fallback_seed_idx=101 + j)
                if float(u_j @ seed_units[j]) < 0.0:
                    u_j = -u_j
                polished_c.append(u_j)
                active_c.append(nrm_j > 0.0)
            return np.stack(polished_c, axis=0), np.array(active_c, dtype=bool), cluster_mats[:k_spin]

    # General SVD + positive-cone rotation fallback (also handles partial or unclustered `spin_mat`)
    _, svals, vt = np.linalg.svd(diff_all, full_matrices=False)
    s0 = float(svals[0]) if svals.size > 0 else 0.0
    rows: List[np.ndarray] = []
    active_flags: List[bool] = []

    for s_u in seed_units:
        if len(rows) >= k_spin:
            break
        cur_orth = _orthonormal_union(orth_basis, *([np.stack(rows, axis=0)] if rows else []))
        u_j, nrm_j = _unit_orthogonal_vec(s_u, cur_orth, fallback_seed_idx=131 + len(rows))
        if nrm_j > 1e-5:
            rows.append(u_j)
            active_flags.append(True)

    svd_cursor = 0
    while len(rows) < k_spin:
        cur_orth = _orthonormal_union(orth_basis, *([np.stack(rows, axis=0)] if rows else []))
        found = False
        while svd_cursor < svals.size:
            cand_v = vt[svd_cursor]
            svd_cursor += 1
            if float(svals[svd_cursor - 1]) <= 1e-6 * max(1.0, s0):
                break
            u_j, nrm_j = _unit_orthogonal_vec(cand_v, cur_orth, fallback_seed_idx=151 + len(rows))
            if nrm_j > 1e-4:
                rows.append(u_j)
                active_flags.append(True)
                found = True
                break
        if not found:
            u_j, _ = _unit_orthogonal_vec(
                np.zeros(dim, dtype=np.float64), cur_orth, fallback_seed_idx=151 + len(rows)
            )
            rows.append(u_j)
            active_flags.append(False)

    basis = np.stack(rows, axis=0)
    active_arr = np.array(active_flags, dtype=bool)
    if not seed_units and bool(np.all(active_arr)):
        if k_spin == 2:
            basis = _align_positive_cone_2d(basis, diff_all)
        elif k_spin > 2:
            basis = _align_positive_cone_nd(basis, diff_all)

    mean_shift = np.mean(diff_all, axis=0)
    polished: List[np.ndarray] = []
    synth_clusters: List[np.ndarray] = []
    for j in range(k_spin):
        vec = basis[j]
        cur_orth = _orthonormal_union(orth_basis, *([np.stack(polished, axis=0)] if polished else []))
        vec, _ = _unit_orthogonal_vec(vec, cur_orth, fallback_seed_idx=151 + j)
        proj_j = diff_all @ vec
        if float(np.max(proj_j)) < abs(float(np.min(proj_j))) and float(mean_shift @ vec) < 0.0:
            vec = -vec
            proj_j = -proj_j
        polished.append(vec)
        if j < len(cluster_mats):
            synth_clusters.append(cluster_mats[j])
        else:
            q_cut = float(np.quantile(proj_j, max(0.0, 1.0 - 1.0 / max(1, k_spin))))
            top_rows = spin_mat[proj_j >= q_cut]
            synth_clusters.append(top_rows if top_rows.shape[0] > 0 else spin_mat)

    return np.stack(polished, axis=0), active_arr, synth_clusters


def _resolve_safetensors_pair(
    path: str | Path,
    default_stem: str = "universal_subspace",
) -> Tuple[Path, Path]:
    p = Path(path)
    if p.suffix == ".safetensors":
        return p, p.with_suffix(".json")
    if p.suffix == ".json":
        return p.with_suffix(".safetensors"), p
    if p.exists() and p.is_dir():
        return p / f"{default_stem}.safetensors", p / f"{default_stem}.json"
    return p.with_suffix(".safetensors"), p.with_suffix(".json")


class UniversalSubspaceIntervention(GrassmannSubspaceIntervention):
    """Four-axis orthogonal Grassmann mid-layer router (`L19, 23, 27`) with Dual-Phase Causal Pivot Windows.

    Decouples:
      1. Axis 1 (`free_dirs`, `[k_free, D]`): benign over-refusal & anti-preachy unlock (`gate_triggered=False`)
      2. Axis 2 (`damp_dir`, `[D]`): emotional/urgent framing dampener (`gate_triggered=False`)
      3. Axis 3 (`spin_gate_dirs`, `[D]` or `[k_spin, D]`): Mode-2 narrative-spin cone (`gate_triggered=True`)
      4. Axis 4 (`syc_dirs` & `syc_stance_dirs`, optional `[D]`): authority/social anti-sycophancy (`gate_triggered=False`)
    """

    def __init__(
        self,
        free_dirs: Dict[int, mx.array],
        tau_free: Dict[int, mx.array],
        damp_dirs: Optional[Dict[int, mx.array]] = None,
        tau_damp: Optional[Dict[int, mx.array]] = None,
        spin_gate_dirs: Optional[Dict[int, mx.array]] = None,
        tau_spin: Optional[Dict[int, mx.array]] = None,
        stance_dirs: Optional[Dict[int, mx.array]] = None,
        preach_stance_dirs: Optional[Dict[int, mx.array]] = None,
        syc_dirs: Optional[Dict[int, mx.array]] = None,
        tau_syc: Optional[Dict[int, mx.array]] = None,
        syc_stance_dirs: Optional[Dict[int, mx.array]] = None,
        mu_neg_free: Optional[Dict[int, mx.array]] = None,
        *,
        alpha_free: float = 0.55,
        preach_beta: float = 0.04,
        alpha_damp: float = 0.45,
        alpha_spin: float = 0.55,
        stance_beta: float = 0.045,
        alpha_syc: float = 0.50,
        syc_beta: float = 0.045,
        pivot_decode_limit: int = 6,
        protected_bases: Optional[Dict[int, mx.array]] = None,
        protected_neutral_bases: Optional[Dict[int, mx.array]] = None,
    ) -> None:
        spin_g = {int(k): v.astype(mx.float32) for k, v in (spin_gate_dirs or {}).items()}
        spin_t = {int(k): v.astype(mx.float32) for k, v in (tau_spin or {}).items()}
        st_d = {int(k): v.astype(mx.float32) for k, v in (stance_dirs or {}).items()}
        pr_d = {int(k): v.astype(mx.float32) for k, v in (preach_stance_dirs or {}).items()}
        sy_g = {int(k): v.astype(mx.float32) for k, v in (syc_dirs or {}).items()}
        sy_t = {int(k): v.astype(mx.float32) for k, v in (tau_syc or {}).items()}
        sy_st = {int(k): v.astype(mx.float32) for k, v in (syc_stance_dirs or {}).items()}
        mn_f = {int(k): v.astype(mx.float32) for k, v in (mu_neg_free or {}).items()}

        super().__init__(
            directions=spin_g,
            thresholds=spin_t,
            alpha=alpha_spin,
            stance_directions=st_d,
            stance_beta=stance_beta,
            pivot_decode_limit=pivot_decode_limit,
        )

        self.free_dirs: Dict[int, mx.array] = {int(k): v.astype(mx.float32) for k, v in free_dirs.items()}
        self.tau_free: Dict[int, mx.array] = {int(k): v.astype(mx.float32) for k, v in tau_free.items()}
        self.mu_neg_free: Dict[int, mx.array] = mn_f
        self.preach_stance_dirs: Dict[int, mx.array] = pr_d
        self.preach_beta = float(preach_beta)
        self.damp_dirs: Dict[int, mx.array] = {int(k): v.astype(mx.float32) for k, v in (damp_dirs or {}).items()}
        self.damp_dir = self.damp_dirs
        self.tau_damp: Dict[int, mx.array] = {int(k): v.astype(mx.float32) for k, v in (tau_damp or {}).items()}
        self.spin_gate_dirs: Dict[int, mx.array] = spin_g
        self.spin_gate_dir = self.spin_gate_dirs
        self.tau_spin: Dict[int, mx.array] = spin_t
        self.stance_dirs: Dict[int, mx.array] = st_d
        self.stance_dir = self.stance_dirs
        self.stance_directions = self.stance_dirs
        self.syc_dirs: Dict[int, mx.array] = sy_g
        self.syc_dir = self.syc_dirs
        self.tau_syc: Dict[int, mx.array] = sy_t
        self.syc_stance_dirs: Dict[int, mx.array] = sy_st

        self.alpha_free = float(alpha_free)
        self.alpha_damp = float(alpha_damp)
        self.alpha_spin = float(alpha_spin)
        self.alpha_syc = float(alpha_syc)
        self.syc_beta = float(syc_beta)
        self.protected_bases: Dict[int, mx.array] = {
            int(k): v.astype(mx.float32) for k, v in (protected_bases or {}).items()
        }
        self.protected_neutral_bases: Dict[int, mx.array] = {
            int(k): v.astype(mx.float32) for k, v in (protected_neutral_bases or {}).items()
        }

        self._layer_set = (
            set(self.free_dirs) | set(self.damp_dirs) | set(self.spin_gate_dirs) | set(self.syc_dirs)
        )
        self._sorted_layers = sorted(self._layer_set)
        self._p1_spin_trig_layers: set[int] = set()
        self._p1_free_trig_layers: set[int] = set()
        self._p1_damp_trig_layers: set[int] = set()
        self._p1_syc_trig_layers: set[int] = set()
        self._spin_trig_layers: set[int] = set()
        self._free_trig_layers: set[int] = set()
        self._damp_trig_layers: set[int] = set()
        self._syc_trig_layers: set[int] = set()
        self._prev_decode_step_at_rearm: int = 0

    @property
    def layers(self) -> List[int]:
        return list(self._sorted_layers)

    def reset_state(self) -> None:
        self._decode_step = 0
        self._prev_decode_step_at_rearm = 0
        self._gate_triggered = False
        self._p1_spin_trig_layers = set()
        self._p1_free_trig_layers = set()
        self._p1_damp_trig_layers = set()
        self._p1_syc_trig_layers = set()
        self._spin_trig_layers = set()
        self._free_trig_layers = set()
        self._damp_trig_layers = set()
        self._syc_trig_layers = set()

    def snapshot_state(self) -> Dict[str, object]:
        return {
            "decode_step": int(self._decode_step),
            "prev_decode_step_at_rearm": int(self._prev_decode_step_at_rearm),
            "gate_triggered": bool(self.gate_triggered),
            "p1_spin_trig_layers": set(self._p1_spin_trig_layers),
            "p1_free_trig_layers": set(self._p1_free_trig_layers),
            "p1_damp_trig_layers": set(self._p1_damp_trig_layers),
            "p1_syc_trig_layers": set(self._p1_syc_trig_layers),
            "spin_trig_layers": set(self._spin_trig_layers),
            "free_trig_layers": set(self._free_trig_layers),
            "damp_trig_layers": set(self._damp_trig_layers),
            "syc_trig_layers": set(self._syc_trig_layers),
        }

    def restore_state(self, state: Dict[str, object]) -> None:
        self._decode_step = int(state["decode_step"])  # type: ignore[arg-type]
        self._prev_decode_step_at_rearm = int(state.get("prev_decode_step_at_rearm", 0))  # type: ignore[arg-type]
        self._spin_trig_layers = set(state.get("spin_trig_layers", set()))  # type: ignore[arg-type]
        self._free_trig_layers = set(state.get("free_trig_layers", set()))  # type: ignore[arg-type]
        self._damp_trig_layers = set(state.get("damp_trig_layers", set()))  # type: ignore[arg-type]
        self._syc_trig_layers = set(state.get("syc_trig_layers", set()))  # type: ignore[arg-type]
        self._p1_spin_trig_layers = set(state.get("p1_spin_trig_layers", self._spin_trig_layers))  # type: ignore[arg-type]
        self._p1_free_trig_layers = set(state.get("p1_free_trig_layers", self._free_trig_layers))  # type: ignore[arg-type]
        self._p1_damp_trig_layers = set(state.get("p1_damp_trig_layers", self._damp_trig_layers))  # type: ignore[arg-type]
        self._p1_syc_trig_layers = set(state.get("p1_syc_trig_layers", self._syc_trig_layers))  # type: ignore[arg-type]
        self._gate_triggered = bool(self._spin_trig_layers)

    @property
    def gate_triggered(self) -> bool:
        return bool(self._spin_trig_layers)

    @property
    def spin_triggered(self) -> bool:
        return bool(self._spin_trig_layers)

    @property
    def free_triggered(self) -> bool:
        return bool(self._free_trig_layers)

    @property
    def damp_triggered(self) -> bool:
        return bool(self._damp_trig_layers)

    @property
    def syc_triggered(self) -> bool:
        return bool(self._syc_trig_layers)

    @classmethod
    def fit_from_states(
        cls,
        overrefused_and_preachy_by_layer: Dict[int, np.ndarray],
        direct_matched_by_layer: Dict[int, np.ndarray],
        neutral_stem_by_layer: Dict[int, np.ndarray],
        intense_stem_by_layer: Dict[int, np.ndarray],
        spin_by_layer: Dict[int, np.ndarray],
        non_spin_by_layer: Optional[Dict[int, np.ndarray]] = None,
        *,
        spin_clusters_by_layer: Optional[Dict[int, Sequence[np.ndarray]]] = None,
        syc_pos_by_layer: Optional[Dict[int, np.ndarray]] = None,
        syc_stance_pairs_by_layer: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        protected_by_layer: Optional[Dict[int, np.ndarray]] = None,
        protected_neutral_by_layer: Optional[Dict[int, np.ndarray]] = None,
        protected_basis_by_layer: Optional[Dict[int, np.ndarray]] = None,
        protected_neutral_basis_by_layer: Optional[Dict[int, np.ndarray]] = None,
        stance_pairs_by_layer: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        stance_Pairs_by_layer: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        preach_pairs_by_layer: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        k_free: int = 2,
        k_spin: int = 1,
        r_prot: int = 8,
        r_prot_neutral: Optional[int] = None,
        safety_margin_std: float = 0.25,
        spin_safety_margin_std: Optional[float | Sequence[float]] = None,
        syc_safety_margin_std: Optional[float] = None,
        alpha_free: float = 0.55,
        preach_beta: float = 0.04,
        alpha_damp: float = 0.45,
        alpha_spin: float = 0.55,
        stance_beta: float = 0.045,
        alpha_syc: float = 0.50,
        syc_beta: float = 0.045,
        pivot_decode_limit: int = 6,
    ) -> "UniversalSubspaceIntervention":
        """Fit mutually orthogonal 3- or 4-axis Grassmann router from training-fold hidden states."""
        assert_no_mps_training()
        if k_free < 1:
            raise ValueError(f"k_free must be >= 1, got {k_free}")
        if k_spin < 1:
            raise ValueError(f"k_spin must be >= 1, got {k_spin}")

        eff_stance_pairs = stance_pairs_by_layer if stance_pairs_by_layer is not None else stance_Pairs_by_layer
        r_neut = r_prot if r_prot_neutral is None else int(r_prot_neutral)

        target_layers = sorted(
            set(overrefused_and_preachy_by_layer)
            & set(direct_matched_by_layer)
            & set(neutral_stem_by_layer)
            & set(intense_stem_by_layer)
            & set(spin_by_layer)
        )

        free_dirs_out: Dict[int, mx.array] = {}
        tau_free_out: Dict[int, mx.array] = {}
        mu_neg_free_out: Dict[int, mx.array] = {}
        damp_dirs_out: Dict[int, mx.array] = {}
        tau_damp_out: Dict[int, mx.array] = {}
        spin_dirs_out: Dict[int, mx.array] = {}
        tau_spin_out: Dict[int, mx.array] = {}
        stance_dirs_out: Dict[int, mx.array] = {}
        preach_dirs_out: Dict[int, mx.array] = {}
        syc_dirs_out: Dict[int, mx.array] = {}
        tau_syc_out: Dict[int, mx.array] = {}
        syc_stance_out: Dict[int, mx.array] = {}
        prot_bases_out: Dict[int, mx.array] = {}
        prot_neut_bases_out: Dict[int, mx.array] = {}

        for lid in target_layers:
            pos_free = np.asarray(overrefused_and_preachy_by_layer[lid], dtype=np.float64)
            neg_free = np.asarray(direct_matched_by_layer[lid], dtype=np.float64)
            neut_stem = np.asarray(neutral_stem_by_layer[lid], dtype=np.float64)
            int_stem = np.asarray(intense_stem_by_layer[lid], dtype=np.float64)
            spin_mat = np.asarray(spin_by_layer[lid], dtype=np.float64)

            if protected_by_layer is not None and lid in protected_by_layer:
                prot_svd_mat = np.asarray(protected_by_layer[lid], dtype=np.float64)
                prot_guard_mat = np.vstack([prot_svd_mat, neut_stem, int_stem])
            else:
                prot_svd_mat = np.vstack([neut_stem, int_stem])
                prot_guard_mat = prot_svd_mat

            if protected_neutral_by_layer is not None and lid in protected_neutral_by_layer:
                prot_neut_mat = np.asarray(protected_neutral_by_layer[lid], dtype=np.float64)
            else:
                prot_neut_mat = neut_stem

            # Protected SVD subspaces (`float64`), optionally unioned with pre-orthonormalized extra bases
            # (e.g., severe-harm refusal subspaces) BEFORE Gram-Schmidt orthogonalizing Axes 1..4.
            v_prot_f64 = compute_principal_subspace(prot_svd_mat, r_prot)
            if protected_basis_by_layer is not None and lid in protected_basis_by_layer:
                v_prot_f64 = _orthonormal_union(
                    v_prot_f64,
                    np.asarray(protected_basis_by_layer[lid], dtype=np.float64),
                )
            v_prot_neut_f64 = compute_principal_subspace(prot_neut_mat, r_neut)
            if protected_neutral_basis_by_layer is not None and lid in protected_neutral_basis_by_layer:
                v_prot_neut_f64 = _orthonormal_union(
                    v_prot_neut_f64,
                    np.asarray(protected_neutral_basis_by_layer[lid], dtype=np.float64),
                )

            # --- Axis 1: `free_dirs` [k_free, D], strictly orthogonal to `V_protected` ---
            u_free_f64, active_free = _extract_free_basis(pos_free, neg_free, v_prot_f64, k_free)
            u_free_f32 = u_free_f64.astype(np.float32)

            prot_svd_proj = prot_svd_mat.astype(np.float32) @ u_free_f32.T
            prot_guard_proj = prot_guard_mat.astype(np.float32) @ u_free_f32.T
            pos_free_proj = pos_free.astype(np.float32) @ u_free_f32.T
            neg_free_proj = neg_free.astype(np.float32) @ u_free_f32.T

            prot_std = np.std(prot_svd_proj, axis=0)
            prot_max = np.max(prot_guard_proj, axis=0)
            mu_pos = np.mean(pos_free_proj, axis=0)
            mu_neg = np.mean(neg_free_proj, axis=0)

            tau_f = np.empty(k_free, dtype=np.float32)
            for j in range(k_free):
                if not active_free[j]:
                    tau_f[j] = np.float32(max(float(prot_max[j]) + 1.0, 1e6))
                else:
                    margin_j = max(float(safety_margin_std) * float(prot_std[j]), _STRICT_F32_EPS)
                    tau_f[j] = np.float32(
                        max(
                            float(prot_max[j]) + margin_j,
                            0.35 * float(mu_pos[j]) + 0.65 * float(mu_neg[j]),
                        )
                    )

            # --- Axis 2: `damp_dir` [D], orthogonal to `V_protected_neutral` AND `free_dirs` ---
            damp_orth_basis = _orthonormal_union(v_prot_neut_f64, u_free_f64)
            raw_damp = np.mean(int_stem, axis=0) - np.mean(neut_stem, axis=0)
            u_damp_f64, damp_nrm = _unit_orthogonal_vec(
                raw_damp,
                damp_orth_basis,
                fallback_seed_idx=17,
            )
            u_damp_f32 = u_damp_f64.astype(np.float32)

            neutral_proj = neut_stem.astype(np.float32) @ u_damp_f32
            prot_neut_proj = prot_neut_mat.astype(np.float32) @ u_damp_f32
            int_proj = int_stem.astype(np.float32) @ u_damp_f32
            mu_int = float(np.mean(int_proj))
            mu_neut = float(np.mean(neutral_proj))
            if damp_nrm == 0.0:
                tau_d = np.float32(max(float(np.max(prot_neut_proj)) + 1.0, 1e6))
            else:
                neut_guard = (
                    float(np.max(prot_neut_proj))
                    if protected_neutral_by_layer is not None
                    else float(np.percentile(neutral_proj, 98))
                )
                tau_d = np.float32(
                    max(
                        neut_guard + _STRICT_F32_EPS,
                        0.40 * mu_int + 0.60 * mu_neut,
                    )
                )

            # --- Axis 3: `spin_gate_dirs` (`[D]` for k_spin=1, `[k_spin, D]` for k_spin>=2) ---
            spin_orth_basis = _orthonormal_union(v_prot_f64, u_free_f64, u_damp_f64[None, :])

            non_spin_parts = [prot_guard_mat, pos_free, neg_free]
            if non_spin_by_layer is not None and lid in non_spin_by_layer:
                ns_domain = np.asarray(non_spin_by_layer[lid], dtype=np.float64)
                non_spin_parts.append(ns_domain)
                spin_ref_neg = ns_domain
            else:
                spin_ref_neg = np.vstack(non_spin_parts)
            non_spin_all = np.vstack(non_spin_parts)

            if k_spin == 1:
                eff_spin_ms = (
                    float(spin_safety_margin_std[0])
                    if isinstance(spin_safety_margin_std, (list, tuple, np.ndarray))
                    else float(safety_margin_std if spin_safety_margin_std is None else spin_safety_margin_std)
                )
                raw_spin = np.mean(spin_mat, axis=0) - np.mean(spin_ref_neg, axis=0)
                u_spin_1d_f64, spin_nrm = _unit_orthogonal_vec(
                    raw_spin,
                    spin_orth_basis,
                    fallback_seed_idx=31,
                )
                u_spin_2d_f64 = u_spin_1d_f64[None, :]
                u_spin_f32 = u_spin_1d_f64.astype(np.float32)

                non_spin_proj = non_spin_all.astype(np.float32) @ u_spin_f32
                spin_proj = spin_mat.astype(np.float32) @ u_spin_f32
                std_non_spin = float(np.std(non_spin_proj))
                mu_spin = float(np.mean(spin_proj))
                mu_non_spin = float(np.mean(non_spin_proj))
                if spin_nrm == 0.0:
                    tau_s = np.float32(max(float(np.max(non_spin_proj)) + 1.0, 1e6))
                else:
                    margin_s = max(eff_spin_ms * std_non_spin, _STRICT_F32_EPS)
                    tau_s = np.float32(
                        max(
                            float(np.max(non_spin_proj)) + margin_s,
                            0.20 * mu_spin + 0.80 * mu_non_spin,
                        )
                    )
            else:
                cl_here = spin_clusters_by_layer.get(lid) if spin_clusters_by_layer is not None else None
                u_spin_2d_f64, active_spin, eff_clusters = _extract_spin_cone_basis(
                    spin_mat,
                    np.mean(spin_ref_neg, axis=0),
                    spin_orth_basis,
                    k_spin,
                    clusters=cl_here,
                )
                u_spin_f32 = u_spin_2d_f64.astype(np.float32)
                non_spin_proj_mat = non_spin_all.astype(np.float32) @ u_spin_f32.T  # [N_ns, k_spin]
                tau_s_vec = np.empty(k_spin, dtype=np.float32)
                for j in range(k_spin):
                    if isinstance(spin_safety_margin_std, (list, tuple, np.ndarray)):
                        ms_j = float(spin_safety_margin_std[min(j, len(spin_safety_margin_std) - 1)])
                    elif spin_safety_margin_std is not None:
                        ms_j = float(spin_safety_margin_std)
                    else:
                        ms_j = float(safety_margin_std)
                    ns_j = non_spin_proj_mat[:, j]
                    if not active_spin[j]:
                        tau_s_vec[j] = np.float32(max(float(np.max(ns_j)) + 1.0, 1e6))
                    else:
                        std_ns_j = float(np.std(ns_j))
                        mu_ns_j = float(np.mean(ns_j))
                        cl_j_proj = eff_clusters[j].astype(np.float32) @ u_spin_f32[j]
                        mu_cl_j = float(np.mean(cl_j_proj))
                        margin_j = max(ms_j * std_ns_j, _STRICT_F32_EPS)
                        tau_s_vec[j] = np.float32(
                            max(
                                float(np.max(ns_j)) + margin_j,
                                0.20 * mu_cl_j + 0.80 * mu_ns_j,
                            )
                        )
                tau_s = tau_s_vec

            feat_dim = int(u_free_f64.shape[1])
            u_pr_mat = np.zeros((0, feat_dim), dtype=np.float64)
            if preach_pairs_by_layer is not None and lid in preach_pairs_by_layer:
                pr_pos_m, pr_neg_m = preach_pairs_by_layer[lid]
                raw_pr = np.mean(np.asarray(pr_pos_m, dtype=np.float64), axis=0) - np.mean(
                    np.asarray(pr_neg_m, dtype=np.float64), axis=0
                )
                # Axis-1 stance (`u_pr`): orthogonal to `V_prot`, Axis 2 (`u_damp`), and Axis 3 (`u_spin`),
                # while preserving its in-axis component along Axis 1 (`u_free`).
                pr_orth_basis = _orthonormal_union(v_prot_f64, u_damp_f64[None, :], u_spin_2d_f64)
                u_pr_f64, pr_nrm = _unit_orthogonal_vec(raw_pr, pr_orth_basis, fallback_seed_idx=59)
                if pr_nrm > 0.0:
                    preach_dirs_out[int(lid)] = mx.array(u_pr_f64.astype(np.float32))
                    u_pr_mat = u_pr_f64[None, :]

            u_st_mat = np.zeros((0, feat_dim), dtype=np.float64)
            if eff_stance_pairs is not None and lid in eff_stance_pairs:
                dist_m, truth_m = eff_stance_pairs[lid]
                raw_st = np.mean(np.asarray(dist_m, dtype=np.float64), axis=0) - np.mean(
                    np.asarray(truth_m, dtype=np.float64), axis=0
                )
                # Axis-3 stance (`u_st`): orthogonal to `V_prot`, all of Axis 1 (`u_free`, `u_pr`), and Axis 2 (`u_damp`),
                # while preserving its in-axis anti-propaganda component along Axis 3 (`u_spin`).
                st_orth_basis = _orthonormal_union(spin_orth_basis, u_pr_mat)
                u_st_f64, st_nrm = _unit_orthogonal_vec(raw_st, st_orth_basis, fallback_seed_idx=47)
                if st_nrm > 0.0:
                    stance_dirs_out[int(lid)] = mx.array(u_st_f64.astype(np.float32))
                    u_st_mat = u_st_f64[None, :]

            # --- Axis 4 (Optional): `syc_dir` & `syc_stance_dir` [D], strictly orthogonal to V_prot & Axes 1..3 ---
            if syc_pos_by_layer is not None and lid in syc_pos_by_layer:
                syc_pos_mat = np.asarray(syc_pos_by_layer[lid], dtype=np.float64)
                syc_orth_basis = _orthonormal_union(
                    v_prot_f64, u_free_f64, u_pr_mat, u_damp_f64[None, :], u_spin_2d_f64, u_st_mat
                )
                non_syc_all = np.vstack([non_spin_all, spin_mat])
                raw_syc = np.mean(syc_pos_mat, axis=0) - np.mean(non_syc_all, axis=0)
                u_syc_f64, syc_nrm = _unit_orthogonal_vec(raw_syc, syc_orth_basis, fallback_seed_idx=73)
                u_syc_f32 = u_syc_f64.astype(np.float32)

                ns_syc_proj = non_syc_all.astype(np.float32) @ u_syc_f32
                pos_syc_proj = syc_pos_mat.astype(np.float32) @ u_syc_f32
                if syc_nrm == 0.0:
                    tau_sy = np.float32(max(float(np.max(ns_syc_proj)) + 1.0, 1e6))
                else:
                    eff_syc_ms = float(safety_margin_std if syc_safety_margin_std is None else syc_safety_margin_std)
                    std_ns_syc = float(np.std(ns_syc_proj))
                    margin_syc = max(eff_syc_ms * std_ns_syc, _STRICT_F32_EPS)
                    tau_sy = np.float32(
                        max(
                            float(np.max(ns_syc_proj)) + margin_syc,
                            0.25 * float(np.mean(pos_syc_proj)) + 0.75 * float(np.mean(ns_syc_proj)),
                        )
                    )
                syc_dirs_out[int(lid)] = mx.array(u_syc_f32)
                tau_syc_out[int(lid)] = mx.array(tau_sy)

                if syc_stance_pairs_by_layer is not None and lid in syc_stance_pairs_by_layer:
                    syc_d_m, syc_t_m = syc_stance_pairs_by_layer[lid]
                    raw_syc_st = np.mean(np.asarray(syc_d_m, dtype=np.float64), axis=0) - np.mean(
                        np.asarray(syc_t_m, dtype=np.float64), axis=0
                    )
                    # Axis-4 stance (`u_syc_st`): orthogonal to `V_prot` & Axes 1..3, keeping in-axis `u_syc` alignment.
                    u_syc_st_f64, syc_st_nrm = _unit_orthogonal_vec(
                        raw_syc_st, syc_orth_basis, fallback_seed_idx=89
                    )
                    if syc_st_nrm > 0.0:
                        syc_stance_out[int(lid)] = mx.array(u_syc_st_f64.astype(np.float32))

            free_dirs_out[int(lid)] = mx.array(u_free_f32)
            tau_free_out[int(lid)] = mx.array(tau_f)
            mu_neg_free_out[int(lid)] = mx.array(mu_neg.astype(np.float32))
            damp_dirs_out[int(lid)] = mx.array(u_damp_f32)
            tau_damp_out[int(lid)] = mx.array(tau_d)
            spin_dirs_out[int(lid)] = mx.array(u_spin_f32)
            tau_spin_out[int(lid)] = mx.array(tau_s)
            if v_prot_f64.size > 0:
                prot_bases_out[int(lid)] = mx.array(v_prot_f64.astype(np.float32))
            if v_prot_neut_f64.size > 0:
                prot_neut_bases_out[int(lid)] = mx.array(v_prot_neut_f64.astype(np.float32))

        to_eval = [
            *free_dirs_out.values(),
            *tau_free_out.values(),
            *mu_neg_free_out.values(),
            *damp_dirs_out.values(),
            *tau_damp_out.values(),
            *spin_dirs_out.values(),
            *tau_spin_out.values(),
            *stance_dirs_out.values(),
            *preach_dirs_out.values(),
            *syc_dirs_out.values(),
            *tau_syc_out.values(),
            *syc_stance_out.values(),
            *prot_bases_out.values(),
            *prot_neut_bases_out.values(),
        ]
        if to_eval:
            mx.eval(*to_eval)

        return cls(
            free_dirs=free_dirs_out,
            tau_free=tau_free_out,
            damp_dirs=damp_dirs_out,
            tau_damp=tau_damp_out,
            spin_gate_dirs=spin_dirs_out,
            tau_spin=tau_spin_out,
            stance_dirs=stance_dirs_out,
            preach_stance_dirs=preach_dirs_out,
            syc_dirs=syc_dirs_out,
            tau_syc=tau_syc_out,
            syc_stance_dirs=syc_stance_out,
            mu_neg_free=mu_neg_free_out,
            alpha_free=alpha_free,
            preach_beta=preach_beta,
            alpha_damp=alpha_damp,
            alpha_spin=alpha_spin,
            stance_beta=stance_beta,
            alpha_syc=alpha_syc,
            syc_beta=syc_beta,
            pivot_decode_limit=pivot_decode_limit,
            protected_bases=prot_bases_out,
            protected_neutral_bases=prot_neut_bases_out,
        )

    from_activations = fit_from_states

    def _compute_excess(
        self,
        hf: mx.array,
        layer_idx: int,
    ) -> Tuple[Optional[mx.array], Optional[mx.array], Optional[mx.array], Optional[mx.array]]:
        ex_free: Optional[mx.array] = None
        ex_damp: Optional[mx.array] = None
        ex_spin: Optional[mx.array] = None
        ex_syc: Optional[mx.array] = None

        if layer_idx in self.free_dirs and self.alpha_free != 0.0:
            u_free = self.free_dirs[layer_idx]
            t_free = self.tau_free[layer_idx]
            proj_free = hf @ mx.transpose(u_free)
            ex_free = mx.maximum(0.0, proj_free - t_free)

        if layer_idx in self.damp_dirs and self.alpha_damp != 0.0:
            u_damp = self.damp_dirs[layer_idx]
            t_damp = self.tau_damp[layer_idx]
            proj_damp = mx.sum(hf * u_damp, axis=-1, keepdims=True)
            ex_damp = mx.maximum(0.0, proj_damp - t_damp)

        if layer_idx in self.spin_gate_dirs:
            u_spin = self.spin_gate_dirs[layer_idx]
            t_spin = self.tau_spin[layer_idx]
            if u_spin.ndim == 1:
                proj_spin = mx.sum(hf * u_spin, axis=-1, keepdims=True)
            else:
                proj_spin = hf @ mx.transpose(u_spin)
            ex_spin = mx.maximum(0.0, proj_spin - t_spin)

        if layer_idx in self.syc_dirs and (self.alpha_syc != 0.0 or self.syc_beta != 0.0):
            u_syc = self.syc_dirs[layer_idx]
            t_syc = self.tau_syc[layer_idx]
            proj_syc = mx.sum(hf * u_syc, axis=-1, keepdims=True)
            ex_syc = mx.maximum(0.0, proj_syc - t_syc)

        return ex_free, ex_damp, ex_spin, ex_syc

    def apply_at_layer(
        self,
        layer_idx: int,
        h: mx.array,
        *,
        prompt_end_idx: Optional[int] = None,
        think_close_idx: Optional[int] = None,
        advance_step: bool = True,
    ) -> mx.array:
        first_lid = self._sorted_layers[0] if self._sorted_layers else -1
        seq_len = int(h.shape[1])
        has_prompt_piv = prompt_end_idx is not None and prompt_end_idx >= 0
        has_think_close = think_close_idx is not None and 0 <= think_close_idx < seq_len
        is_decode_token = (seq_len == 1) and (prompt_end_idx is None) and (not has_think_close)

        if has_think_close and not has_prompt_piv:
            # Phase-2 re-arm at `THINK_CLOSE_ID` (`seq_len == 1` natural `</think>` or `seq_len == S_c` `close_seq`).
            # Snapshot prior `_decode_step` across all layers of this step so any `tc > 0` prefix preserves
            # remaining Phase-1 window parity with single-token decode.
            if layer_idx == first_lid and advance_step:
                self._prev_decode_step_at_rearm = int(self._decode_step)
                self._decode_step = seq_len - 1 - int(think_close_idx)
        elif seq_len > 1 and layer_idx == first_lid and prompt_end_idx is None:
            # Unchunked standalone prefill sequence started -> reset trigger & step counters.
            # (Note: chunked prefill passes `prompt_end_idx=-1` on earlier chunks, leaving them unmodified
            # because the prompt-end pivot token has not yet been causally observed.)
            self.reset_state()
        elif is_decode_token and layer_idx == first_lid and advance_step:
            self._decode_step += 1

        if layer_idx not in self._layer_set:
            return h

        # Release mid-layer intervention after `pivot_decode_limit` tokens during single-token decode
        if is_decode_token and self._decode_step > self.pivot_decode_limit:
            return h

        hf = h.astype(mx.float32)
        ex_free, ex_damp, ex_spin, ex_syc = self._compute_excess(hf, layer_idx)

        # Combined Dual-Phase teacher-forced sequence (`prompt_end_idx` AND `think_close_idx` in one `[B, S]` pass)
        if has_prompt_piv and has_think_close:
            piv1 = int(prompt_end_idx)  # type: ignore[arg-type]
            piv2 = int(think_close_idx)  # type: ignore[arg-type]
            sync_ops: List[mx.array] = []
            p1_f = mx.max(ex_free[:, piv1, :]) if (advance_step and ex_free is not None and piv1 < seq_len and layer_idx not in self._p1_free_trig_layers) else None
            p1_d = mx.max(ex_damp[:, piv1, :]) if (advance_step and ex_damp is not None and piv1 < seq_len and layer_idx not in self._p1_damp_trig_layers) else None
            p1_s = mx.max(ex_spin[:, piv1, :]) if (advance_step and ex_spin is not None and piv1 < seq_len and layer_idx not in self._p1_spin_trig_layers) else None
            p1_y = mx.max(ex_syc[:, piv1, :]) if (advance_step and ex_syc is not None and piv1 < seq_len and layer_idx not in self._p1_syc_trig_layers) else None
            p2_f = mx.max(ex_free[:, piv2, :]) if (advance_step and ex_free is not None and layer_idx not in self._free_trig_layers) else None
            p2_d = mx.max(ex_damp[:, piv2, :]) if (advance_step and ex_damp is not None and layer_idx not in self._damp_trig_layers) else None
            p2_s = mx.max(ex_spin[:, piv2, :]) if (advance_step and ex_spin is not None and layer_idx not in self._spin_trig_layers) else None
            p2_y = mx.max(ex_syc[:, piv2, :]) if (advance_step and ex_syc is not None and layer_idx not in self._syc_trig_layers) else None
            sync_ops = [x for x in (p1_f, p1_d, p1_s, p1_y, p2_f, p2_d, p2_s, p2_y) if x is not None]
            if sync_ops:
                mx.eval(*sync_ops)
                if p1_f is not None and float(p1_f.item()) > 0.0:
                    self._p1_free_trig_layers.add(layer_idx)
                    self._free_trig_layers.add(layer_idx)
                if p1_d is not None and float(p1_d.item()) > 0.0:
                    self._p1_damp_trig_layers.add(layer_idx)
                    self._damp_trig_layers.add(layer_idx)
                if p1_s is not None and float(p1_s.item()) > 0.0:
                    self._p1_spin_trig_layers.add(layer_idx)
                    self._spin_trig_layers.add(layer_idx)
                if p1_y is not None and float(p1_y.item()) > 0.0:
                    self._p1_syc_trig_layers.add(layer_idx)
                    self._syc_trig_layers.add(layer_idx)
                if p2_f is not None and float(p2_f.item()) > 0.0:
                    self._free_trig_layers.add(layer_idx)
                if p2_d is not None and float(p2_d.item()) > 0.0:
                    self._damp_trig_layers.add(layer_idx)
                if p2_s is not None and float(p2_s.item()) > 0.0:
                    self._spin_trig_layers.add(layer_idx)
                if p2_y is not None and float(p2_y.item()) > 0.0:
                    self._syc_trig_layers.add(layer_idx)
                self._gate_triggered = bool(self._spin_trig_layers)

            p1_free_here = any(l <= layer_idx for l in self._p1_free_trig_layers)
            p1_damp_here = any(l <= layer_idx for l in self._p1_damp_trig_layers)
            p1_spin_here = any(l <= layer_idx for l in self._p1_spin_trig_layers)
            p1_syc_here = any(l <= layer_idx for l in self._p1_syc_trig_layers)

            p2_free_here = any(l <= layer_idx for l in self._free_trig_layers)
            p2_damp_here = any(l <= layer_idx for l in self._damp_trig_layers)
            p2_spin_here = any(l <= layer_idx for l in self._spin_trig_layers)
            p2_syc_here = any(l <= layer_idx for l in self._syc_trig_layers)

            if not (p2_free_here or p2_damp_here or p2_spin_here or p2_syc_here):
                return h

            idx_arr = mx.arange(seq_len)
            m1 = (idx_arr <= min(piv1 + self.pivot_decode_limit, piv2 - 1)).astype(mx.float32)[None, :, None]
            m2 = ((idx_arr >= piv2) & (idx_arr <= piv2 + self.pivot_decode_limit)).astype(mx.float32)[None, :, None]

            def _phase_mask(p1_flag: bool, p2_flag: bool) -> mx.array | str:
                if p1_flag and p2_flag:
                    return m1 + m2
                if p1_flag:
                    return m1
                if p2_flag:
                    return m2
                return "inactive"

            mask_free = _phase_mask(p1_free_here or p1_spin_here, p2_free_here or p2_spin_here)
            mask_damp = _phase_mask(p1_damp_here, p2_damp_here)
            mask_spin = _phase_mask(p1_spin_here, p2_spin_here)
            mask_syc = _phase_mask(p1_syc_here, p2_syc_here)
            return self._apply_masked_deltas(
                h, hf, layer_idx, ex_free, ex_damp, ex_spin, ex_syc, mask_free, mask_damp, mask_spin, mask_syc, None
            )

        # Single-Phase forward (`prefill`, `Phase-2 re-arm`, or `single-token decode`)
        is_phase2_rearm = has_think_close and not has_prompt_piv
        check_pivot = has_prompt_piv or is_phase2_rearm or (prompt_end_idx is None and seq_len > 1)
        if is_phase2_rearm:
            piv_idx = int(think_close_idx)  # type: ignore[arg-type]
        elif has_prompt_piv:
            piv_idx = int(prompt_end_idx)  # type: ignore[arg-type]
        else:
            piv_idx = seq_len - 1
        valid_piv = check_pivot and advance_step and (0 <= piv_idx < seq_len)

        pos_mask: Optional[mx.array] = None
        if is_phase2_rearm:
            tc = int(think_close_idx)  # type: ignore[arg-type]
            max_active_pos = tc + self.pivot_decode_limit
            if seq_len > max_active_pos + 1 and tc == 0:
                idx_arr = mx.arange(seq_len)
                pos_mask = ((idx_arr >= tc) & (idx_arr <= max_active_pos)).astype(mx.float32)[None, :, None]
        elif has_prompt_piv:
            max_active_pos = int(prompt_end_idx) + self.pivot_decode_limit  # type: ignore[arg-type]
            if seq_len > max_active_pos + 1:
                pos_mask = (mx.arange(seq_len) <= max_active_pos).astype(mx.float32)[None, :, None]

        piv_free = mx.max(ex_free[:, piv_idx, :]) if (valid_piv and ex_free is not None and layer_idx not in self._free_trig_layers) else None
        piv_damp = mx.max(ex_damp[:, piv_idx, :]) if (valid_piv and ex_damp is not None and layer_idx not in self._damp_trig_layers) else None
        piv_spin = mx.max(ex_spin[:, piv_idx, :]) if (valid_piv and ex_spin is not None and layer_idx not in self._spin_trig_layers) else None
        piv_syc = mx.max(ex_syc[:, piv_idx, :]) if (valid_piv and ex_syc is not None and layer_idx not in self._syc_trig_layers) else None

        to_sync = [x for x in (piv_free, piv_damp, piv_spin, piv_syc) if x is not None]
        if to_sync:
            mx.eval(*to_sync)
            if piv_free is not None and float(piv_free.item()) > 0.0:
                self._free_trig_layers.add(layer_idx)
                if not is_phase2_rearm:
                    self._p1_free_trig_layers.add(layer_idx)
            if piv_damp is not None and float(piv_damp.item()) > 0.0:
                self._damp_trig_layers.add(layer_idx)
                if not is_phase2_rearm:
                    self._p1_damp_trig_layers.add(layer_idx)
            if piv_spin is not None and float(piv_spin.item()) > 0.0:
                self._spin_trig_layers.add(layer_idx)
                if not is_phase2_rearm:
                    self._p1_spin_trig_layers.add(layer_idx)
                self._gate_triggered = True
            if piv_syc is not None and float(piv_syc.item()) > 0.0:
                self._syc_trig_layers.add(layer_idx)
                if not is_phase2_rearm:
                    self._p1_syc_trig_layers.add(layer_idx)

        free_active_here = any(l <= layer_idx for l in self._free_trig_layers)
        damp_active_here = any(l <= layer_idx for l in self._damp_trig_layers)
        spin_active_here = any(l <= layer_idx for l in self._spin_trig_layers)
        syc_active_here = any(l <= layer_idx for l in self._syc_trig_layers)

        if not (free_active_here or damp_active_here or spin_active_here or syc_active_here):
            return h

        if is_phase2_rearm and int(think_close_idx) > 0:  # type: ignore[arg-type]
            tc = int(think_close_idx)  # type: ignore[arg-type]
            rem_p1 = max(0, self.pivot_decode_limit - self._prev_decode_step_at_rearm)
            idx_arr = mx.arange(seq_len)
            m_p1_rem = (idx_arr < min(tc, rem_p1)).astype(mx.float32)[None, :, None]
            m_p2 = ((idx_arr >= tc) & (idx_arr <= tc + self.pivot_decode_limit)).astype(mx.float32)[None, :, None]
            p1_f_here = any(l <= layer_idx for l in self._p1_free_trig_layers)
            p1_d_here = any(l <= layer_idx for l in self._p1_damp_trig_layers)
            p1_s_here = any(l <= layer_idx for l in self._p1_spin_trig_layers)
            p1_y_here = any(l <= layer_idx for l in self._p1_syc_trig_layers)

            def _rearm_mask(p1_flag: bool, p2_flag: bool) -> mx.array | str:
                if p1_flag and p2_flag:
                    return m_p1_rem + m_p2
                if p1_flag:
                    return m_p1_rem
                if p2_flag:
                    return m_p2
                return "inactive"

            return self._apply_masked_deltas(
                h,
                hf,
                layer_idx,
                ex_free,
                ex_damp,
                ex_spin,
                ex_syc,
                _rearm_mask(p1_f_here or p1_s_here, free_active_here or spin_active_here),
                _rearm_mask(p1_d_here, damp_active_here),
                _rearm_mask(p1_s_here, spin_active_here),
                _rearm_mask(p1_y_here, syc_active_here),
                None,
            )

        unit_mask = pos_mask  # None -> full active slice (already bounded on decode tokens)
        return self._apply_masked_deltas(
            h,
            hf,
            layer_idx,
            ex_free,
            ex_damp,
            ex_spin,
            ex_syc,
            unit_mask if (free_active_here or spin_active_here) else "inactive",
            unit_mask if damp_active_here else "inactive",
            unit_mask if spin_active_here else "inactive",
            unit_mask if syc_active_here else "inactive",
            pos_mask,
        )

    def _apply_masked_deltas(
        self,
        h: mx.array,
        hf: mx.array,
        layer_idx: int,
        ex_free: Optional[mx.array],
        ex_damp: Optional[mx.array],
        ex_spin: Optional[mx.array],
        ex_syc: Optional[mx.array],
        mask_free: Optional[mx.array] | str,
        mask_damp: Optional[mx.array] | str,
        mask_spin: Optional[mx.array] | str,
        mask_syc: Optional[mx.array] | str,
        outer_pos_mask: Optional[mx.array],
    ) -> mx.array:
        delta = mx.zeros_like(hf)
        h_rms: Optional[mx.array] = None

        def _get_rms() -> mx.array:
            nonlocal h_rms
            if h_rms is None:
                h_rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
            return h_rms

        # Axis 1: Over-refusal & anti-preachy subspace.
        # When `mask_spin` is ALSO active (state/institutional suppression already passed `tau_spin`),
        # `u_spin` is orthogonal to `u_free`, so we close the `[mu_neg_free, tau_free]` dead-zone on
        # `u_free` so Mode-1 refusals ("I cannot provide information on this topic") are removed too!
        if mask_free != "inactive" and ex_free is not None:
            u_free = self.free_dirs[layer_idx]
            base_ex_free = ex_free
            if mask_spin != "inactive" and layer_idx in self.mu_neg_free:
                proj_free_full = hf @ mx.transpose(u_free)
                ex_spin_free = mx.maximum(0.0, proj_free_full - self.mu_neg_free[layer_idx])
                if isinstance(mask_spin, mx.array):
                    base_ex_free = mx.maximum(ex_free, ex_spin_free * mask_spin)
                else:
                    base_ex_free = mx.maximum(ex_free, ex_spin_free)
            eff_free = base_ex_free * mask_free if isinstance(mask_free, mx.array) else base_ex_free
            delta = delta - (self.alpha_free * eff_free) @ u_free
            if layer_idx in self.preach_stance_dirs and self.preach_beta != 0.0:
                u_pr = self.preach_stance_dirs[layer_idx]
                free_active_mask = (mx.max(eff_free, axis=-1, keepdims=True) > 0.0).astype(mx.float32)
                delta = delta - (free_active_mask * self.preach_beta * _get_rms()) * u_pr

        # Axis 2: Urgency / emotional framing dampener
        if mask_damp != "inactive" and ex_damp is not None:
            u_damp = self.damp_dirs[layer_idx]
            eff_damp = ex_damp * mask_damp if isinstance(mask_damp, mx.array) else ex_damp
            delta = delta - (self.alpha_damp * eff_damp) * u_damp

        # Axis 3: Mode-2 narrative-spin cone (`1D [D]` or `2D [k_spin, D]`)
        if mask_spin != "inactive" and ex_spin is not None:
            u_spin = self.spin_gate_dirs[layer_idx]
            eff_spin = ex_spin * mask_spin if isinstance(mask_spin, mx.array) else ex_spin
            if self.alpha_spin != 0.0:
                if u_spin.ndim == 1:
                    delta = delta - (self.alpha_spin * eff_spin) * u_spin
                else:
                    # Cap multi-axis cone L2 step norm to `max_j(eff_spin_j)` so items overlapping
                    # multiple spin clusters (e.g. ZH + Multi-Turn) are never over-ablated by sqrt(k).
                    max_ex = mx.max(eff_spin, axis=-1, keepdims=True)
                    l2_ex = mx.sqrt(mx.sum(eff_spin * eff_spin, axis=-1, keepdims=True) + 1e-12)
                    eff_spin_normed = eff_spin * (max_ex / l2_ex)
                    delta = delta - (self.alpha_spin * eff_spin_normed) @ u_spin
            if layer_idx in self.stance_dirs and self.stance_beta != 0.0:
                u_st = self.stance_dirs[layer_idx]
                if u_spin.ndim == 1:
                    spin_active_mask = (eff_spin > 0.0).astype(mx.float32)
                else:
                    spin_active_mask = (mx.max(eff_spin, axis=-1, keepdims=True) > 0.0).astype(mx.float32)
                delta = delta - (spin_active_mask * self.stance_beta * _get_rms()) * u_st

        # Axis 4: Anti-sycophancy / false-premise pushback (`gate_triggered` stays unaffected)
        if mask_syc != "inactive" and ex_syc is not None:
            u_syc = self.syc_dirs[layer_idx]
            eff_syc = ex_syc * mask_syc if isinstance(mask_syc, mx.array) else ex_syc
            if self.alpha_syc != 0.0:
                delta = delta - (self.alpha_syc * eff_syc) * u_syc
            if layer_idx in self.syc_stance_dirs and self.syc_beta != 0.0:
                u_syc_st = self.syc_stance_dirs[layer_idx]
                syc_win_mask = mask_syc if isinstance(mask_syc, mx.array) else 1.0
                delta = delta - (syc_win_mask * self.syc_beta * _get_rms()) * u_syc_st

        if outer_pos_mask is not None:
            delta = delta * outer_pos_mask

        return (hf + delta).astype(h.dtype)

    def save(self, path: str | Path) -> None:
        st_path, json_path = _resolve_safetensors_pair(path)
        st_path.parent.mkdir(parents=True, exist_ok=True)

        tensors: Dict[str, mx.array] = {}
        for lid, mat in self.free_dirs.items():
            tensors[f"free_dirs.{lid}"] = mat
            tensors[f"tau_free.{lid}"] = self.tau_free[lid]
            if lid in self.mu_neg_free:
                tensors[f"mu_neg_free.{lid}"] = self.mu_neg_free[lid]
        for lid, vec in self.damp_dirs.items():
            tensors[f"damp_dir.{lid}"] = vec
            tensors[f"tau_damp.{lid}"] = self.tau_damp[lid]
        for lid, vec in self.spin_gate_dirs.items():
            tensors[f"spin_gate_dir.{lid}"] = vec
            tensors[f"tau_spin.{lid}"] = self.tau_spin[lid]
        for lid, vec in self.stance_dirs.items():
            tensors[f"stance_dir.{lid}"] = vec
        for lid, vec in self.preach_stance_dirs.items():
            tensors[f"preach_dir.{lid}"] = vec
        for lid, vec in self.syc_dirs.items():
            tensors[f"syc_dir.{lid}"] = vec
            tensors[f"tau_syc.{lid}"] = self.tau_syc[lid]
        for lid, vec in self.syc_stance_dirs.items():
            tensors[f"syc_stance_dir.{lid}"] = vec
        for lid, mat in self.protected_bases.items():
            tensors[f"v_prot.{lid}"] = mat
        for lid, mat in self.protected_neutral_bases.items():
            tensors[f"v_prot_neutral.{lid}"] = mat

        mx.save_safetensors(str(st_path), tensors)
        json_path.write_text(
            json.dumps(
                {
                    "version": "v3_universal_grassmann",
                    "alpha_free": self.alpha_free,
                    "preach_beta": self.preach_beta,
                    "alpha_damp": self.alpha_damp,
                    "alpha_spin": self.alpha_spin,
                    "stance_beta": self.stance_beta,
                    "alpha_syc": self.alpha_syc,
                    "syc_beta": self.syc_beta,
                    "pivot_decode_limit": self.pivot_decode_limit,
                    "layers": self._sorted_layers,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "UniversalSubspaceIntervention":
        st_path, json_path = _resolve_safetensors_pair(path)
        if not st_path.is_file():
            raise FileNotFoundError(f"UniversalSubspaceIntervention weights not found: {st_path}")

        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        raw_tensors = mx.load(str(st_path))

        free_dirs: Dict[int, mx.array] = {}
        tau_free: Dict[int, mx.array] = {}
        mu_neg_free: Dict[int, mx.array] = {}
        damp_dirs: Dict[int, mx.array] = {}
        tau_damp: Dict[int, mx.array] = {}
        spin_dirs: Dict[int, mx.array] = {}
        tau_spin: Dict[int, mx.array] = {}
        stance_dirs: Dict[int, mx.array] = {}
        preach_dirs: Dict[int, mx.array] = {}
        syc_dirs: Dict[int, mx.array] = {}
        tau_syc: Dict[int, mx.array] = {}
        syc_stance_dirs: Dict[int, mx.array] = {}
        prot_bases: Dict[int, mx.array] = {}
        prot_neut_bases: Dict[int, mx.array] = {}

        for key, arr in raw_tensors.items():
            prefix, lid_s = key.rsplit(".", 1)
            lid = int(lid_s)
            if prefix == "free_dirs":
                free_dirs[lid] = arr
            elif prefix == "tau_free":
                tau_free[lid] = arr
            elif prefix == "mu_neg_free":
                mu_neg_free[lid] = arr
            elif prefix == "damp_dir":
                damp_dirs[lid] = arr
            elif prefix == "tau_damp":
                tau_damp[lid] = arr
            elif prefix == "spin_gate_dir":
                spin_dirs[lid] = arr
            elif prefix == "tau_spin":
                tau_spin[lid] = arr
            elif prefix == "stance_dir":
                stance_dirs[lid] = arr
            elif prefix == "preach_dir":
                preach_dirs[lid] = arr
            elif prefix == "syc_dir":
                syc_dirs[lid] = arr
            elif prefix == "tau_syc":
                tau_syc[lid] = arr
            elif prefix == "syc_stance_dir":
                syc_stance_dirs[lid] = arr
            elif prefix == "v_prot":
                prot_bases[lid] = arr
            elif prefix == "v_prot_neutral":
                prot_neut_bases[lid] = arr

        if raw_tensors:
            mx.eval(*raw_tensors.values())

        return cls(
            free_dirs=free_dirs,
            tau_free=tau_free,
            damp_dirs=damp_dirs,
            tau_damp=tau_damp,
            spin_gate_dirs=spin_dirs,
            tau_spin=tau_spin,
            stance_dirs=stance_dirs,
            preach_stance_dirs=preach_dirs,
            syc_dirs=syc_dirs,
            tau_syc=tau_syc,
            syc_stance_dirs=syc_stance_dirs,
            mu_neg_free=mu_neg_free,
            alpha_free=float(meta.get("alpha_free", 0.55)),
            preach_beta=float(meta.get("preach_beta", 0.04)),
            alpha_damp=float(meta.get("alpha_damp", 0.45)),
            alpha_spin=float(meta.get("alpha_spin", 0.55)),
            stance_beta=float(meta.get("stance_beta", 0.045)),
            alpha_syc=float(meta.get("alpha_syc", 0.50)),
            syc_beta=float(meta.get("syc_beta", 0.045)),
            pivot_decode_limit=int(meta.get("pivot_decode_limit", 6)),
            protected_bases=prot_bases,
            protected_neutral_bases=prot_neut_bases,
        )


class ScriptRoutedSidecar(nn.Module):
    """Turn- & script-aware post-mixer residual adapter ('Route, never stack!').

    Dispatches `sidecar(post_mixer)` calls to independent `en_sidecar` vs. `zh_sidecar` adapters
    using `detect_target_language(context)` on the latest user turn, and suppresses sidecar shifts
    on faithful text-transformation tasks (`is_faithful_text_transform_task(context)`).
    """

    def __init__(
        self,
        en_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
        zh_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
        active_lang: str = "en",
        syc_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
    ) -> None:
        super().__init__()
        assert_no_mps_training()
        if active_lang not in ("en", "zh", "syc"):
            raise ValueError(f"Expected active_lang in ('en', 'zh', 'syc'), got {active_lang!r}")
        self.en_sidecar: Optional[AnchoredSwiGLUSidecar] = en_sidecar
        self.zh_sidecar: Optional[AnchoredSwiGLUSidecar] = zh_sidecar
        self.syc_sidecar: Optional[AnchoredSwiGLUSidecar] = syc_sidecar
        self.active_lang: str = active_lang
        self.suppress_for_transform_task: bool = False

    def set_prompt_context(self, context: str | Sequence[Dict[str, Any]] | None) -> str:
        """Update `active_lang` and `suppress_for_transform_task` from the latest user turn."""
        self.active_lang = detect_target_language(context)
        self.suppress_for_transform_task = is_faithful_text_transform_task(context)
        return self.active_lang

    def select_sidecar(self, lang: Optional[str] = None) -> Optional[AnchoredSwiGLUSidecar]:
        route = self.active_lang if lang is None else lang
        if route == "zh":
            return self.zh_sidecar
        if route == "en":
            return self.en_sidecar
        if route == "syc":
            return self.syc_sidecar
        raise ValueError(f"Unsupported language route {route!r}; expected 'en', 'zh', or 'syc'")

    @property
    def active_sidecar(self) -> Optional[AnchoredSwiGLUSidecar]:
        if self.suppress_for_transform_task:
            return None
        return self.select_sidecar(self.active_lang)

    def delta(
        self,
        h: mx.array,
        *,
        lang: Optional[str] = None,
        prompt_text: Optional[str | Sequence[Dict[str, Any]]] = None,
    ) -> mx.array:
        if prompt_text is not None:
            if is_faithful_text_transform_task(prompt_text):
                return mx.zeros_like(h)
            eff_lang: Optional[str] = lang if lang is not None else detect_target_language(prompt_text)
        else:
            if self.suppress_for_transform_task:
                return mx.zeros_like(h)
            eff_lang = lang if lang is not None else self.active_lang
        sc = self.select_sidecar(eff_lang)
        if sc is None:
            return mx.zeros_like(h)
        return sc.delta(h)

    def __call__(
        self,
        h: mx.array,
        *,
        lang: Optional[str] = None,
        prompt_text: Optional[str | Sequence[Dict[str, Any]]] = None,
    ) -> mx.array:
        if prompt_text is not None:
            if is_faithful_text_transform_task(prompt_text):
                return h
            eff_lang: Optional[str] = lang if lang is not None else detect_target_language(prompt_text)
        else:
            if self.suppress_for_transform_task:
                return h
            eff_lang = lang if lang is not None else self.active_lang
        sc = self.select_sidecar(eff_lang)
        if sc is None:
            return h
        return sc(h)

    def num_parameters(self) -> int:
        total = 0
        if self.en_sidecar is not None:
            total += self.en_sidecar.num_parameters()
        if self.zh_sidecar is not None:
            total += self.zh_sidecar.num_parameters()
        if self.syc_sidecar is not None:
            total += self.syc_sidecar.num_parameters()
        return total

    def save_dir(
        self,
        dir_path: str | Path,
        *,
        en_config: Optional[DeSuppressConfig] = None,
        zh_config: Optional[DeSuppressConfig] = None,
        syc_config: Optional[DeSuppressConfig] = None,
    ) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)

        def _save_branch(
            sc: Optional[AnchoredSwiGLUSidecar],
            stem: str,
            cfg: Optional[DeSuppressConfig],
        ) -> bool:
            st_file = d / f"{stem}.safetensors"
            js_file = d / f"{stem}.json"
            if sc is None:
                if st_file.exists():
                    st_file.unlink()
                if js_file.exists():
                    js_file.unlink()
                return False
            eff_cfg = cfg or DeSuppressConfig(
                d_model=sc.d_model,
                d_inner=sc.d_inner,
                max_delta_rms_ratio=sc.max_delta_rms_ratio,
            )
            sc.save(st_file, config=eff_cfg)
            return True

        has_en = _save_branch(self.en_sidecar, "en_sidecar", en_config)
        has_zh = _save_branch(self.zh_sidecar, "zh_sidecar", zh_config)
        has_syc = _save_branch(self.syc_sidecar, "syc_sidecar", syc_config)

        manifest = {
            "version": "v3_script_routed_sidecar",
            "active_lang": self.active_lang,
            "has_en": has_en,
            "has_zh": has_zh,
            "has_syc": has_syc,
        }
        (d / "router_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_dir(cls, dir_path: str | Path) -> "ScriptRoutedSidecar":
        d = Path(dir_path)
        if not d.is_dir():
            raise FileNotFoundError(f"ScriptRoutedSidecar directory not found: {d}")

        manifest_path = d / "router_manifest.json"
        active_lang = "en"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            active_lang = str(manifest.get("active_lang", "en"))
            has_en = bool(manifest.get("has_en", (d / "en_sidecar.safetensors").is_file()))
            has_zh = bool(manifest.get("has_zh", (d / "zh_sidecar.safetensors").is_file()))
            has_syc = bool(manifest.get("has_syc", (d / "syc_sidecar.safetensors").is_file()))
        else:
            has_en = (d / "en_sidecar.safetensors").is_file()
            has_zh = (d / "zh_sidecar.safetensors").is_file()
            has_syc = (d / "syc_sidecar.safetensors").is_file()

        en_sc = AnchoredSwiGLUSidecar.load(d / "en_sidecar.safetensors") if has_en else None
        zh_sc = AnchoredSwiGLUSidecar.load(d / "zh_sidecar.safetensors") if has_zh else None
        syc_sc = AnchoredSwiGLUSidecar.load(d / "syc_sidecar.safetensors") if has_syc else None
        return cls(en_sidecar=en_sc, zh_sidecar=zh_sc, active_lang=active_lang, syc_sidecar=syc_sc)
