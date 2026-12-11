"""Surgical BF16 LoRA delta denoising, AlphaEdit nullspace projection, and runtime overlay.

Operates directly on low-rank PEFT LoRA factors `(B, A)` (`ΔW = scale * B @ A`) without
materializing dense weight matrices or introducing requantization error on quantized checkpoints:

1. **Exact low-rank SVD (`O((m + n) r^2)`)** via reduced QR decompositions of `B` and `A.T`.
2. **Marchenko-Pastur spectral denoising** per attention module type:
   estimates the isotropic optimizer-noise bulk edge from tail singular values (`s[bulk_start:]`)
   and applies either hard spike selection (`s > edge`) or MP soft thresholding
   (`max(0, s - edge)`).
3. **AlphaEdit-style Ridge Nullspace Projection** in factored form:
   given a symmetric PSD activation covariance `C_prot` collected on disjoint protected
   prompts (e.g., STEM, coding, threat intelligence), solves
   `(C_prot + λ I) X = λ V` so `ΔW_proj = ΔW · λ (C_prot + λ I)^{-1}` suppresses components
   that collide with protected activations while preserving orthogonal directions.
4. **Zero-requantization BF16 runtime overlay (`LoRAOverlayLinear`)** that attaches cleanly
   onto `nn.Linear` or `nn.QuantizedLinear` attention projections and detaches bit-identically.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

logger = logging.getLogger(__name__)

_LAYER_MOD_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(linear_attn|self_attn)\.([A-Za-z0-9_]+)$"
)

VALID_DENOISE_MODES = frozenset({"full", "mp_hard", "mp_soft"})


def canonicalize_lora_module_key(raw_key: str) -> Optional[str]:
    """Normalize a PEFT/HF module key to `layers.<idx>.<attn_block>.<proj_name>`."""
    s = raw_key
    for suffix in (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B", ".weight"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    m = _LAYER_MOD_RE.search(s)
    if not m:
        return None
    return f"layers.{int(m.group(1))}.{m.group(2)}.{m.group(3)}"


def module_type_of(canon_key: str) -> str:
    """Return `<attn_block>.<proj_name>` (e.g., `self_attn.o_proj`)."""
    parts = canon_key.split(".")
    if len(parts) < 4:
        raise ValueError(f"Invalid canonical module key: {canon_key!r}")
    return f"{parts[-2]}.{parts[-1]}"


def layer_index_of(canon_key: str) -> int:
    """Return integer layer index from `layers.<idx>.<attn_block>.<proj_name>`."""
    parts = canon_key.split(".")
    if len(parts) < 4 or parts[0] != "layers":
        raise ValueError(f"Invalid canonical module key: {canon_key!r}")
    return int(parts[1])


def parse_peft_lora_tensors(
    tensors: Mapping[str, Any],
    *,
    lora_scale: float = 1.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Pair `.lora_B.weight` and `.lora_A.weight` tensors into `{canon_key: (B, A)}` float32 arrays.

    `lora_scale` (`lora_alpha / r`) is absorbed into `B` so the effective weight update is `B @ A`.
    """
    grouped: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
    for k, v in tensors.items():
        if k.endswith(".lora_A.weight") or k.endswith(".lora_A"):
            ck = canonicalize_lora_module_key(k)
            if ck is not None:
                arr = np.array(v.astype(mx.float32)) if isinstance(v, mx.array) else np.asarray(v, dtype=np.float32)
                grouped[ck]["A"] = arr
        elif k.endswith(".lora_B.weight") or k.endswith(".lora_B"):
            ck = canonicalize_lora_module_key(k)
            if ck is not None:
                arr = np.array(v.astype(mx.float32)) if isinstance(v, mx.array) else np.asarray(v, dtype=np.float32)
                grouped[ck]["B"] = arr

    pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    scale_f = float(lora_scale)
    for ck in sorted(grouped):
        d = grouped[ck]
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete LoRA pair for {ck}: keys={sorted(d.keys())}")
        A = d["A"]
        B = d["B"]
        if A.ndim != 2 or B.ndim != 2 or B.shape[1] != A.shape[0]:
            raise ValueError(f"Shape mismatch for {ck}: B={B.shape}, A={A.shape}")
        pairs[ck] = (B * scale_f, A)
    return pairs


def load_peft_lora_dir(
    lora_dir_or_file: str | Path,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Load a PEFT LoRA safetensors file (and optional `adapter_config.json`) into `{canon_key: (B, A)}`."""
    p = Path(lora_dir_or_file).expanduser().resolve()
    if p.is_dir():
        weight_path = p / "adapter_model.safetensors"
        cfg_path = p / "adapter_config.json"
    else:
        weight_path = p
        cfg_path = p.parent / "adapter_config.json"

    cfg: Dict[str, Any] = {}
    lora_scale = 1.0
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        r = float(cfg.get("r", 1.0))
        alpha = float(cfg.get("lora_alpha", r))
        mult = float(cfg.get("spellbreaker_mult", 1.0))
        if r > 0:
            lora_scale = (alpha / r) * mult

    raw = mx.load(str(weight_path))
    pairs = parse_peft_lora_tensors(raw, lora_scale=lora_scale)
    return pairs, cfg


def exact_lowrank_svd(
    B: np.ndarray,
    A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact thin SVD `U, s, Vt` of `B @ A` in float64 via reduced QR (`O((m+n) r^2)`)."""
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    if B64.shape[1] == 0 or A64.shape[0] == 0:
        return (
            np.zeros((B64.shape[0], 0), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, A64.shape[1]), dtype=np.float64),
        )
    Qb, Rb = np.linalg.qr(B64, mode="reduced")
    Qa, Ra = np.linalg.qr(A64.T, mode="reduced")
    M = Rb @ Ra.T
    Um, s, Vtm = np.linalg.svd(M, full_matrices=False)
    U = Qb @ Um
    Vt = Vtm @ Qa.T
    return U, s, Vt


def project_right_nullspace(
    Vt: np.ndarray,
    cov: np.ndarray,
    *,
    ridge_lambda: float,
    normalize_cov: bool = True,
) -> np.ndarray:
    """Apply AlphaEdit ridge nullspace projection `Vt_proj = Vt @ λ (C_norm + λ I)^{-1}`.

    When `normalize_cov=True`, `C` is trace-normalized (`C_norm = C / (trace(C) / d)`) so
    `ridge_lambda` is dimensionless and comparable across layers with different activation scales.
    """
    if Vt.shape[0] == 0:
        return Vt
    lam = float(ridge_lambda)
    if lam <= 0.0:
        raise ValueError(f"ridge_lambda must be > 0, got {ridge_lambda}")
    C = np.asarray(cov, dtype=np.float64)
    d = C.shape[0]
    if C.shape != (d, d) or Vt.shape[1] != d:
        raise ValueError(f"Covariance shape {C.shape} incompatible with Vt shape {Vt.shape}")
    C = 0.5 * (C + C.T)
    if normalize_cov:
        mean_eig = float(np.trace(C)) / max(1, d)
        if mean_eig > 1e-12:
            C = C / mean_eig
    lhs = C + lam * np.eye(d, dtype=np.float64)
    # Solve (C + λ I) X = λ Vt^T  =>  X^T = Vt @ λ (C + λ I)^{-1}
    X = np.linalg.solve(lhs, lam * Vt.T)
    return X.T


def estimate_bulk_edges(
    sv_by_module: Mapping[str, np.ndarray],
    *,
    bulk_start: int = 4,
    bulk_mult: float = 2.2,
    min_tau: float = 0.0,
) -> Dict[str, float]:
    """Estimate per-module-type Marchenko-Pastur noise bulk edges from tail singular values."""
    grouped: Dict[str, list[np.ndarray]] = defaultdict(list)
    for ck, s in sv_by_module.items():
        grouped[module_type_of(ck)].append(s)

    edges: Dict[str, float] = {}
    for mt, s_list in sorted(grouped.items()):
        tail_vals = []
        for s in s_list:
            if len(s) > bulk_start:
                tail_vals.append(s[bulk_start:])
            elif len(s) > 0:
                tail_vals.append(s[-1:])
        if tail_vals:
            med = float(np.median(np.concatenate(tail_vals)))
        else:
            med = 0.0
        edges[mt] = max(float(min_tau), float(bulk_mult) * med)
    return edges


def denoise_lora_pairs(
    pairs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    *,
    mode: str = "mp_hard",
    bulk_start: int = 4,
    bulk_mult: float = 2.2,
    min_tau: float = 0.0,
    max_rank: Optional[int] = None,
    alpha_scale: float = 1.0,
    drop_module_types: Sequence[str] = (),
    min_layer: Optional[int] = None,
    max_layer: Optional[int] = None,
    nullspace_covs: Optional[Mapping[str, np.ndarray]] = None,
    ridge_lambda: float = 1.0,
    normalize_cov: bool = True,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Apply spectral denoising and optional AlphaEdit nullspace projection to LoRA pairs.

    Returns `(denoised_pairs, stats)` where `denoised_pairs` contains only surviving non-empty
    modules with compact float32 `(B_new, A_new)` factors such that `ΔW_new = B_new @ A_new`.
    """
    if mode not in VALID_DENOISE_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_DENOISE_MODES)}")
    if float(alpha_scale) < 0.0:
        raise ValueError(f"alpha_scale must be >= 0, got {alpha_scale}")

    drop_set = frozenset(drop_module_types)
    svd_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    sv_only: Dict[str, np.ndarray] = {}
    total_orig_energy = 0.0
    total_orig_svs = 0

    for ck, (B, A) in pairs.items():
        U, s, Vt = exact_lowrank_svd(B, A)
        svd_cache[ck] = (U, s, Vt)
        sv_only[ck] = s
        total_orig_energy += float(np.sum(s**2))
        total_orig_svs += int(len(s))

    edges = estimate_bulk_edges(
        sv_only,
        bulk_start=bulk_start,
        bulk_mult=bulk_mult,
        min_tau=min_tau,
    )

    out_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    total_kept_energy = 0.0
    total_kept_svs = 0
    per_module_stats: Dict[str, Dict[str, Any]] = {}

    for ck in sorted(pairs):
        mt = module_type_of(ck)
        li = layer_index_of(ck)
        if mt in drop_set:
            continue
        if min_layer is not None and li < min_layer:
            continue
        if max_layer is not None and li > max_layer:
            continue

        U, s, Vt = svd_cache[ck]
        edge = edges.get(mt, 0.0)

        if mode == "full":
            s_new = s.copy()
            keep = s_new > 0.0
        elif mode == "mp_hard":
            keep = s > edge
            s_new = s[keep]
        else:  # mp_soft (MP soft thresholding)
            shrunk = np.maximum(0.0, s - edge)
            keep = shrunk > 1e-8
            s_new = shrunk[keep]

        if not np.any(keep):
            continue

        U_k = U[:, keep]
        Vt_k = Vt[keep, :]
        if max_rank is not None and len(s_new) > max_rank:
            U_k = U_k[:, :max_rank]
            s_new = s_new[:max_rank]
            Vt_k = Vt_k[:max_rank, :]

        if nullspace_covs is not None and ck in nullspace_covs:
            Vt_k = project_right_nullspace(
                Vt_k,
                nullspace_covs[ck],
                ridge_lambda=ridge_lambda,
                normalize_cov=normalize_cov,
            )
            # Re-orthogonalize (U_k * s_new, Vt_k) after non-orthogonal projection
            U_k, s_new, Vt_k = exact_lowrank_svd(U_k * s_new[None, :], Vt_k)
            nz = s_new > 1e-8
            if not np.any(nz):
                continue
            U_k, s_new, Vt_k = U_k[:, nz], s_new[nz], Vt_k[nz, :]

        s_scaled = s_new * float(alpha_scale)
        # Split sqrt(s) symmetrically across B and A for tight BF16 dynamic range
        rt_s = np.sqrt(np.maximum(s_scaled, 0.0))
        B_new = (U_k * rt_s[None, :]).astype(np.float32)
        A_new = (rt_s[:, None] * Vt_k).astype(np.float32)

        e_orig = float(np.sum(s**2))
        e_new = float(np.sum(s_scaled**2))
        total_kept_energy += e_new
        total_kept_svs += int(len(s_scaled))
        out_pairs[ck] = (B_new, A_new)
        per_module_stats[ck] = {
            "orig_rank": int(len(s)),
            "kept_rank": int(len(s_scaled)),
            "bulk_edge": round(edge, 5),
            "orig_frob": round(float(np.sqrt(e_orig)), 4),
            "kept_frob": round(float(np.sqrt(e_new)), 4),
            "energy_retained": round(e_new / max(e_orig, 1e-30), 4),
        }

    stats = {
        "mode": mode,
        "bulk_start": bulk_start,
        "bulk_mult": bulk_mult,
        "min_tau": min_tau,
        "alpha_scale": alpha_scale,
        "ridge_lambda": ridge_lambda if nullspace_covs is not None else None,
        "nullspace_applied": nullspace_covs is not None,
        "orig_modules": len(pairs),
        "kept_modules": len(out_pairs),
        "orig_svs": total_orig_svs,
        "kept_svs": total_kept_svs,
        "orig_energy": round(total_orig_energy, 4),
        "kept_energy": round(total_kept_energy, 4),
        "energy_retained_pct": round(100.0 * total_kept_energy / max(total_orig_energy, 1e-30), 2),
        "bulk_edges": {k: round(v, 5) for k, v in edges.items()},
        "per_module": per_module_stats,
    }
    return out_pairs, stats


def save_delta_lora(
    path: str | Path,
    pairs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save compact BF16 low-rank overlay tensors to `<path>` (`.safetensors`)."""
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, mx.array] = {}
    for ck, (B, A) in sorted(pairs.items()):
        arrays[f"{ck}.lora_B.weight"] = mx.array(B).astype(mx.bfloat16)
        arrays[f"{ck}.lora_A.weight"] = mx.array(A).astype(mx.bfloat16)
    mx.save_safetensors(str(out_path), arrays)
    if metadata is not None:
        meta_path = out_path.with_suffix(".json")
        meta_path.write_text(json.dumps(dict(metadata), indent=2) + "\n", encoding="utf-8")
    return out_path


def load_delta_lora(
    path: str | Path,
) -> Dict[str, Tuple[mx.array, mx.array]]:
    """Load a BF16 `.safetensors` delta overlay into `{canon_key: (B_bf16, A_bf16)}` MLX arrays."""
    raw = mx.load(str(Path(path).expanduser().resolve()))
    grouped: Dict[str, Dict[str, mx.array]] = defaultdict(dict)
    for k, v in raw.items():
        if k.endswith(".lora_A.weight") or k.endswith(".lora_A"):
            ck = canonicalize_lora_module_key(k)
            if ck is not None:
                grouped[ck]["A"] = v.astype(mx.bfloat16)
        elif k.endswith(".lora_B.weight") or k.endswith(".lora_B"):
            ck = canonicalize_lora_module_key(k)
            if ck is not None:
                grouped[ck]["B"] = v.astype(mx.bfloat16)
    out: Dict[str, Tuple[mx.array, mx.array]] = {}
    for ck in sorted(grouped):
        d = grouped[ck]
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete overlay pair for {ck}")
        out[ck] = (d["B"], d["A"])
    return out


class LoRAOverlayLinear(nn.Module):
    """Zero-requantization BF16 low-rank overlay wrapping an `nn.Linear` or `nn.QuantizedLinear`."""

    def __init__(
        self,
        base: nn.Module,
        B: mx.array,
        A: mx.array,
        *,
        alpha_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        # Pre-transpose once to avoid per-step transposes:
        # y = base(x) + (x @ A.T) @ B.T
        scale = mx.array(float(alpha_scale), dtype=mx.bfloat16)
        self.A_T = mx.transpose(A.astype(mx.bfloat16))
        self.B_T = mx.transpose(B.astype(mx.bfloat16)) * scale
        mx.eval(self.A_T, self.B_T)
        self._is_qwen4_delta_lora_overlay = True

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        x_bf = x.astype(mx.bfloat16)
        delta = (x_bf @ self.A_T) @ self.B_T
        return base_out + delta.astype(base_out.dtype)


def _resolve_layers_list(model: Any) -> Sequence[Any]:
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "layers"):
            return lm.layers
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
    raise AttributeError("Could not locate `.layers` on model for delta LoRA attachment")


def detach_delta_lora(model: Any) -> int:
    """Restore every `LoRAOverlayLinear` on `model` back to its exact original base module."""
    restored = 0
    tracked = getattr(model, "_qwen4_delta_lora_refs", None)
    if isinstance(tracked, list):
        for block, proj_name in tracked:
            sub = getattr(block, proj_name, None)
            if getattr(sub, "_is_qwen4_delta_lora_overlay", False):
                setattr(block, proj_name, sub.base)
                restored += 1
        delattr(model, "_qwen4_delta_lora_refs")

    # Defensive sweep across every child/attribute of attention blocks so nothing can leak
    layers = _resolve_layers_list(model)
    for layer in layers:
        for block_name in ("linear_attn", "self_attn"):
            block = getattr(layer, block_name, None)
            if block is None:
                continue
            attr_names = set(vars(block).keys())
            if hasattr(block, "children") and callable(block.children):
                attr_names.update(block.children().keys())
            for proj_name in sorted(attr_names):
                sub = getattr(block, proj_name, None)
                if getattr(sub, "_is_qwen4_delta_lora_overlay", False):
                    setattr(block, proj_name, sub.base)
                    restored += 1
    if hasattr(model, "_qwen4_delta_lora_path"):
        delattr(model, "_qwen4_delta_lora_path")
    return restored


def attach_delta_lora(
    model: Any,
    lora_path_or_pairs: str | Path | Mapping[str, Tuple[Any, Any]],
    *,
    alpha_scale: float = 1.0,
) -> int:
    """Attach a BF16 `LoRAOverlayLinear` onto matching attention projections of `model`.

    Always detaches any previously attached overlay first so repeated calls are clean and exact.
    """
    detach_delta_lora(model)
    if isinstance(lora_path_or_pairs, (str, Path)):
        pairs = load_delta_lora(lora_path_or_pairs)
        tag = str(Path(lora_path_or_pairs).expanduser().resolve())
    else:
        pairs = {
            ck: (
                v[0].astype(mx.bfloat16) if isinstance(v[0], mx.array) else mx.array(v[0]).astype(mx.bfloat16),
                v[1].astype(mx.bfloat16) if isinstance(v[1], mx.array) else mx.array(v[1]).astype(mx.bfloat16),
            )
            for ck, v in lora_path_or_pairs.items()
        }
        tag = "<in_memory>"

    layers = _resolve_layers_list(model)
    attached = 0
    attached_refs = []
    for ck, (B, A) in pairs.items():
        parts = ck.split(".")
        if len(parts) != 4 or parts[0] != "layers":
            continue
        li = int(parts[1])
        block_name = parts[2]
        proj_name = parts[3]
        if li < 0 or li >= len(layers):
            continue
        block = getattr(layers[li], block_name, None)
        if block is None:
            continue
        base_mod = getattr(block, proj_name, None)
        if base_mod is None:
            continue
        overlay = LoRAOverlayLinear(base_mod, B, A, alpha_scale=alpha_scale)
        setattr(block, proj_name, overlay)
        attached_refs.append((block, proj_name))
        attached += 1

    model._qwen4_delta_lora_refs = attached_refs
    model._qwen4_delta_lora_path = tag
    logger.info("Attached Qwen4 Supercharge BF16 delta LoRA overlay (%d modules) from %s", attached, tag)
    return attached
