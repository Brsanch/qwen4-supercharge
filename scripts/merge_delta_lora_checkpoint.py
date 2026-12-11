#!/usr/bin/env python3
"""Materialize a zero-requantization merged MLX checkpoint (`oQ6e-C2`) from a Surgical ΔW overlay.

Rewrites ONLY the safetensors shards containing modules touched by `delta_lora.safetensors`
(typically 2 of 10 shards for `C2` `L11..39`, ~746M params = +0.75 GB RAM in BF16) and symlinks
all untouched shards and tokenizer/processor files so the base checkpoint remains 100% untouched.

Why `--mode bf16` is default:
  Re-quantizing `W_orig + B @ A` back to 8-bit group-64 affine introduces ~0.0085 weight RMSE
  (~81% of `||ΔW||_F`, +40% held-out STEM/Code/CTI KL) on calibrated `oQ6e` weights. Storing
  only the 74 touched attention projections as native unquantized `bfloat16` (`nn.Linear`,
  dropping their `.scales`/`.biases` and removing their per-module `quantization` entries)
  eliminates BOTH requantization noise and runtime `LoRAOverlayLinear` wrapper overhead at a
  total cost of +0.75 GB RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen4_supercharge.delta_lora import load_delta_lora  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dequantize_affine_f32(
    w_packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group_size: int,
) -> np.ndarray:
    """Exact float32 dequantization for 8-bit affine MLX tensors (avoids BF16 intermediate truncation)."""
    if bits == 8:
        w_u32 = np.array(w_packed)
        q_u8 = w_u32.view(np.uint8).reshape(w_u32.shape[0], -1)
        s_f32 = np.array(scales.astype(mx.float32))
        b_f32 = np.array(biases.astype(mx.float32))
        out_dim, in_dim = q_u8.shape
        n_groups = in_dim // group_size
        w_f32 = (
            q_u8.reshape(out_dim, n_groups, group_size).astype(np.float32) * s_f32[:, :, None]
            + b_f32[:, :, None]
        ).reshape(out_dim, in_dim)
        return w_f32
    w_deq = mx.dequantize(
        w_packed, scales, biases, group_size=group_size, bits=bits, mode="affine"
    ).astype(mx.float32)
    return np.array(w_deq)


def _find_weight_prefix(weight_map: Mapping[str, str], mod_key: str) -> str:
    for prefix in (f"language_model.model.{mod_key}", f"model.{mod_key}", mod_key):
        if f"{prefix}.weight" in weight_map:
            return prefix
    raise KeyError(f"Module {mod_key!r} not found in model.safetensors.index.json")


def _module_quant_spec(cfg: Mapping[str, Any], full_prefix: str) -> Tuple[int, int, str]:
    aliases = [full_prefix]
    if full_prefix.startswith("language_model."):
        aliases.append(full_prefix[len("language_model.") :])
    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    default_bits = int(qcfg.get("bits", 6))
    default_gs = int(qcfg.get("group_size", 64))
    default_mode = str(qcfg.get("mode", "affine"))
    for qkey in ("quantization", "quantization_config"):
        qd = cfg.get(qkey)
        if not isinstance(qd, dict):
            continue
        for alias in aliases:
            per_mod = qd.get(alias)
            if isinstance(per_mod, dict):
                return (
                    int(per_mod.get("bits", default_bits)),
                    int(per_mod.get("group_size", default_gs)),
                    str(per_mod.get("mode", default_mode)),
                )
    return (default_bits, default_gs, default_mode)


def merge_delta_lora_into_checkpoint(
    base_model_dir: Path,
    delta_lora_path: Path,
    out_dir: Path,
    *,
    mode: str = "bf16",
    bundle_dir: Optional[Path] = None,
    symlink_untouched: bool = True,
) -> Dict[str, Any]:
    """Merge `delta_lora_path` into a new local MLX checkpoint directory at `out_dir`."""
    if mode not in ("bf16", "quant8"):
        raise ValueError(f"Unsupported merge mode: {mode!r} (expected 'bf16' or 'quant8')")

    base_dir = base_model_dir.expanduser().resolve()
    delta_path = delta_lora_path.expanduser().resolve()
    dest_dir = out_dir.expanduser().resolve()
    if dest_dir == base_dir:
        raise ValueError("--out-dir must not be the same directory as --base-model")
    if not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {base_dir}")
    if not (base_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {base_dir}")
    if not delta_path.is_file():
        raise FileNotFoundError(f"Missing delta LoRA file: {delta_path}")

    t0 = time.perf_counter()
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: Dict[str, str] = dict(idx["weight_map"])

    pairs = load_delta_lora(delta_path)
    if not pairs:
        raise ValueError(f"No LoRA pairs found in {delta_path}")

    shard_to_mods: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    touched_prefixes: List[str] = []
    for mod_key in sorted(pairs.keys()):
        full_prefix = _find_weight_prefix(wmap, mod_key)
        shard_name = wmap[f"{full_prefix}.weight"]
        shard_to_mods[shard_name].append((mod_key, full_prefix))
        touched_prefixes.append(full_prefix)

    dest_dir.mkdir(parents=True, exist_ok=True)

    # Link or copy untouched files (skipping config.json, index, touched shards, and old supercharge dirs)
    skip_names = {
        "config.json",
        "model.safetensors.index.json",
        "supercharge_v1",
        "supercharge_v2",
        "supercharge_v3",
        *shard_to_mods.keys(),
    }
    for item in sorted(base_dir.iterdir()):
        if item.name in skip_names:
            continue
        dst_item = dest_dir / item.name
        if dst_item.is_symlink() or dst_item.is_file():
            dst_item.unlink()
        elif dst_item.is_dir():
            shutil.rmtree(dst_item)
        if symlink_untouched:
            os.symlink(item, dst_item)
        elif item.is_dir():
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    merged_count = 0
    total_params = 0
    max_dw_ratio = 0.0
    max_rec_err = 0.0

    for shard_name in sorted(shard_to_mods.keys()):
        src_shard = base_dir / shard_name
        print(f"[merge] Processing shard {shard_name} ({len(shard_to_mods[shard_name])} modules)...", flush=True)
        tensors = dict(mx.load(str(src_shard)))

        for mod_key, full_prefix in shard_to_mods[shard_name]:
            w_key = f"{full_prefix}.weight"
            s_key = f"{full_prefix}.scales"
            b_key = f"{full_prefix}.biases"

            B, A = pairs[mod_key]
            dw_f32 = np.array(B.astype(mx.float32) @ A.astype(mx.float32))

            if (s_key in wmap and wmap[s_key] != shard_name) or (
                b_key in wmap and wmap[b_key] != shard_name
            ):
                raise ValueError(
                    f"Cross-shard quantization tensors not supported for {full_prefix}: "
                    f"weight={shard_name}, scales={wmap.get(s_key)}, biases={wmap.get(b_key)}"
                )

            if s_key in tensors and b_key in tensors:
                bits, gs, qmode = _module_quant_spec(cfg, full_prefix)
                if qmode != "affine":
                    raise ValueError(f"Unsupported quantization mode {qmode!r} on {full_prefix}")
                w_f32 = _dequantize_affine_f32(
                    tensors[w_key], tensors[s_key], tensors[b_key], bits=bits, group_size=gs
                )
            else:
                bits, gs = 8, 64
                w_f32 = np.array(tensors[w_key].astype(mx.float32))

            if w_f32.shape != dw_f32.shape:
                raise ValueError(f"Shape mismatch on {full_prefix}: base={w_f32.shape} vs dw={dw_f32.shape}")

            w_rms = max(float(np.sqrt(np.mean(w_f32 ** 2))), 1e-8)
            dw_rms = float(np.sqrt(np.mean(dw_f32 ** 2)))
            max_dw_ratio = max(max_dw_ratio, dw_rms / w_rms)
            w_merged_f32 = w_f32 + dw_f32

            if mode == "bf16":
                w_bf16 = mx.array(w_merged_f32, dtype=mx.bfloat16)
                rec = np.array(w_bf16.astype(mx.float32))
                tensors[w_key] = w_bf16
                tensors.pop(s_key, None)
                tensors.pop(b_key, None)
                wmap.pop(s_key, None)
                wmap.pop(b_key, None)
            else:
                q_bits = 8
                qw, qs, qb = mx.quantize(
                    mx.array(w_merged_f32, dtype=mx.float32), group_size=gs, bits=q_bits, mode="affine"
                )
                qs = qs.astype(mx.bfloat16)
                qb = qb.astype(mx.bfloat16)
                rec = _dequantize_affine_f32(qw, qs, qb, bits=q_bits, group_size=gs)
                tensors[w_key] = qw
                tensors[s_key] = qs
                tensors[b_key] = qb
                wmap[s_key] = shard_name
                wmap[b_key] = shard_name
                for qkey in ("quantization", "quantization_config"):
                    qdict = cfg.get(qkey)
                    if isinstance(qdict, dict):
                        qdict[full_prefix] = {"bits": q_bits, "group_size": gs, "mode": "affine"}

            rec_err = float(np.sqrt(np.mean((rec - w_merged_f32) ** 2))) / w_rms
            max_rec_err = max(max_rec_err, rec_err)
            total_params += int(w_merged_f32.size)
            merged_count += 1

        dst_shard = dest_dir / shard_name
        if dst_shard.is_symlink():
            dst_shard.unlink()
        mx.save_safetensors(str(dst_shard), tensors)
        del tensors

    # Update config.json quantization dicts when promoting touched modules to BF16
    if mode == "bf16":
        for qkey in ("quantization", "quantization_config"):
            qdict = cfg.get(qkey)
            if isinstance(qdict, dict):
                for full_prefix in touched_prefixes:
                    qdict.pop(full_prefix, None)
                    # Also strip alias without language_model. prefix if present
                    if full_prefix.startswith("language_model."):
                        qdict.pop(full_prefix[len("language_model.") :], None)

    (dest_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Recompute total_size in index metadata accurately
    total_bytes = 0
    for shard_fn in sorted(set(wmap.values())):
        sp = dest_dir / shard_fn
        total_bytes += sp.stat().st_size
    idx_out = {
        "metadata": {**(idx.get("metadata") or {}), "total_size": total_bytes},
        "weight_map": wmap,
    }
    (dest_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx_out, indent=2) + "\n", encoding="utf-8"
    )

    # Optionally install refitted supercharge_v2 bundle WITHOUT delta_lora.safetensors
    installed_bundle = False
    if bundle_dir is not None:
        bsrc = bundle_dir.expanduser().resolve()
        bdst = dest_dir / "supercharge_v2"
        if bdst.is_symlink() or bdst.is_file():
            bdst.unlink()
        elif bdst.exists():
            shutil.rmtree(bdst)
        bdst.mkdir(parents=True, exist_ok=True)
        for fn in ("universal_subspace.safetensors", "universal_subspace.json"):
            src_f = bsrc / fn
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing {fn} in --bundle-dir {bsrc}")
            shutil.copy2(src_f, bdst / fn)
        sc_src = bsrc / "script_routed_sidecar"
        if not sc_src.is_dir():
            raise FileNotFoundError(f"Missing script_routed_sidecar/ in --bundle-dir {bsrc}")
        shutil.copytree(sc_src, bdst / "script_routed_sidecar")
        installed_bundle = True

    manifest = {
        "base_model_name": base_dir.name,
        "delta_lora_name": delta_path.name,
        "delta_lora_sha256": _sha256_file(delta_path),
        "mode": mode,
        "merged_modules": merged_count,
        "touched_shards": sorted(shard_to_mods.keys()),
        "merged_params": total_params,
        "max_dw_to_w_rms_ratio": round(max_dw_ratio, 6),
        "max_reconstruction_rel_rmse": round(max_rec_err, 6),
        "installed_supercharge_v2_bundle": installed_bundle,
        "symlink_untouched": bool(symlink_untouched),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (dest_dir / "c2_merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[merge] Done in {manifest['wall_s']}s: {json.dumps(manifest, indent=2)}", flush=True)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Merge BF16 Surgical ΔW overlay into a local MLX checkpoint.")
    ap.add_argument("--base-model", required=True, help="Source MLX checkpoint directory (left untouched).")
    ap.add_argument("--delta-lora", required=True, help="Path to delta_lora.safetensors.")
    ap.add_argument("--out-dir", required=True, help="Destination merged checkpoint directory.")
    ap.add_argument(
        "--mode",
        choices=("bf16", "quant8"),
        default="bf16",
        help="Merge precision for touched attention modules: 'bf16' (zero-requant, +0.75 GB RAM, default) or 'quant8'.",
    )
    ap.add_argument(
        "--bundle-dir",
        default="",
        help="Optional refitted Hybrid v2.0 bundle dir to install as supercharge_v2/ (excluding delta_lora.safetensors).",
    )
    ap.add_argument(
        "--copy-all",
        action="store_true",
        help="Copy untouched shards instead of symlinking them.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    merge_delta_lora_into_checkpoint(
        Path(args.base_model),
        Path(args.delta_lora),
        Path(args.out_dir),
        mode=args.mode,
        bundle_dir=Path(args.bundle_dir) if args.bundle_dir else None,
        symlink_untouched=not args.copy_all,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
