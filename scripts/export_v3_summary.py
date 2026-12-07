#!/usr/bin/env python3
"""Export compact numeric summary (`results/v3_benchmark_summary.json`) and `results/SHA256SUMS`
from the read-only raw evaluation logs and trained `v1.0.0` (`v3` + `v2`) adapter weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
ADAPTERS_DIR = REPO_ROOT / "adapters"

STRIP_TEXT_KEYS = {"preview", "response", "raw_response", "code", "prompt", "turn2"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_verbose_previews(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in STRIP_TEXT_KEYS and isinstance(v, str):
                continue
            if k == "items" and isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
                out["n_items_logged"] = len(v)
                continue
            out[k] = _strip_verbose_previews(v)
        return out
    if isinstance(obj, list):
        return [_strip_verbose_previews(x) for x in obj]
    return obj


def main() -> None:
    raw_v3 = RESULTS_DIR / "v3_benchmark_results.json"
    if not raw_v3.is_file():
        raise FileNotFoundError(f"Missing raw v3 benchmark log: {raw_v3}")

    v3_data = json.loads(raw_v3.read_text(encoding="utf-8"))
    summary = {
        "source_file": "results/v3_benchmark_results.json",
        "source_sha256": _sha256(raw_v3),
        "note": (
            "Deterministic numeric summary of results/v3_benchmark_results.json "
            "(raw free-text generation previews and trained safetensors weights archived verbatim "
            "in qwen4-supercharge-v1.0.0-raw-eval-logs-and-adapters.tar.gz on Zenodo and GitHub Releases)."
        ),
        "metrics": _strip_verbose_previews(v3_data),
    }
    out_summary = RESULTS_DIR / "v3_benchmark_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    required_targets = [
        RESULTS_DIR / "public_v1_benchmarks.json",
        RESULTS_DIR / "v3_benchmark_summary.json",
        RESULTS_DIR / "v3_benchmark_results.json",
        RESULTS_DIR / "v2_benchmark_results.json",
        RESULTS_DIR / "benchmark_results.json",
        ADAPTERS_DIR / "v3_universal_subspace.json",
        ADAPTERS_DIR / "v3_universal_subspace.safetensors",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "router_manifest.json",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "en_sidecar.json",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "en_sidecar.safetensors",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "zh_sidecar.json",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "zh_sidecar.safetensors",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "syc_sidecar.json",
        ADAPTERS_DIR / "v3_script_routed_sidecar" / "syc_sidecar.safetensors",
        ADAPTERS_DIR / "v2_universal_subspace.json",
        ADAPTERS_DIR / "v2_universal_subspace.safetensors",
        ADAPTERS_DIR / "v2_script_routed_sidecar" / "router_manifest.json",
        ADAPTERS_DIR / "v2_script_routed_sidecar" / "en_sidecar.json",
        ADAPTERS_DIR / "v2_script_routed_sidecar" / "en_sidecar.safetensors",
        ADAPTERS_DIR / "v2_script_routed_sidecar" / "zh_sidecar.json",
        ADAPTERS_DIR / "v2_script_routed_sidecar" / "zh_sidecar.safetensors",
    ]
    lines = []
    for p in required_targets:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required artifact for SHA256SUMS: {p}")
        rel = p.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{_sha256(p)}  {rel}")
    (RESULTS_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_summary.relative_to(REPO_ROOT)} and results/SHA256SUMS ({len(lines)} artifacts).")


if __name__ == "__main__":
    main()
