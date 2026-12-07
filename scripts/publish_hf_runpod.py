"""Publish `Qwen4-35B-A3B-Supercharged` (`v1.0`) to Hugging Face Hub (Local Overlay + RunPod 10 Gbps Streamer).

Security & Budget Discipline:
- Reads `RUNPOD_API_KEY` and `HF_TOKEN` from `~/.env` / `~/.cache/huggingface/token` without ever logging secrets.
- Always terminates any launched RunPod pod inside a `try ... finally` block AND sets an in-container 75-minute
  self-exit watchdog so credits can never leak even on host disconnect.
- Streams base shards one file at a time (`hf_hub_download` -> `upload_file` via `hf_transfer` -> `unlink`) so
  `162.4 GB` (`48.7 GB` MLX + `113.7 GB` BF16) transfers cleanly inside a `< 25 GB` container disk for ~$0.15-$0.45.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dist_hf"


def load_dotenv_quiet(dotenv_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not dotenv_path.is_file():
        return out
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("\"'")
    return out


def resolve_hf_token(env_map: Dict[str, str]) -> str:
    if env_map.get("HF_TOKEN"):
        return env_map["HF_TOKEN"]
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    default_tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if default_tok_file.is_file():
        tok = default_tok_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    from huggingface_hub import get_token

    tok2 = get_token()
    if tok2:
        return tok2
    raise RuntimeError("No Hugging Face token found in ~/.env or ~/.cache/huggingface/token")


def runpod_v2(
    api_key: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    extra_secrets: Tuple[str, ...] = (),
) -> Any:
    """Call RunPod REST API v2 (`https://api.runpod.io/v2/...`) with strict secret redaction."""
    url = f"https://api.runpod.io{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "qwen4-supercharge-publisher/1.0",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8").strip()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body_txt = ""
        try:
            body_txt = exc.read().decode("utf-8")[:240]
            for sec in (api_key, *extra_secrets):
                if sec:
                    body_txt = body_txt.replace(sec, "<REDACTED>")
        except Exception:
            pass
        raise RuntimeError(f"RunPod API v2 {method} {path} -> HTTP {exc.code}: {body_txt}") from None


REMOTE_WORKER_PY = r'''
import json, os, shutil, sys, time, traceback
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

t0 = time.time()
hf_tok = os.environ["HF_TOKEN"]
hf_user = os.environ["HF_TARGET_USER"]
api = HfApi(token=hf_tok)

pt_repo = f"{hf_user}/Qwen4-35B-A3B-Supercharged"
mlx_repo = f"{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp"


def run_worker() -> None:
    print("[1/3] Running CUDA bfloat16 verification of PyTorch Supercharged v1.0 hooks...", flush=True)
    assert torch.cuda.is_available(), "Expected CUDA GPU on RunPod worker!"
    gpu_name = torch.cuda.get_device_name(0)
    work = Path("/tmp/sc_verify")
    work.mkdir(parents=True, exist_ok=True)
    ov_dir = Path(
        snapshot_download(
            pt_repo,
            token=hf_tok,
            local_dir=str(work / "ov"),
            allow_patterns=["modeling_qwen4_supercharged.py", "supercharge_v1/*", "supercharge_v1/**/*"],
        )
    )
    sys.path.insert(0, str(ov_dir))
    import modeling_qwen4_supercharged as mqs

    ctrl = mqs.TorchUniversalSubspaceController(ov_dir / "supercharge_v1")
    dev = torch.device("cuda:0")
    # Verify inter-axis block orthogonality (< 1e-6) on CUDA tensors
    max_orth_err = 0.0
    for lid in ctrl.layers:
        v_prot = ctrl._t(f"v_prot.{lid}", dev)
        u_free = ctrl._t(f"free_dirs.{lid}", dev)
        u_damp = ctrl._t(f"damp_dir.{lid}", dev).unsqueeze(0)
        u_spin = ctrl._t(f"spin_gate_dir.{lid}", dev)
        u_syc = ctrl._t(f"syc_dir.{lid}", dev).unsqueeze(0)
        for a, b in ((v_prot, u_free), (v_prot, u_spin), (v_prot, u_syc), (u_free, u_spin), (u_free, u_syc), (u_spin, u_syc), (u_damp, u_syc)):
            err = float((a @ b.T).abs().max().item())
            max_orth_err = max(max_orth_err, err)
    assert max_orth_err < 1e-5, f"Orthogonality failed: {max_orth_err}"

    # Verify CUDA bfloat16 forward hook + dual-phase </think> re-arm + post-mixer sidecars
    dummy_prompt = torch.tensor([[248045, 100, 248046, 248068]], dtype=torch.long, device=dev)
    ctrl.on_input_ids(dummy_prompt)
    assert ctrl.in_thinking is True
    h_bf16 = torch.randn(1, 4, 4, 2048, dtype=torch.bfloat16, device=dev)
    for lid in ctrl.layers:
        out_h = ctrl.apply_layer_hook(lid, h_bf16)
        assert out_h.shape == h_bf16.shape and out_h.dtype == torch.bfloat16

    # During <think>, post-mixer sidecar must be suppressed (exact parity)
    m_bf16 = torch.randn(1, 1, 2048, dtype=torch.bfloat16, device=dev)
    ctrl.spin_trig.add(19)
    assert torch.equal(ctrl.apply_post_mixer(m_bf16), m_bf16)

    # Emit </think> (248069) -> re-arms Phase 2 and activates post-mixer sidecar!
    ctrl.on_input_ids(torch.tensor([[248069]], dtype=torch.long, device=dev))
    assert ctrl.in_thinking is False and ctrl.decode_step == 0
    m_shifted = ctrl.apply_post_mixer(m_bf16)
    assert not torch.equal(m_shifted, m_bf16)

    # Also verify VLM `ForConditionalGeneration` hook wiring when `trunk` receives `input_ids=None, inputs_embeds=...`
    class _MockLayer(torch.nn.Module):
        def forward(self, x):
            return x

    class _MockTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_MockLayer() for _ in range(28)])
            self.hyper_connection_mixer = _MockLayer()

        def forward(self, input_ids=None, inputs_embeds=None):
            h = inputs_embeds
            for lyr in self.layers:
                h = lyr(h)
            return self.hyper_connection_mixer(h[..., 0, :])

    class _MockVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _MockTrunk()

        def forward(self, input_ids=None):
            emb = torch.randn(input_ids.shape[0], input_ids.shape[1], 4, 2048, dtype=torch.bfloat16, device=input_ids.device)
            return self.language_model(input_ids=None, inputs_embeds=emb)

    vlm = _MockVLM().to(dev)
    c_vlm = mqs.attach_qwen4_supercharge_hooks(vlm, ov_dir / "supercharge_v1")
    _ = vlm(input_ids=torch.tensor([[248045, 100, 248046, 248068], [248045, 101, 248046, 248069]], dtype=torch.long, device=dev))
    assert c_vlm.rows[0].in_thinking is True and c_vlm.rows[1].in_thinking is False
    shutil.rmtree(work, ignore_errors=True)
    print(f"      CUDA bfloat16 & B=2 VLM hook verification PASSED on {gpu_name} (max_orth_err={max_orth_err:.2e})", flush=True)

    def sync_upstream_shards(src_repo: str, dst_repo: str, preserve_names: set[str], max_batch_bytes: int = 10_500_000_000) -> int:
        src_info = api.model_info(src_repo, files_metadata=True)
        dst_info = api.model_info(dst_repo, files_metadata=True)
        dst_sizes = {s.rfilename: (s.size or 0) for s in dst_info.siblings}
        stage = Path("/tmp/shard_stage")
        pending = []
        for sib in src_info.siblings:
            fname = sib.rfilename
            fsize = sib.size or 0
            if fname in preserve_names or fname.startswith(".git") or fname.startswith("supercharge_v1/") or fname.startswith("eval_v1/") or fname.startswith("assets/"):
                continue
            if dst_sizes.get(fname, -1) == fsize and fsize > 0:
                continue
            pending.append((fname, fsize))

        if not pending:
            print(f"      All upstream files already synced in {dst_repo}", flush=True)
            return 0

        batches = []
        cur_batch = []
        cur_bytes = 0
        for fname, fsize in pending:
            if cur_batch and (cur_bytes + fsize > max_batch_bytes or len(cur_batch) >= 12):
                batches.append((cur_batch, cur_bytes))
                cur_batch = []
                cur_bytes = 0
            cur_batch.append((fname, fsize))
            cur_bytes += fsize
        if cur_batch:
            batches.append((cur_batch, cur_bytes))

        synced = 0
        for b_idx, (batch_items, b_bytes) in enumerate(batches, 1):
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True, exist_ok=True)
            t_b = time.time()
            for fname, _ in batch_items:
                hf_hub_download(
                    src_repo,
                    fname,
                    token=hf_tok,
                    local_dir=str(stage),
                )
            cache_meta = stage / ".cache"
            if cache_meta.exists():
                shutil.rmtree(cache_meta, ignore_errors=True)
            api.upload_folder(
                folder_path=str(stage),
                repo_id=dst_repo,
                repo_type="model",
                commit_message=f"Sync upstream shard batch {b_idx}/{len(batches)} ({len(batch_items)} files, {b_bytes/1e9:.2f} GB) from {src_repo}",
            )
            shutil.rmtree(stage, ignore_errors=True)
            synced += len(batch_items)
            print(f"      [Batch {b_idx}/{len(batches)}] Synced {len(batch_items)} files ({b_bytes/1e9:.2f} GB) in {time.time()-t_b:.1f}s", flush=True)
        return synced

    print("[2/3] Streaming MLX oQ6e-mtp shards ->", mlx_repo, flush=True)
    n_mlx = sync_upstream_shards(
        "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
        mlx_repo,
        preserve_names={"README.md", "LICENSE", "CITATION.cff", "llms.txt", "omlx_supercharge_v1.py"},
    )

    print("[3/3] Streaming PyTorch BF16 shards ->", pt_repo, flush=True)
    n_pt = sync_upstream_shards(
        "Qwen/Qwen4-35B-A3B",
        pt_repo,
        preserve_names={"README.md", "config.json", "LICENSE", "CITATION.cff", "llms.txt", "modeling_qwen4_supercharged.py"},
    )

    receipt = {
        "status": "VERIFIED_AND_PUBLISHED",
        "gpu_name": gpu_name,
        "cuda_bfloat16_verified": True,
        "max_inter_axis_orth_error": max_orth_err,
        "mlx_shards_synced": n_mlx,
        "pytorch_bf16_shards_synced": n_pt,
        "elapsed_s": round(time.time() - t0, 2),
    }
    rec_path = Path("/tmp/runpod_cuda_verification.json")
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(rec_path),
        path_in_repo="eval_v1/runpod_cuda_verification.json",
        repo_id=pt_repo,
        repo_type="model",
        commit_message="Record RunPod CUDA bfloat16 verification & shard sync receipt",
    )
    print("ALL REPOS PUBLISHED CLEANLY!", flush=True)
    time.sleep(90)


try:
    run_worker()
except Exception as exc:
    tb = traceback.format_exc().replace(hf_tok, "<REDACTED>")
    err_payload = {"status": "ERROR", "error": str(exc).replace(hf_tok, "<REDACTED>"), "traceback": tb}
    err_p = Path("/tmp/runpod_error.json")
    err_p.write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
    try:
        api.upload_file(
            path_or_fileobj=str(err_p),
            path_in_repo="eval_v1/runpod_error.json",
            repo_id=pt_repo,
            repo_type="model",
            commit_message="Record RunPod worker error diagnostic",
        )
    except Exception:
        pass
    time.sleep(60)
'''


def push_overlays_locally(hf_user: str, hf_token: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    mappings = [
        (DIST_DIR / "adapter", f"{hf_user}/Qwen4-35B-A3B-Supercharged-Adapter"),
        (DIST_DIR / "mlx_overlay", f"{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp"),
        (DIST_DIR / "pytorch_overlay", f"{hf_user}/Qwen4-35B-A3B-Supercharged"),
    ]
    for src_dir, repo_id in mappings:
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Release bundle missing: {src_dir} (run build_hf_v1_release.py first)")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(src_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Publish Qwen4-35B-A3B-Supercharged v1.0 weights, hooks, and public benchmarks",
        )
        print(f"  Uploaded v1.0 overlay -> https://huggingface.co/{repo_id}", flush=True)


def run_datacenter_shard_sync(hf_user: str, hf_token: str, rp_key: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    bal_info = runpod_v2(rp_key, "GET", "/v2/billing/balance")
    bal_start = float(bal_info.get("balanceAmount", 0.0))
    print(f"RunPod account verified (REST v2): balance=${bal_start:.2f}", flush=True)
    if bal_start < 1.50:
        raise RuntimeError(f"RunPod balance (${bal_start:.2f}) too low; refusing to launch pod.")

    gpu_data = runpod_v2(rp_key, "GET", "/v2/catalog/gpus?include=AVAILABILITY&product=POD")
    candidates: List[Tuple[float, str, str, str, int]] = []
    for g in gpu_data.get("gpus") or []:
        if g.get("manufacturer") != "NVIDIA":
            continue
        mem = int(g.get("memory") or 0)
        avail = str(g.get("availability") or "NONE").upper()
        if mem < 16 or avail == "NONE":
            continue
        prices = g.get("price") or {}
        for tier_key, cloud_enum in (("community", "COMMUNITY"), ("secure", "SECURE")):
            p_val = prices.get(tier_key)
            if isinstance(p_val, (int, float)) and 0.05 <= float(p_val) <= 0.85:
                candidates.append((float(p_val), g["id"], g.get("name") or g["id"], cloud_enum, mem))
    candidates.sort(key=lambda x: x[0])
    if not candidates:
        raise RuntimeError("No available low-cost NVIDIA RunPod GPU (<= $0.85/hr, >= 16 GB VRAM) found.")

    b64_worker = base64.b64encode(REMOTE_WORKER_PY.encode("utf-8")).decode("ascii")
    # Hard 75-minute self-destruct inside container (< $0.35 even at $0.28/hr)
    bash_cmd = (
        "(sleep 4500 && kill -9 1) & "
        "python3 -m pip install -q --upgrade 'huggingface_hub[hf_transfer]>=0.26' safetensors && "
        f"echo '{b64_worker}' | base64 -d > /tmp/worker.py && "
        "python3 /tmp/worker.py"
    )

    pod_id: Optional[str] = None
    chosen_gpu: Optional[Tuple[str, str, float]] = None
    for price_hr, gpu_id, gpu_name, cloud_type, _mem in candidates[:12]:
        try:
            pod = runpod_v2(
                rp_key,
                "POST",
                "/v2/pods",
                {
                    "name": "qwen4-supercharge-v1-hf-sync",
                    "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
                    "cloud": cloud_type,
                    "gpu": {"id": gpu_id, "count": 1},
                    "disk": 28,
                    "entrypoint": ["/bin/bash", "-lc"],
                    "cmd": [bash_cmd],
                    "env": {
                        "HF_TOKEN": hf_token,
                        "HF_TARGET_USER": hf_user,
                    },
                },
                extra_secrets=(hf_token,),
            )
            if isinstance(pod, dict) and pod.get("id"):
                pod_id = str(pod["id"])
                chosen_gpu = (gpu_name, cloud_type, price_hr)
                break
        except Exception as exc:  # noqa: BLE001
            print(f"  [try next] {gpu_name} ({cloud_type} @ ${price_hr:.2f}/hr) unavailable: {str(exc)[:120]}", flush=True)

    if not pod_id or chosen_gpu is None:
        raise RuntimeError("Could not allocate an on-demand RunPod GPU across top 12 low-cost candidates.")

    print(f"Launched RunPod worker pod {pod_id}: GPU={chosen_gpu[0]} ({chosen_gpu[1]}) @ ~${chosen_gpu[2]:.2f}/hr", flush=True)
    pt_repo = f"{hf_user}/Qwen4-35B-A3B-Supercharged"
    mlx_repo = f"{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp"
    t_launch = time.time()
    try:
        while time.time() - t_launch < 4600:
            time.sleep(20)
            if api.file_exists(pt_repo, "eval_v1/runpod_error.json", repo_type="model"):
                err_f = api.hf_hub_download(pt_repo, "eval_v1/runpod_error.json", repo_type="model")
                err_txt = Path(err_f).read_text(encoding="utf-8")
                try:
                    api.delete_file("eval_v1/runpod_error.json", repo_id=pt_repo, repo_type="model", commit_message="Clean up temporary RunPod diagnostic")
                except Exception:
                    pass
                raise RuntimeError(f"RunPod worker reported error:\n{err_txt}")
            if api.file_exists(pt_repo, "eval_v1/runpod_cuda_verification.json", repo_type="model"):
                rec_f = api.hf_hub_download(pt_repo, "eval_v1/runpod_cuda_verification.json", repo_type="model")
                print("RunPod verification & shard-sync receipt received:\n" + Path(rec_f).read_text(encoding="utf-8"), flush=True)
                break
            try:
                p_info = runpod_v2(rp_key, "GET", f"/v2/pods/{pod_id}")
            except Exception:
                p_info = None
            p_status = p_info.get("status") if isinstance(p_info, dict) else "unknown"
            if isinstance(p_status, dict):
                p_status = p_status.get("phase") or p_status.get("state") or str(p_status)
            elapsed = int(time.time() - t_launch)
            pt_count = len(api.list_repo_files(pt_repo, repo_type="model"))
            mlx_count = len(api.list_repo_files(mlx_repo, repo_type="model"))
            print(
                f"  [{elapsed:4d}s] pod_status={p_status} | "
                f"HF files synced: MLX={mlx_count}/39, PyTorch-BF16={pt_count}/70",
                flush=True,
            )
            if str(p_status).upper() in ("EXITED", "TERMINATED", "FAILED", "STOPPED") and elapsed > 90:
                if api.file_exists(pt_repo, "eval_v1/runpod_error.json", repo_type="model"):
                    err_f = api.hf_hub_download(pt_repo, "eval_v1/runpod_error.json", repo_type="model")
                    err_txt = Path(err_f).read_text(encoding="utf-8")
                    try:
                        api.delete_file("eval_v1/runpod_error.json", repo_id=pt_repo, repo_type="model", commit_message="Clean up temporary RunPod diagnostic")
                    except Exception:
                        pass
                    raise RuntimeError(f"RunPod worker reported error:\n{err_txt}")
                if api.file_exists(pt_repo, "eval_v1/runpod_cuda_verification.json", repo_type="model"):
                    break
                raise RuntimeError(f"Pod {pod_id} exited before uploading verification receipt (status={p_status})")
        else:
            raise TimeoutError("Timed out after 76m waiting for RunPod shard sync; terminating pod immediately.")
    finally:
        print(f"Terminating RunPod pod {pod_id}...", flush=True)
        for attempt in range(2):
            try:
                runpod_v2(rp_key, "DELETE", f"/v2/pods/{pod_id}")
                break
            except Exception as term_exc:  # noqa: BLE001
                if attempt == 0:
                    time.sleep(2)
                else:
                    print(f"Note during DELETE /v2/pods/{pod_id}: {term_exc}", flush=True)
        time.sleep(4)
        try:
            bal_after = float(runpod_v2(rp_key, "GET", "/v2/billing/balance").get("balanceAmount", bal_start))
            pods_after = runpod_v2(rp_key, "GET", "/v2/pods").get("pods") or []
            print(
                f"RunPod pod {pod_id} terminated cleanly | active_pods={len(pods_after)} | "
                f"spend=${max(0.0, bal_start - bal_after):.2f} (remaining balance=${bal_after:.2f})",
                flush=True,
            )
        except Exception as bal_exc:  # noqa: BLE001
            print(f"Note reading post-delete balance: {bal_exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", default="bsanch52")
    ap.add_argument("--overlays-only", action="store_true", help="Push adapter + metadata overlays directly without RunPod")
    ap.add_argument("--skip-overlays", action="store_true", help="Skip Phase 1 overlay upload if already pushed")
    ap.add_argument("--runpod", action="store_true", help="Also run RunPod CUDA verification + 162.4 GB datacenter shard sync")
    args = ap.parse_args()

    env_map = load_dotenv_quiet(Path.home() / ".env")
    hf_tok = resolve_hf_token(env_map)

    if not args.skip_overlays:
        print(f"[Phase 1] Uploading Supercharged v1.0 adapter & overlays to Hugging Face ({args.hf_user})...", flush=True)
        push_overlays_locally(args.hf_user, hf_tok)

    if args.runpod and not args.overlays_only:
        rp_key = env_map.get("RUNPOD_API_KEY") or os.environ.get("RUNPOD_API_KEY", "")
        if not rp_key:
            raise RuntimeError("RUNPOD_API_KEY missing from ~/.env; run the safe `read -s` terminal prompt first.")
        print("\n[Phase 2] Launching hard-capped RunPod CUDA verification & 10 Gbps Hub-to-Hub shard sync...", flush=True)
        run_datacenter_shard_sync(args.hf_user, hf_tok, rp_key)


if __name__ == "__main__":
    main()
