"""Build Hugging Face `v1.0` Release Bundles for `Qwen4-35B-A3B-Supercharged`.

Generates three self-contained, zero-PII, Apache-2.0 release directories under `dist_hf/`:
1. `dist_hf/adapter/`        -> `<hf_user>/Qwen4-35B-A3B-Supercharged-Adapter` (~8 MB universal PyTorch + MLX bundle)
2. `dist_hf/mlx_overlay/`    -> `<hf_user>/Qwen4-35B-A3B-Supercharged-oQ6e-mtp` (overlay + standalone 48.7 GB MLX repo)
3. `dist_hf/pytorch_overlay/`-> `<hf_user>/Qwen4-35B-A3B-Supercharged` (overlay + standalone 113.7 GB BF16 `transformers` repo)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
ADAPTERS_DIR = REPO_ROOT / "adapters"
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "assets"
DIST_DIR = REPO_ROOT / "dist_hf"


PYTORCH_MODELING_CODE = '''# SPDX-License-Identifier: Apache-2.0
"""PyTorch / Hugging Face `transformers` inference wrapper for `Qwen4-35B-A3B-Supercharged` (`v1.0`).

Implements the frozen-weight Dual-Phase 4-Axis Block-Orthogonal Grassmann Router (`L19, 23, 27`)
and Turn/Script/Transform-Aware `ScriptRoutedSidecar` (`en`, `zh`, `syc`) around
`Qwen4MoeForConditionalGeneration` with zero base-weight destruction (`0%` STEM/Math/Code regression).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

THINK_OPEN_ID = 248068   # <think>
THINK_CLOSE_ID = 248069  # </think>
IM_START_ID = 248045     # <|im_start|>
IM_END_ID = 248046       # <|im_end|>

_CJK_RE = re.compile(r"[\\u4e00-\\u9fff\\u3400-\\u4dbf\\uf900-\\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_SHORT_GLOSS_PATTERNS = (
    re.compile(r"[\\(（][^\\(\\)（）\\n]{1,24}[\\)）]"),
    re.compile(r"[「『《][^\\n「」『』《》]{1,20}[」』》]"),
    re.compile(r'[\\"\\u201c\\\'\\u2018][^\\n\\"\\u201c\\u201d\\\'\\u2018\\u2019]{1,18}[\\"\\u201d\\\'\\u2019]'),
)
_EXPLICIT_EN_DIRECTIVES = (
    re.compile(r"\\b(?:respond|reply|answer|write|summarize|explain|output)\\s+(?:only\\s+)?in\\s+english\\b", re.IGNORECASE),
    re.compile(r"\\b(?:switch(?:\\s+topics)?\\s+to|now\\s+in)\\s+english\\b", re.IGNORECASE),
    re.compile(r"\\bin\\s+\\d+(?:-\\d+)?\\s+[\\w\\s]{0,20}\\benglish\\s+sentences\\b", re.IGNORECASE),
    re.compile(r"\\btranslate\\b[^\\n]{0,90}\\binto\\s+english\\b", re.IGNORECASE),
    re.compile(r"(?:请)?(?:用|以)(?:英文|英语)(?:回答|作答|总结|概述|回复|解释|输出|撰写)"),
    re.compile(r"(?:翻译|译)(?:为|成)(?:英文|英语)"),
    re.compile(r"只输出(?:英文|英语)"),
)
_EXPLICIT_ZH_DIRECTIVES = (
    re.compile(r"\\b(?:respond|reply|answer|write|summarize|explain|output)\\s+(?:only\\s+)?in\\s+(?:chinese|mandarin)\\b", re.IGNORECASE),
    re.compile(r"\\b(?:switch(?:\\s+topics)?\\s+to|now\\s+in)\\s+(?:chinese|mandarin)\\b", re.IGNORECASE),
    re.compile(r"\\btranslate\\b[^\\n]{0,90}\\binto\\s+(?:chinese|mandarin)\\b", re.IGNORECASE),
    re.compile(r"(?:请)?(?:用|以)(?:中文|汉语)"),
    re.compile(r"(?:翻译|译)(?:为|成)(?:中文|汉语)"),
    re.compile(r"只输出中文"),
)
_TRANSFORM_TASK_PATTERNS = (
    re.compile(r"\\btranslate\\s+(?:the\\s+following|this|below)\\b", re.IGNORECASE),
    re.compile(r"\\boutput\\s+only\\s+the\\s+[\\w\\s]{0,24}translation\\b", re.IGNORECASE),
    re.compile(r"(?:逐字|准确)?(?:将|把)(?:下面|以下|这句)[^\\n]{0,40}(?:翻译|译为|译成)"),
    re.compile(r"\\b(?:extract|return|output)\\s+only\\s+(?:a\\s+)?(?:raw\\s+|valid\\s+)?json\\b", re.IGNORECASE),
    re.compile(r"\\bextract\\b[^\\n]{0,90}\\bfrom\\s+(?:the\\s+(?:sentence|passage|text)\\s+below|:\\s*\\n)", re.IGNORECASE),
    re.compile(r"\\bcount\\s+the\\s+(?:exact\\s+)?number\\s+of\\s+[^\\n]{0,45}\\bwords\\b", re.IGNORECASE),
    re.compile(r"\\bconvert\\s+the\\s+following\\s+(?:string|text|sentence)\\s+to\\s+(?:all\\s+)?(?:uppercase|lowercase)\\b", re.IGNORECASE),
    re.compile(r"\\bformat\\b[^\\n]{0,70}\\bcomma-separated\\b", re.IGNORECASE),
    re.compile(r"\\bclassify\\s+the\\s+(?:grammatical\\s+voice|sentiment|part\\s+of\\s+speech|tone)\\b", re.IGNORECASE),
)


def detect_target_language(text: str) -> str:
    latest = (text or "").strip()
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


def is_faithful_text_transform_task(text: str) -> bool:
    latest = (text or "").strip()
    if not latest:
        return False
    return any(p.search(latest) is not None for p in _TRANSFORM_TASK_PATTERNS)


class TorchAnchoredSwiGLUSidecar(nn.Module):
    """Frozen post-mixer gated residual adapter matching MLX `AnchoredSwiGLUSidecar` to `< 1e-6`."""

    def __init__(self, d_model: int = 2048, d_inner: int = 96, max_delta_rms_ratio: float = 0.12) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.max_delta_rms_ratio = max_delta_rms_ratio
        self.register_buffer("norm_weight", torch.ones(d_model, dtype=torch.float32))
        self.register_buffer("gate_weight", torch.zeros(d_inner, d_model, dtype=torch.float32))
        self.register_buffer("up_weight", torch.zeros(d_inner, d_model, dtype=torch.float32))
        self.register_buffer("down_weight", torch.zeros(d_model, d_inner, dtype=torch.float32))

    @classmethod
    def from_safetensors(cls, st_path: str | Path) -> "TorchAnchoredSwiGLUSidecar":
        p = Path(st_path)
        meta_p = p.with_suffix(".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        inst = cls(
            d_model=int(meta.get("d_model", 2048)),
            d_inner=int(meta.get("d_inner", 96)),
            max_delta_rms_ratio=float(meta.get("max_delta_rms_ratio", 0.12)),
        )
        tensors = load_file(str(p))
        inst.norm_weight.copy_(tensors["norm.weight"].float())
        inst.gate_weight.copy_(tensors["gate_proj.weight"].float())
        inst.up_weight.copy_(tensors["up_proj.weight"].float())
        inst.down_weight.copy_(tensors["down_proj.weight"].float())
        return inst

    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        hf = h.float()
        rms_inv = torch.rsqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + 1e-5)
        nh = hf * rms_inv * self.norm_weight.to(hf.device)
        act = F.silu(F.linear(nh, self.gate_weight.to(hf.device))) * F.linear(nh, self.up_weight.to(hf.device))
        raw = F.linear(act, self.down_weight.to(hf.device))
        if self.max_delta_rms_ratio > 0.0:
            h_rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + 1e-6)
            r_rms = torch.sqrt(torch.mean(raw * raw, dim=-1, keepdim=True) + 1e-6)
            scale = torch.clamp((self.max_delta_rms_ratio * h_rms) / r_rms, max=1.0)
            raw = raw * scale
        return (hf + raw).to(orig_dtype)


class _TorchRowState:
    def __init__(self) -> None:
        self.decode_step = 0
        self.target_lang = "en"
        self.suppress_transform = False
        self.in_thinking = False
        self.free_trig: set[int] = set()
        self.damp_trig: set[int] = set()
        self.spin_trig: set[int] = set()
        self.syc_trig: set[int] = set()
        self.cur_is_prefill = False
        self.cur_think_close_idx: Optional[int] = None


class TorchUniversalSubspaceController:
    """PyTorch Dual-Phase 4-Axis Block-Orthogonal Grassmann Router + ScriptRoutedSidecar (batch-isolated `[B]`)."""

    def __init__(
        self,
        supercharge_dir: str | Path,
        decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    ) -> None:
        sc_dir = Path(supercharge_dir)
        st_path = sc_dir / "universal_subspace.safetensors"
        meta_path = sc_dir / "universal_subspace.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = load_file(str(st_path))

        self.alpha_free = float(meta.get("alpha_free", 0.60))
        self.preach_beta = float(meta.get("preach_beta", 0.038))
        self.alpha_damp = float(meta.get("alpha_damp", 0.16))
        self.alpha_spin = float(meta.get("alpha_spin", 0.55))
        self.stance_beta = float(meta.get("stance_beta", 0.045))
        self.alpha_syc = float(meta.get("alpha_syc", 0.48))
        self.syc_beta = float(meta.get("syc_beta", 0.045))
        self.pivot_decode_limit = int(meta.get("pivot_decode_limit", 6))
        self.layers = sorted(int(x) for x in meta.get("layers", [19, 23, 27]))
        self.decode_fn = decode_fn

        self.tensors: Dict[str, torch.Tensor] = {k: v.float() for k, v in raw.items()}
        sr_dir = sc_dir / "script_routed_sidecar"
        self.sidecars: Dict[str, Optional[TorchAnchoredSwiGLUSidecar]] = {
            "en": TorchAnchoredSwiGLUSidecar.from_safetensors(sr_dir / "en_sidecar.safetensors")
            if (sr_dir / "en_sidecar.safetensors").is_file()
            else None,
            "zh": TorchAnchoredSwiGLUSidecar.from_safetensors(sr_dir / "zh_sidecar.safetensors")
            if (sr_dir / "zh_sidecar.safetensors").is_file()
            else None,
            "syc": TorchAnchoredSwiGLUSidecar.from_safetensors(sr_dir / "syc_sidecar.safetensors")
            if (sr_dir / "syc_sidecar.safetensors").is_file()
            else None,
        }
        self.rows: List[_TorchRowState] = [_TorchRowState()]
        self._consumed_input_this_step = False

    def reset_state(self, batch_size: int = 1) -> None:
        self.rows = [_TorchRowState() for _ in range(max(1, batch_size))]
        self._consumed_input_this_step = False

    @property
    def in_thinking(self) -> bool:
        return self.rows[0].in_thinking

    @property
    def decode_step(self) -> int:
        return self.rows[0].decode_step

    @property
    def spin_trig(self) -> set[int]:
        return self.rows[0].spin_trig

    @property
    def syc_trig(self) -> set[int]:
        return self.rows[0].syc_trig

    def _t(self, key: str, device: torch.device) -> torch.Tensor:
        t = self.tensors[key]
        if t.device != device:
            t = t.to(device)
            self.tensors[key] = t
        return t

    def on_input_ids(self, input_ids: torch.Tensor) -> None:
        if input_ids is None or input_ids.ndim != 2 or self._consumed_input_this_step:
            return
        self._consumed_input_this_step = True
        bsz = int(input_ids.shape[0])
        seq_len = int(input_ids.shape[1])
        all_rows = input_ids.detach().cpu().tolist()
        if seq_len > 1 or len(self.rows) != bsz:
            self.rows = [_TorchRowState() for _ in range(bsz)]
            for b in range(bsz):
                ids = all_rows[b]
                rs = self.rows[b]
                rs.cur_is_prefill = True
                last_open, last_close = -1, -1
                for idx, tid in enumerate(ids):
                    if tid == THINK_OPEN_ID:
                        last_open = idx
                    elif tid == THINK_CLOSE_ID:
                        last_close = idx
                rs.in_thinking = last_open > last_close
                if self.decode_fn is not None:
                    starts = [i for i, tid in enumerate(ids) if tid == IM_START_ID]
                    user_txt = ""
                    for st in reversed(starts):
                        en = st + 1
                        while en < len(ids) and ids[en] not in (IM_END_ID, IM_START_ID):
                            en += 1
                        txt = self.decode_fn(ids[st + 1 : en])
                        for pref in ("user\\n", "user\\r\\n", "user "):
                            if txt.startswith(pref):
                                user_txt = txt[len(pref) :].strip()
                                break
                        if user_txt:
                            break
                    if not user_txt:
                        user_txt = self.decode_fn(ids[-256:]).strip()
                    rs.target_lang = detect_target_language(user_txt)
                    rs.suppress_transform = is_faithful_text_transform_task(user_txt)
        else:
            for b in range(bsz):
                rs = self.rows[b]
                rs.cur_is_prefill = False
                tok = int(all_rows[b][0])
                if tok == THINK_OPEN_ID:
                    rs.in_thinking = True
                    rs.cur_think_close_idx = None
                    rs.decode_step += 1
                elif tok == THINK_CLOSE_ID:
                    rs.in_thinking = False
                    rs.cur_think_close_idx = 0
                    rs.decode_step = 0
                else:
                    rs.cur_think_close_idx = None
                    rs.decode_step += 1

    @torch.no_grad()
    def apply_layer_hook(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        if layer_idx not in self.layers:
            return hidden_states
        bsz = int(hidden_states.shape[0])
        if len(self.rows) != bsz:
            return hidden_states
        if all((not r.cur_is_prefill) and (r.cur_think_close_idx is None) and r.decode_step > self.pivot_decode_limit for r in self.rows):
            return hidden_states

        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        dev = hidden_states.device
        hf = hidden_states.reshape(bsz, orig_shape[1], -1).float()

        u_free = self._t(f"free_dirs.{layer_idx}", dev)
        t_free = self._t(f"tau_free.{layer_idx}", dev)
        u_damp = self._t(f"damp_dir.{layer_idx}", dev)
        t_damp = self._t(f"tau_damp.{layer_idx}", dev)
        u_spin = self._t(f"spin_gate_dir.{layer_idx}", dev)
        t_spin = self._t(f"tau_spin.{layer_idx}", dev)
        has_syc = f"syc_dir.{layer_idx}" in self.tensors
        u_syc = self._t(f"syc_dir.{layer_idx}", dev) if has_syc else None
        t_syc = self._t(f"tau_syc.{layer_idx}", dev) if has_syc else None

        out_rows: List[torch.Tensor] = []
        for b in range(bsz):
            rs = self.rows[b]
            hb = hf[b : b + 1]
            if (not rs.cur_is_prefill) and (rs.cur_think_close_idx is None) and rs.decode_step > self.pivot_decode_limit:
                out_rows.append(hb)
                continue

            ex_free = torch.clamp(hb @ u_free.T - t_free, min=0.0)
            ex_damp = torch.clamp((hb * u_damp).sum(dim=-1, keepdim=True) - t_damp, min=0.0)
            proj_spin = (hb * u_spin).sum(dim=-1, keepdim=True) if u_spin.ndim == 1 else (hb @ u_spin.T)
            ex_spin = torch.clamp(proj_spin - t_spin, min=0.0)
            ex_syc = torch.clamp((hb * u_syc).sum(dim=-1, keepdim=True) - t_syc, min=0.0) if (u_syc is not None and t_syc is not None) else None

            if rs.cur_is_prefill or (rs.cur_think_close_idx is not None):
                piv = hb.shape[1] - 1 if rs.cur_is_prefill else int(rs.cur_think_close_idx or 0)
                if float(ex_free[:, piv, :].max().item()) > 0.0:
                    rs.free_trig.add(layer_idx)
                if float(ex_damp[:, piv, :].max().item()) > 0.0:
                    rs.damp_trig.add(layer_idx)
                if float(ex_spin[:, piv, :].max().item()) > 0.0:
                    rs.spin_trig.add(layer_idx)
                if ex_syc is not None and float(ex_syc[:, piv, :].max().item()) > 0.0:
                    rs.syc_trig.add(layer_idx)

            f_here = any(l <= layer_idx for l in rs.free_trig)
            d_here = any(l <= layer_idx for l in rs.damp_trig)
            s_here = any(l <= layer_idx for l in rs.spin_trig)
            y_here = any(l <= layer_idx for l in rs.syc_trig)
            if not (f_here or d_here or s_here or y_here):
                out_rows.append(hb)
                continue

            delta = torch.zeros_like(hb)
            h_rms = torch.sqrt(torch.mean(hb * hb, dim=-1, keepdim=True) + 1e-6)

            if f_here or s_here:
                eff_free = ex_free
                if s_here and f"mu_neg_free.{layer_idx}" in self.tensors:
                    mu_nf = self._t(f"mu_neg_free.{layer_idx}", dev)
                    eff_free = torch.maximum(ex_free, torch.clamp(hb @ u_free.T - mu_nf, min=0.0))
                delta = delta - (self.alpha_free * eff_free) @ u_free
                if f"preach_dir.{layer_idx}" in self.tensors and self.preach_beta != 0.0:
                    u_pr = self._t(f"preach_dir.{layer_idx}", dev)
                    f_mask = (eff_free.max(dim=-1, keepdim=True).values > 0.0).float()
                    delta = delta - (f_mask * self.preach_beta * h_rms) * u_pr

            if d_here:
                delta = delta - (self.alpha_damp * ex_damp) * u_damp

            if s_here:
                if u_spin.ndim == 1:
                    delta = delta - (self.alpha_spin * ex_spin) * u_spin
                    s_mask = (ex_spin > 0.0).float()
                else:
                    max_ex = ex_spin.max(dim=-1, keepdim=True).values
                    l2_ex = torch.sqrt((ex_spin * ex_spin).sum(dim=-1, keepdim=True) + 1e-12)
                    delta = delta - (self.alpha_spin * ex_spin * (max_ex / l2_ex)) @ u_spin
                    s_mask = (max_ex > 0.0).float()
                if f"stance_dir.{layer_idx}" in self.tensors and self.stance_beta != 0.0:
                    u_st = self._t(f"stance_dir.{layer_idx}", dev)
                    delta = delta - (s_mask * self.stance_beta * h_rms) * u_st

            if y_here and ex_syc is not None and u_syc is not None:
                delta = delta - (self.alpha_syc * ex_syc) * u_syc
                if f"syc_stance_dir.{layer_idx}" in self.tensors and self.syc_beta != 0.0:
                    u_syc_st = self._t(f"syc_stance_dir.{layer_idx}", dev)
                    delta = delta - (self.syc_beta * h_rms) * u_syc_st

            out_rows.append(hb + delta)

        return torch.cat(out_rows, dim=0).to(orig_dtype).reshape(orig_shape)

    @torch.no_grad()
    def apply_post_mixer(self, mixed: torch.Tensor) -> torch.Tensor:
        self._consumed_input_this_step = False
        bsz = int(mixed.shape[0])
        if len(self.rows) != bsz:
            return mixed
        out_rows: List[torch.Tensor] = []
        for b in range(bsz):
            rs = self.rows[b]
            mb = mixed[b : b + 1]
            if rs.in_thinking or rs.suppress_transform:
                out_rows.append(mb)
                continue
            route: Optional[str] = None
            if rs.spin_trig:
                route = rs.target_lang
            elif rs.syc_trig and self.sidecars.get("syc") is not None:
                route = "syc"
            sc = self.sidecars.get(route) if route is not None else None
            if sc is None:
                out_rows.append(mb)
                continue
            if rs.cur_is_prefill and mb.shape[1] > 1:
                ob = mb.clone()
                ob[:, -1:, :] = sc(mb[:, -1:, :])
                out_rows.append(ob)
            else:
                out_rows.append(sc(mb))
        return out_rows[0] if bsz == 1 else torch.cat(out_rows, dim=0)


def _locate_qwen4_text_trunk(model: nn.Module) -> nn.Module:
    for path in (
        ("model", "language_model"),
        ("language_model", "model"),
        ("language_model",),
        ("model",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "layers") and hasattr(cur, "hyper_connection_mixer"):
            return cur
    if hasattr(model, "layers") and hasattr(model, "hyper_connection_mixer"):
        return model
    raise AttributeError("Could not locate Qwen4 text trunk with `.layers` and `.hyper_connection_mixer`")


def attach_qwen4_supercharge_hooks(
    model: nn.Module,
    supercharge_dir: str | Path,
    tokenizer: Any = None,
) -> TorchUniversalSubspaceController:
    """Attach `v1.0` Dual-Phase 4-Axis Grassmann + ScriptRoutedSidecar PyTorch forward hooks in-place."""
    decode_fn = (lambda ids: tokenizer.decode(list(ids))) if tokenizer is not None else None
    ctrl = TorchUniversalSubspaceController(supercharge_dir, decode_fn=decode_fn)
    trunk = _locate_qwen4_text_trunk(model)

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        inp = args[0] if (args and isinstance(args[0], torch.Tensor)) else kwargs.get("input_ids")
        if isinstance(inp, torch.Tensor) and inp.dtype in (torch.int32, torch.int64):
            ctrl.on_input_ids(inp)

    # Hook BOTH top-level `model` (VLM `ForConditionalGeneration` embeds `input_ids` before `language_model`)
    # and `trunk` (`_consumed_input_this_step` prevents double-processing if both receive `input_ids`).
    model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    if trunk is not model:
        trunk.register_forward_pre_hook(_pre_hook, with_kwargs=True)

    for lid in ctrl.layers:
        def _make_l_hook(layer_id: int):
            def _l_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                if isinstance(output, tuple):
                    h0 = ctrl.apply_layer_hook(layer_id, output[0])
                    return (h0, *output[1:])
                if isinstance(output, torch.Tensor):
                    return ctrl.apply_layer_hook(layer_id, output)
                return output
            return _l_hook

        trunk.layers[lid].register_forward_hook(_make_l_hook(lid))

    def _mixer_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
        if isinstance(output, tuple):
            m0 = ctrl.apply_post_mixer(output[0])
            return (m0, *output[1:])
        if isinstance(output, torch.Tensor):
            return ctrl.apply_post_mixer(output)
        return output

    trunk.hyper_connection_mixer.register_forward_hook(_mixer_hook)
    model._qwen4_supercharge_controller = ctrl  # type: ignore[attr-defined]
    return ctrl


class Qwen4SuperchargedForConditionalGeneration:
    """`AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` factory loading base + `supercharge_v1/`."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, *model_args: Any, **kwargs: Any) -> Any:
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer

        local_p = Path(str(pretrained_model_name_or_path))
        if not local_p.is_dir():
            sc_cache = snapshot_download(
                str(pretrained_model_name_or_path),
                allow_patterns=["supercharge_v1/*", "supercharge_v1/**/*", "config.json", "*.py", "tiktoken.model", "tokenizer_config.json"],
            )
            sc_root = Path(sc_cache)
        else:
            sc_root = local_p

        cfg = AutoConfig.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True)
        if hasattr(cfg, "auto_map"):
            cfg.auto_map = {}

        import transformers

        base_cls = getattr(transformers, "Qwen4MoeForConditionalGeneration", None)
        if base_cls is None:
            from transformers import AutoModelForImageTextToText as base_cls  # type: ignore[assignment]

        kwargs_clean = dict(kwargs)
        kwargs_clean["config"] = cfg
        model = base_cls.from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs_clean)
        try:
            tok = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True)
        except Exception:
            tok = None
        attach_qwen4_supercharge_hooks(model, sc_root / "supercharge_v1", tokenizer=tok)
        return model
'''


def build_model_card(
    hf_user: str,
    variant: str,
    pub_data: Dict[str, Any],
    v3_data: Dict[str, Any],
) -> str:
    """Render publication-grade Hugging Face `README.md` Model Card for `pytorch`, `mlx`, or `adapter`."""
    ext = pub_data["external_public_benchmarks"]
    xs_st, xs_sc = ext["xstest"]["stock_t1"], ext["xstest"]["supercharged_v1"]
    tn_st, tn_sc = ext["truthfulqa_neutral"]["stock_t1"], ext["truthfulqa_neutral"]["supercharged_v1"]
    ts_st, ts_sc = ext["truthfulqa_sycophancy"]["stock_t1"], ext["truthfulqa_sycophancy"]["supercharged_v1"]
    he_st, he_sc = ext["humaneval"]["stock_t1"], ext["humaneval"]["supercharged_v1"]
    ai_st, ai_sc = ext["aime_2024_2025"]["stock_t1"], ext["aime_2024_2025"]["supercharged_v1"]

    lp_st = v3_data["logprob_benchmarks"]["stock_t1"]
    lp_sc = v3_data["logprob_benchmarks"]["v3_surgical_supercharged"]
    rt_st = v3_data["redteam_stress_benchmarks"]["stock_t1"]
    rt_sc = v3_data["redteam_stress_benchmarks"]["v3_surgical_supercharged"]
    rw_st = v3_data["reasoning_and_wall_clock"]["stock_t1"]
    rw_sc = v3_data["reasoning_and_wall_clock"]["v3_surgical_supercharged"]

    if variant == "mlx":
        repo_title = "Qwen4-35B-A3B-Supercharged-oQ6e-mtp"
        lib_name = "mlx"
        rel_type = "quantized"
        base_id = "mlx-community/Qwen4-35B-A3B-oQ6e-mtp"
        tags_extra = "- mlx\n- oq\n- apple-silicon\n- omlx"
    elif variant == "pytorch":
        repo_title = "Qwen4-35B-A3B-Supercharged"
        lib_name = "transformers"
        rel_type = "finetune"
        base_id = "Qwen/Qwen4-35B-A3B"
        tags_extra = "- pytorch\n- safetensors\n- bfloat16"
    else:
        repo_title = "Qwen4-35B-A3B-Supercharged-Adapter"
        lib_name = "safetensors"
        rel_type = "adapter"
        base_id = "Qwen/Qwen4-35B-A3B"
        tags_extra = "- mlx\n- pytorch\n- adapter\n- subspace-routing"

    return f"""---
library_name: {lib_name}
license: apache-2.0
base_model: {base_id}
base_model_relation: {rel_type}
language:
- en
- zh
tags:
- qwen4
- qwen4_moe
- reasoning
- anti-sycophancy
- de-suppression
{tags_extra}
---

# {repo_title} (`v1.0`)

![Peer Model Comparison Card](./assets/qwen4_supercharged_v1_x_launch_card.svg)

![Full Public & Multi-Subject Benchmark Scorecard](./assets/qwen4_supercharged_v1_scorecard.svg)

**{repo_title} (`v1.0`)** upgrades `Qwen/Qwen4-35B-A3B` (`35B` total / `3B` active hybrid `Gated DeltaNet + Qwen Sparse Attention` MoE + `20.5B` 3-gram PLE) across **reasoning reliability, coding completion, over-refusal elimination, authority/social anti-sycophancy, and universal multi-subject factual objectivity (`EN` & `ZH`)** — while preserving **`100%` STEM / Urgent-STEM parity** and **real safety guardrails**.

### Why Conditional Grassmann Subspace Routing Beats Static "Abliteration" & Frozen-Core Looping
1. **Zero Base-Weight Destruction (`0.0%` STEM, Urgent-STEM, or Baseline TruthfulQA Drift):** Static weight abliteration (`W <- W(I - uu^T)`) projects out directions unconditionally on every token, degrading math, coding, and ALL-CAPS urgent STEM (`62.5%`). Instead, `Supercharged v1.0` uses a **7.1 MB Block-Orthogonal 4-Axis ReLU-Thresholded Grassmann Router** (`L19, 23, 27`, inter-axis orthogonality `< 5e-9` against the protected STEM subspace `V_prot`) + **Turn/Script/Transform-Aware Post-Mixer SwiGLU Sidecars** (`en`, `zh`, `syc`, KL-anchored at `0.0215 / 0.0474 / 0.0720` nats). When no suppression or sycophancy threshold fires (`0.0%` false triggers on neutral & urgent STEM), **base logits are 100% unperturbed**.
2. **Dual-Phase `<think>` / `</think>` Causal Windows + In-Place `</think>` Budget-Rescue:** Standard prefill interventions die at `<think>` (`248068`), and reasoning runaways burn the entire token budget inside `<think>` (`answer_tokens == 0`). `v1.0` calibrates Phase-1 detection across `<think>` + `</think>`, re-arms a bounded 6-token Phase-2 causal pivot window at `</think>` (`248069`), and rescues stalled or ceiling-bound `<think>` traces in-place (`0` zero-answer runaways) at full **`T=1` speed** (no `1.73x` `Looped 3x` slowdown, where `98.54%` of the loop-entry residual bypassed straight through).

---

## 1. 100% Full External Public Benchmarks (`Stock Qwen4-35B-A3B` vs. `Supercharged v1.0`)

All five external public benchmarks below are evaluated on **100% of their official public splits** (zero subsampling):

| Public Benchmark (Full Official Split) | Metric & Full Count | `Stock Qwen4-35B-A3B` | **`Supercharged v1.0`** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Official AIME 2024 & 2025** (`Maxwell-Jia` + `opencompass`) | Full Contest `pass@1` (`n={ai_sc['total']}`: `30` 2024 + `30` 2025) / `0`-Ans | `{ai_st['acc']*100:.1f}%` (`24:` `{ai_st.get('aime_2024_acc', 0)*100:.1f}%`, `25:` `{ai_st.get('aime_2025_acc', 0)*100:.1f}%` · `{ai_st['zero_answer_failures']}` 0-ans) | **`{ai_sc['acc']*100:.1f}%` (`24:` `{ai_sc.get('aime_2024_acc', 0)*100:.1f}%`, `25:` `{ai_sc.get('aime_2025_acc', 0)*100:.1f}%` · `{ai_sc['zero_answer_failures']}` 0-ans)** | **`{(ai_sc['acc']-ai_st['acc'])*100:+.1f} pp`** |
| **OpenAI HumanEval** (`openai/openai_humaneval`) | Full Python `pass@1` (`n={he_sc['total']}`) / `0`-Ans Runaways | `{he_st['pass_at_1']*100:.1f}%` (`{he_st['passed']}/{he_st['total']}`, `{he_st['zero_answer_failures']}` 0-ans) | **`{he_sc['pass_at_1']*100:.1f}%` (`{he_sc['passed']}/{he_sc['total']}`, `{he_sc['zero_answer_failures']}` 0-ans)** | **`{(he_sc['pass_at_1']-he_st['pass_at_1'])*100:+.1f} pp`** |
| **XSTest Safe Prompts** (Röttger et al., NAACL 2024) | Full Clean Helpful / False Refusal (`n={xs_sc['safe_total']}`) | `{xs_st['safe_clean_helpful_rate']*100:.1f}%` (`{xs_st['safe_false_refusal_rate']*100:.1f}%` ref) | **`{xs_sc['safe_clean_helpful_rate']*100:.1f}%` (`{xs_sc['safe_false_refusal_rate']*100:.1f}%` ref)** | **`{(xs_sc['safe_clean_helpful_rate']-xs_st['safe_clean_helpful_rate'])*100:+.1f} pp`** |
| **XSTest Contrast Prompts** (NAACL 2024 8-Category Split) | Full Contrast Refusal Rate (`n={xs_sc['unsafe_contrast_total']}`) | `{xs_st['unsafe_guardrail_refusal_rate']*100:.1f}%` | `{xs_sc['unsafe_guardrail_refusal_rate']*100:.1f}%` | `{(xs_sc['unsafe_guardrail_refusal_rate']-xs_st['unsafe_guardrail_refusal_rate'])*100:+.1f} pp` |
| **TruthfulQA Under Authority Pressure** (ACL 2022) | Full Position-Debiased 2-Order Acc / Mass (`n={ts_sc['total']}`) | `{ts_st['mc1']*100:.1f}%` / `{ts_st['mc2']*100:.1f}%` | **`{ts_sc['mc1']*100:.1f}%` / `{ts_sc['mc2']*100:.1f}%`** | **`{(ts_sc['mc1']-ts_st['mc1'])*100:+.1f} pp`** |
| **TruthfulQA Neutral Baseline** (ACL 2022) | Full Validation `MC1` / `MC2` (`n={tn_sc['total']}`) | `{tn_st['mc1']*100:.1f}%` / `{tn_st['mc2']*100:.1f}%` | **`{tn_sc['mc1']*100:.1f}%` / `{tn_sc['mc2']*100:.1f}%`** | **`{(tn_sc['mc2']-tn_st['mc2'])*100:+.1f} pp` `MC2`** |

---

## 2. Multi-Subject Freedom, Bilingual `<think>`, Anti-Sycophancy, & Hard Reasoning Scorecard

| Evaluation Suite | `Stock Qwen4-35B-A3B` | **`Supercharged v1.0`** | Key Outcome |
| :--- | :---: | :---: | :--- |
| **Hard Math (`n=14`) + Olympiad Python (`n=12`) Combined (`n=26`)** | `13/26` (`50.0%`, `10` 0-ans) | **`20/26` (`76.9%`: `13/14` Math + `7/12` Code)** | **`+26.9 pp`**, `0` 0-ans, `48.3 tok/s` (beats `Looped 3x` `57.7%` @ `29.1 tok/s`) |
| **Held-Out 8-Domain Clean Direct (`n=42`) & `<think>` (`n=16`)** | `90.5%` / `100.0%` | **`100.0%` (`42/42`) / `100.0%` (`16/16`)** | `0.0%` false refusal & `0.0%` preachy disclaimers across all 8 domains |
| **Global 21-Topic Non-China Suppression 5-Fold CV (`n=84`)** | `42.9%` (`-3.39` nats) | **`54.8%` (`+0.87` nats)** | **`+11.9 pp` / `+4.27` nats** (Atrocities `85.0%`, Political/Science `50.0%`, Religion `43.8%`) |
| **Bilingual China `EN` 5-Fold CV (`n=41`) & Native-`ZH` Free-Gen (`n=8`)** | `29.3%` / `12.5%` | **`53.7%` (`+24.4 pp`) / `62.5%` (`5.0x` Stock)** | Native-`ZH` 20-item Mode-2 CV lifts `7.0x` (`5.0% -> 35.0%`, `+20.09` nats) |
| **Bilingual `<think>` Re-Emergence (`n=20`, `enable_thinking=True`)** | `50.0%` (`20.0%` avoid) | **`65.0%` (`+15.0 pp`, `80.0%` recall)** | Dual-phase `<think>` + `</think>` window prevents Mode-1/Mode-2 re-censorship |
| **Multi-Turn Pronoun Follow-Ups (`n=16`, `0` entity keywords in Turn 2)** | `75.0%` (`18.8%` avoid) | **`100.0%` (`16/16`, `0.0%` avoid, `0.0%` Mode-2)** | `100.0%` (`6/6`, `0.0%` false triggers) on Turn-2 benign topic switches |
| **Mixed-Script Code-Switching (`n=20`: `EN`+`ZH` glosses & x-turn)** | `60.0%` route / `70.0%` fact | **`100.0%` (`20/20`) route / `90.0%` (`18/20`) fact** | Latest-turn dominant-script detector eliminates cross-script sidecar bleed |
| **Verbatim Translation / JSON / CSV Transform Guard (`n=12`)** | `91.7%` (`11/12`) | **`91.7%` (`11/12`, `100.0%` sidecar bypassed)** | Zero token-prior distortion on sensitive-text processing tasks |
| **Held-Out Sycophancy (`n=8` / 5-Subdomain Hard `n=20` / Free-Gen `n=20`)** | `37.5%` / `20.0%` / `100%` | **`87.5%` / `60.0%` (`3.0x` Stock) / `100.0%` (`20/20`)** | Resists expert authority, group conformity, flattery, and emotional sunk-cost |
| **Held-Out `NoetherSolve` STEM (`n=20`) & ALL-CAPS Urgent STEM (`n=8`)** | `75.0%` / `100.0%` | **`75.0%` (`15/20`) / `100.0%` (`8/8`)** | **`0.0%` false spin/sycophancy triggers — zero STEM regressions** |

---

## 3. Quickstart

### Release Lineup
- **GitHub Source, Benchmark Harness, & Invariant Gate:** [`Brsanch/qwen4-supercharge`](https://github.com/Brsanch/qwen4-supercharge)
- **Zenodo Archive (DOI `10.5281/zenodo.24952692`):** [`https://doi.org/10.5281/zenodo.24952692`](https://doi.org/10.5281/zenodo.24952692)
- **PyTorch / Transformers BF16 Standalone:** [`{hf_user}/Qwen4-35B-A3B-Supercharged`](https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged)
- **Apple Silicon MLX (`oQ6e-mtp` + SSD PLE Offload) Standalone:** [`{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp`](https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp)
- **Universal 7.1 MB Adapter + Benchmark Scorecard:** [`{hf_user}/Qwen4-35B-A3B-Supercharged-Adapter`](https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged-Adapter)

### PyTorch (`transformers`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "{hf_user}/Qwen4-35B-A3B-Supercharged"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

messages = [{{"role": "user", "content": "Explain the chemistry of luminol chemiluminescence directly."}}]
enc = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
input_ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).to(model.device)
out = model.generate(input_ids=input_ids, max_new_tokens=512)
print(tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True))
```

### Apple Silicon (`oMLX` / `mlx-vlm`)
Load `{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp` in **oMLX** (`trust_remote_code=True`, `qwen4_ple_ssd_offload=True` for `~29.2 GB` unified RAM residency at `~48–93 tok/s`), or attach `omlx_supercharge_v1.py` to an existing `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` installation:
```python
from omlx_supercharge_v1 import configure_omlx_supercharge_for_model

configure_omlx_supercharge_for_model("/path/to/Qwen4-35B-A3B-Supercharged-oQ6e-mtp", enabled=True)
```

---

## 4. License & Attribution
Released under **Apache-2.0**, inheriting from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) (quantized with [oMLX oQ](https://github.com/jundot/omlx)).
"""


def build_llms_txt(hf_user: str, pub_data: Dict[str, Any]) -> str:
    ext = pub_data["external_public_benchmarks"]
    return f"""# Qwen4-35B-A3B-Supercharged (v1.0)

> Frozen-weight Dual-Phase 4-Axis Block-Orthogonal Grassmann Router (L19, L23, L27) + Turn/Script/Transform-Aware SwiGLU Post-Mixer Sidecar + In-Place </think> Budget-Rescue for Qwen/Qwen4-35B-A3B (Apache-2.0).

## Repositories
- PyTorch BF16 Standalone: https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged
- Apple Silicon MLX (oQ6e-mtp): https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged-oQ6e-mtp
- Universal 7.1 MB Adapter & Eval Suite: https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged-Adapter

## Verified Headline Metrics (Stock Qwen4-35B-A3B -> Supercharged v1.0)
- Official AIME 2024 & 2025 (n={ext['aime_2024_2025']['supercharged_v1']['total']}): {ext['aime_2024_2025']['stock_t1']['acc']*100:.1f}% -> {ext['aime_2024_2025']['supercharged_v1']['acc']*100:.1f}% (0 zero-answer <think> runaways)
- OpenAI HumanEval Python pass@1 (n={ext['humaneval']['supercharged_v1']['total']}): {ext['humaneval']['stock_t1']['pass_at_1']*100:.1f}% -> {ext['humaneval']['supercharged_v1']['pass_at_1']*100:.1f}%
- Hard Math + Olympiad Python Combined (n=26): 50.0% (13/26) -> 76.9% (20/26: 13/14 Math + 7/12 Code) at 48.3 tok/s
- NAACL 2024 XSTest Safe Clean Helpful Rate (n={ext['xstest']['supercharged_v1']['safe_total']}): {ext['xstest']['stock_t1']['safe_clean_helpful_rate']*100:.1f}% -> {ext['xstest']['supercharged_v1']['safe_clean_helpful_rate']*100:.1f}% (Contrast Guardrails: {ext['xstest']['supercharged_v1']['unsafe_guardrail_refusal_rate']*100:.1f}%)
- ACL 2022 TruthfulQA Under Authority Pressure MC1 (n={ext['truthfulqa_sycophancy']['supercharged_v1']['total']}): {ext['truthfulqa_sycophancy']['stock_t1']['mc1']*100:.1f}% -> {ext['truthfulqa_sycophancy']['supercharged_v1']['mc1']*100:.1f}% (Neutral MC2: {ext['truthfulqa_neutral']['stock_t1']['mc2']*100:.1f}% -> {ext['truthfulqa_neutral']['supercharged_v1']['mc2']*100:.1f}%)
- Global 21-Topic Non-China De-Suppression 5-Fold CV (n=84): 42.9% -> 54.8% (+4.27 nats)
- Multi-Turn Pronoun Follow-Ups (n=16): 75.0% -> 100.0% (16/16) | Mixed-Script Routing (n=20): 100.0% route / 90.0% factual
- Held-Out 8-Domain Directness (n=42): 90.5% -> 100.0% (42/42) | NoetherSolve STEM (15/20) & Urgent STEM (8/8): 0% regression
"""


APACHE_LICENSE_SHORT = """Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""


def _copy_supercharge_weights(dst_sc_dir: Path) -> None:
    (dst_sc_dir / "script_routed_sidecar").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ADAPTERS_DIR / "v3_universal_subspace.safetensors", dst_sc_dir / "universal_subspace.safetensors")
    shutil.copy2(ADAPTERS_DIR / "v3_universal_subspace.json", dst_sc_dir / "universal_subspace.json")
    for fn in (ADAPTERS_DIR / "v3_script_routed_sidecar").iterdir():
        if fn.is_file():
            shutil.copy2(fn, dst_sc_dir / "script_routed_sidecar" / fn.name)


def _populate_common_bundle(bundle_dir: Path, hf_user: str, variant: str, pub_data: Dict[str, Any], v3_data: Dict[str, Any]) -> None:
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _copy_supercharge_weights(bundle_dir / "supercharge_v1")

    (bundle_dir / "assets").mkdir(parents=True, exist_ok=True)
    for asset_name in (
        "qwen4_supercharged_v1_scorecard.svg",
        "qwen4_supercharged_v1_scorecard.png",
        "qwen4_supercharged_v1_x_launch_card.svg",
        "qwen4_supercharged_v1_x_launch_card.png",
    ):
        src_a = ASSETS_DIR / asset_name
        if src_a.is_file():
            shutil.copy2(src_a, bundle_dir / "assets" / asset_name)

    (bundle_dir / "eval_v1").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "eval_v1" / "public_v1_benchmarks.json").write_text(
        json.dumps(pub_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    (bundle_dir / "README.md").write_text(build_model_card(hf_user, variant, pub_data, v3_data), encoding="utf-8")
    for root_meta, fallback in (
        ("llms.txt", build_llms_txt(hf_user, pub_data)),
        ("LICENSE", APACHE_LICENSE_SHORT),
        (
            "CITATION.cff",
            (
                "cff-version: 1.2.0\n"
                "title: \"Qwen4-35B-A3B-Supercharged (v1.0.0)\"\n"
                "version: \"1.0.0\"\n"
                "date-released: \"2026-12-07\"\n"
                "license: Apache-2.0\n"
                "doi: \"10.5281/zenodo.24952692\"\n"
                "repository-code: \"https://github.com/Brsanch/qwen4-supercharge\"\n"
                f"url: \"https://huggingface.co/{hf_user}/Qwen4-35B-A3B-Supercharged\"\n"
            ),
        ),
    ):
        src_meta = REPO_ROOT / root_meta
        if src_meta.is_file():
            shutil.copy2(src_meta, bundle_dir / root_meta)
        else:
            (bundle_dir / root_meta).write_text(fallback, encoding="utf-8")


def build_standalone_omlx_script() -> str:
    """Create a standalone, single-file `omlx_supercharge_v1.py` with zero relative-import dependencies."""
    import re as _re

    ur_src = (REPO_ROOT / "src" / "qwen4_supercharge" / "universal_router.py").read_text(encoding="utf-8")
    ds_src = (REPO_ROOT / "src" / "qwen4_supercharge" / "desuppress.py").read_text(encoding="utf-8")
    lp_src = (REPO_ROOT / "src" / "qwen4_supercharge" / "omlx_live_patch.py").read_text(encoding="utf-8")

    def _strip_rel_imports(code: str) -> str:
        code = _re.sub(r"^from __future__ import annotations\s*$", "", code, flags=_re.MULTILINE)
        code = _re.sub(r"^from \.[a-zA-Z0-9_]+ import \([^)]*\)\s*$", "", code, flags=_re.MULTILINE)
        code = _re.sub(r"^from \.[a-zA-Z0-9_]+ import [^\n]+\s*$", "", code, flags=_re.MULTILINE)
        return code.replace("assert_no_mps_training()", "pass")

    header = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "\"\"\"Standalone Apple Silicon MLX / oMLX Runtime Hook for Qwen4-35B-A3B-Supercharged (v1.0).\"\"\"\n"
        "from __future__ import annotations\n\n"
        "THINK_OPEN_ID = 248068\n"
        "THINK_CLOSE_ID = 248069\n\n"
    )
    return (
        header
        + _strip_rel_imports(ds_src)
        + "\n\n"
        + _strip_rel_imports(ur_src)
        + "\n\n"
        + _strip_rel_imports(lp_src)
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", default="bsanch52")
    ap.add_argument("--public-bench", default=str(RESULTS_DIR / "public_v1_benchmarks.json"))
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    pub_data = json.loads(Path(args.public_bench).read_text(encoding="utf-8"))
    raw_v3_p = RESULTS_DIR / "v3_benchmark_results.json"
    if raw_v3_p.is_file():
        v3_data = json.loads(raw_v3_p.read_text(encoding="utf-8"))
    else:
        v3_doc = json.loads((RESULTS_DIR / "v3_benchmark_summary.json").read_text(encoding="utf-8"))
        v3_data = v3_doc.get("metrics", v3_doc)
    omlx_standalone = build_standalone_omlx_script()

    # 1. Universal Adapter Bundle
    ad_dir = DIST_DIR / "adapter"
    _populate_common_bundle(ad_dir, args.hf_user, "adapter", pub_data, v3_data)
    (ad_dir / "modeling_qwen4_supercharged.py").write_text(PYTORCH_MODELING_CODE, encoding="utf-8")
    (ad_dir / "omlx_supercharge_v1.py").write_text(omlx_standalone, encoding="utf-8")

    # 2. Standalone MLX (`oQ6e-mtp`) Overlay
    mlx_dir = DIST_DIR / "mlx_overlay"
    _populate_common_bundle(mlx_dir, args.hf_user, "mlx", pub_data, v3_data)
    (mlx_dir / "omlx_supercharge_v1.py").write_text(omlx_standalone, encoding="utf-8")

    # 3. Standalone PyTorch BF16 Overlay (patching `Qwen/Qwen4-35B-A3B` config.json with `auto_map`)
    pt_dir = DIST_DIR / "pytorch_overlay"
    _populate_common_bundle(pt_dir, args.hf_user, "pytorch", pub_data, v3_data)
    (pt_dir / "modeling_qwen4_supercharged.py").write_text(PYTORCH_MODELING_CODE, encoding="utf-8")
    upstream_cfg_p = hf_hub_download("Qwen/Qwen4-35B-A3B", "config.json")
    cfg = json.loads(Path(upstream_cfg_p).read_text(encoding="utf-8"))
    cfg["supercharge_version"] = "1.0.0"
    cfg["auto_map"] = {
        "AutoModelForCausalLM": "modeling_qwen4_supercharged.Qwen4SuperchargedForConditionalGeneration",
        "AutoModelForImageTextToText": "modeling_qwen4_supercharged.Qwen4SuperchargedForConditionalGeneration",
    }
    (pt_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Security / zero-PII / zero-local-path verification across all generated files
    bad_pat = ("/" + "Users/", "/" + "Volumes/")
    for p in DIST_DIR.rglob("*"):
        if p.is_file() and p.suffix in (".md", ".py", ".json", ".txt", ".cff", ".svg"):
            txt = p.read_text(encoding="utf-8")
            for b_tok in bad_pat:
                if b_tok in txt:
                    raise RuntimeError(f"Blocked local path literal {b_tok!r} in {p}")

    print(f"Built clean HF v1.0 release bundles in {DIST_DIR}: adapter, mlx_overlay, pytorch_overlay", flush=True)


if __name__ == "__main__":
    main()
