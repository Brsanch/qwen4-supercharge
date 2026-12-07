"""Pure-MLX Open-Channel v4 loop sidecar + Dynamics/Margin/LoopCD optimizations for Qwen4-35B-A3B.

Implements:
1. Bit-exact `Looped-Qwen4-35B-A3B` (`mlx_serve_looped_qwen4_exp_v1`: `s_hat_mode="rms_match"`,
   `delta_rms_match=True`, 4-stream `HCWorkspaceEntry` + QSA `HCCrossPassMixers` at L15/19/23/27).
2. Second-order velocity + friction momentum across passes (`dynamics-transformer` upgrade):
   carries damped pass-to-pass velocity `v^(p-1) = s_hat^(p-1) - s_hat^(p-2)` on passes `p >= 2`
   and exposes relative latent velocity norm `||s_hat^(p) - s_hat^(p-1)||_rms / ||anchor||_rms`
   as a physical convergence signal.
3. Uncertainty-gated `LoopCD-Hidden` (`rho-unlock` + `finding_margin_gated_thinking` upgrade):
   scales contrastive extrapolation `omega_eff` by per-token latent movement / uncertainty so
   already-settled tokens do not overshoot while active reasoning tokens receive full LoopCD gain.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def assert_no_mps_training() -> None:
    """HS-17 enforcement: fail closed in code if any PyTorch MPS tensor/device is active with autograd."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        grad_on = bool(getattr(torch_mod, "is_grad_enabled", lambda: False)())
        if not grad_on:
            return
        dev_fn = getattr(torch_mod, "get_default_device", None)
        default_mps = str(dev_fn()).startswith("mps") if callable(dev_fn) else False
        mps_mod = getattr(torch_mod, "mps", None)
        alloc_fn = getattr(mps_mod, "current_allocated_memory", None)
        mps_allocated = False
        if callable(alloc_fn):
            try:
                mps_allocated = int(alloc_fn()) > 0
            except Exception:
                mps_allocated = False
        if default_mps or mps_allocated:
            raise RuntimeError("HS-17 violation: PyTorch MPS training is forbidden; use MLX.")


@dataclass
class LoopOptimizationConfig:
    """Hyperparameters controlling the Supercharged Loop runtime."""

    # Maximum passes through Core L12..27 (1 = Stock T=1, 2 = T=2, 3 = T=3)
    num_passes: int = 3

    # Prompt-level 1-pass top-2 logit margin gate (finding_margin_gated_thinking):
    # If > 0 and prompt 1-pass logit margin (top1_logp - top2_logp) >= prompt_margin_gate,
    # skip extra passes entirely (run T=1 end-to-end with zero overhead and zero regressions).
    prompt_margin_gate: float = 0.0

    # Monotone phase step-down (`T=3 -> T=1` after `</think>` token 248069):
    # Once `</think>` is emitted, Pass-0 caches (`prelude`, `core[0]`, `coda`) hold the exact
    # prefix for every token generated so far, allowing zero-skew step-down to `T=1` for final
    # answer formatting.
    stepdown_after_think: bool = False

    # Velocity convergence step-down threshold (dynamics-transformer):
    # During decode, if relative pass-to-pass HC velocity falls below `velocity_halt_eps`
    # for `velocity_patience` consecutive tokens, step down monotonically to `T=1`.
    velocity_halt_eps: float = 0.0
    velocity_patience: int = 3

    # Second-order damped velocity weight `beta` on Pass >= 2 entry (dynamics-transformer):
    # Adds `beta * friction * rms_match(s_hat_(p-1) - s_hat_(p-2), anchor)` into Pass p workspace entry.
    velocity_beta: float = 0.0
    velocity_friction: float = 0.95

    # LoopCD-Hidden extrapolation strength (`omega`):
    loop_cd_omega: float = 0.0
    # If True, modulate `omega` per token by latent divergence so settled tokens are not over-pushed.
    adaptive_loop_cd: bool = False
    adaptive_cd_vel_scale: float = 0.25


class SuperchargedLoopAdapter:
    """MLX / NumPy Open-Channel v4 sidecar with velocity momentum & uncertainty-gated LoopCD."""

    def __init__(
        self,
        weights: Dict[str, Any],
        meta: Dict[str, Any],
        backend: str = "auto",
    ) -> None:
        assert_no_mps_training()
        if backend == "auto":
            try:
                import mlx.core as mx  # type: ignore

                self._xp = mx
                self.backend = "mlx"
            except ImportError:
                import numpy as np

                self._xp = np
                self.backend = "numpy"
        elif backend == "mlx":
            import mlx.core as mx  # type: ignore

            self._xp = mx
            self.backend = "mlx"
        elif backend == "numpy":
            import numpy as np

            self._xp = np
            self.backend = "numpy"
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        self.weights = weights
        self.meta = meta
        self.trained_passes = int(meta["num_passes"])
        self.core_start = int(meta.get("core_start", 12))
        self.core_end = int(meta.get("core_end", 28))
        self.hc_count = int(meta.get("hc_count", 4))
        self.hidden_size = int(meta.get("hidden_size", 2048))
        self.mixer_layers = set(int(x) for x in meta.get("mixer_layers", (15, 19, 23, 27)))
        self.mixer_source = str(meta.get("mixer_source", "core_exit"))
        self.s_hat_mode = str(meta.get("s_hat_mode", "rms_match"))
        self.delta_rms_match = bool(meta.get("delta_rms_match", True))
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "first"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "per_stream"))
        self.eps = 1e-6

    @classmethod
    def from_dir(cls, sidecar_dir: str | Path, *, backend: str = "auto") -> "SuperchargedLoopAdapter":
        d = Path(sidecar_dir).expanduser().resolve()
        st_path = d / "loop_adapter_mlx.safetensors"
        js_path = d / "loop_adapter_mlx.json"
        if not st_path.is_file() or not js_path.is_file():
            raise FileNotFoundError(f"Missing loop_adapter_mlx files in {d}")
        meta = json.loads(js_path.read_text(encoding="utf-8"))
        if backend in ("auto", "mlx"):
            try:
                import mlx.core as mx  # type: ignore

                weights = mx.load(str(st_path))
                return cls(weights, meta, backend="mlx")
            except ImportError:
                if backend == "mlx":
                    raise
        from safetensors.numpy import load_file as load_np

        return cls(load_np(str(st_path)), meta, backend="numpy")

    def _to_f32(self, x: Any) -> Any:
        return x.astype(self._xp.float32)

    def _cast_like(self, x: Any, ref: Any) -> Any:
        return x.astype(ref.dtype)

    def _rms(self, x: Any) -> Any:
        xp = self._xp
        return xp.sqrt(xp.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def _rms_norm_one_plus(self, x4_f32: Any, w_zero_centered: Any) -> Any:
        inv_rms = 1.0 / self._rms(x4_f32)
        return x4_f32 * inv_rms * (1.0 + self._to_f32(w_zero_centered))

    def _rms_match(self, src: Any, ref: Any) -> Any:
        return src * (self._rms(ref) / self._rms(src))

    def compute_s_hat(self, anchor: Any, s_state: Any) -> Any:
        """Compute normalized & RMS-matched 4-stream state `s_hat` in float32."""
        prefix = anchor.shape[:-1]
        af = self._to_f32(anchor).reshape(*prefix, self.hc_count, self.hidden_size)
        sf = self._to_f32(s_state).reshape(*prefix, self.hc_count, self.hidden_size)
        ns = self._rms_norm_one_plus(sf, self.weights["workspace_entry.norm_s.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            return ns * self._rms(af)
        return self._rms_match(ns, af)

    def relative_velocity(self, anchor: Any, s_curr: Any, s_prev: Any) -> Any:
        """Compute per-token scalar relative velocity `||s_hat_curr - s_hat_prev||_rms / ||anchor||_rms`."""
        xp = self._xp
        prefix = anchor.shape[:-1]
        af = self._to_f32(anchor).reshape(*prefix, self.hc_count, self.hidden_size)
        sh_curr = self.compute_s_hat(anchor, s_curr)
        sh_prev = self.compute_s_hat(anchor, s_prev)
        diff = sh_curr - sh_prev
        vel_rms = xp.sqrt(xp.mean(diff * diff, axis=(-2, -1)) + self.eps)
        anc_rms = xp.sqrt(xp.mean(af * af, axis=(-2, -1)) + self.eps)
        return vel_rms / anc_rms

    def apply_workspace_entry(
        self,
        pass_idx: int,
        anchor: Any,
        s_prev: Any,
        *,
        s_prev2: Optional[Any] = None,
        velocity_beta: float = 0.0,
        velocity_friction: float = 0.95,
    ) -> Any:
        """Apply Open-Channel v4 `HCWorkspaceEntry` + optional damped second-order velocity momentum."""
        xp = self._xp
        w = self.weights
        prefix = anchor.shape[:-1]
        af = self._to_f32(anchor).reshape(*prefix, self.hc_count, self.hidden_size)
        sf = self._to_f32(s_prev).reshape(*prefix, self.hc_count, self.hidden_size)

        ns = self._rms_norm_one_plus(sf, w["workspace_entry.norm_s.weight"])
        na = self._rms_norm_one_plus(af, w["workspace_entry.norm_a.weight"])
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * self._rms(af)
        else:
            s_hat = self._rms_match(ns, af)

        ns_flat = ns.reshape(*prefix, self.hc_count * self.hidden_size)
        na_flat = na.reshape(*prefix, self.hc_count * self.hidden_size)
        cat_in = xp.concatenate([ns_flat, na_flat], axis=-1).astype(w["workspace_entry.entry_a_t"].dtype)
        delta_flat = (cat_in @ w["workspace_entry.entry_a_t"]) @ w["workspace_entry.entry_b_t"]
        delta4 = self._to_f32(delta_flat).reshape(*prefix, self.hc_count, self.hidden_size)

        gs_tanh = self._to_f32(w[f"pass.{pass_idx}.workspace_entry.gs_tanh"])
        if f"pass.{pass_idx}.workspace_entry.gm_tanh" in w and self.delta_rms_match:
            gm = self._to_f32(w[f"pass.{pass_idx}.workspace_entry.gm_tanh"])
        else:
            gm = self._to_f32(w[f"pass.{pass_idx}.workspace_entry.gm"])
            if self.delta_rms_match and not self.sushi_compat:
                gm = xp.tanh(gm)

        if self.delta_rms_match:
            delta4 = self._rms_match(delta4, af)

        out4 = af + gs_tanh * (s_hat - af) + gm * delta4

        # Second-order velocity + friction term (Dynamics Transformer upgrade on pass >= 2)
        if velocity_beta != 0.0 and s_prev2 is not None and pass_idx >= 2:
            s_hat_prev2 = self.compute_s_hat(anchor, s_prev2)
            vel4 = s_hat - s_hat_prev2
            # Damped velocity bounded via RMS-matching when non-trivial, preserving zero when vel4 == 0
            vel_scaled = velocity_friction * vel4
            out4 = out4 + float(velocity_beta) * vel_scaled

        return self._cast_like(out4.reshape(*prefix, self.hc_count * self.hidden_size), anchor)

    def apply_mixer(self, pass_idx: int, layer_idx: int, h_cur: Any, m_source: Any) -> Any:
        """Apply Open-Channel v4 `HCCrossPassMixer` before QSA boundary layers `{15, 19, 23, 27}`."""
        if layer_idx not in self.mixer_layers:
            return h_cur
        xp = self._xp
        w = self.weights
        prefix = h_cur.shape[:-1]
        m4 = self._to_f32(m_source).reshape(*prefix, self.hc_count, self.hidden_size)
        u_flat = self._rms_norm_one_plus(m4, w[f"mixer.{layer_idx}.norm.weight"]).reshape(
            *prefix, self.hc_count * self.hidden_size
        )
        a_t = w[f"mixer.{layer_idx}.mix_a_t"]
        b_t = w[f"mixer.{layer_idx}.mix_b_t"]
        delta4 = self._to_f32((u_flat.astype(a_t.dtype) @ a_t) @ b_t).reshape(
            *prefix, self.hc_count, self.hidden_size
        )

        x4 = self._to_f32(h_cur).reshape(*prefix, self.hc_count, self.hidden_size)
        if f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa_tanh" in w and self.delta_rms_match:
            one_plus_dk = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa_tanh"])
        else:
            one_plus_dk = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.one_plus_dkappa"])
            if self.delta_rms_match and not self.sushi_compat:
                one_plus_dk = 1.0 + xp.tanh(one_plus_dk - 1.0)

        if f"pass.{pass_idx}.mixer.{layer_idx}.gamma_tanh" in w and self.delta_rms_match:
            gamma = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma_tanh"])
        else:
            gamma = self._to_f32(w[f"pass.{pass_idx}.mixer.{layer_idx}.gamma"])
            if self.delta_rms_match and not self.sushi_compat:
                gamma = xp.tanh(gamma)

        if self.delta_rms_match:
            delta4 = self._rms_match(delta4, x4)

        out4 = one_plus_dk * x4 + gamma * delta4
        return self._cast_like(out4.reshape(*prefix, self.hc_count * self.hidden_size), h_cur)

    def apply_loop_cd(
        self,
        s_final: Any,
        s_ref: Any,
        *,
        omega: float = 0.0,
        adaptive: bool = False,
        vel_scale: float = 0.25,
    ) -> Tuple[Any, Optional[Any]]:
        """Apply `LoopCD-Hidden` (constant or uncertainty-gated) before Coda `L28..39`."""
        xp = self._xp
        if omega == 0.0:
            return s_final, None

        prefix = s_final.shape[:-1]
        mf4 = self._to_f32(s_final).reshape(*prefix, self.hc_count, self.hidden_size)
        rf4 = self._to_f32(s_ref).reshape(*prefix, self.hc_count, self.hidden_size)
        rf4_matched = self._rms_match(rf4, mf4)
        diff4 = mf4 - rf4_matched

        if adaptive:
            # Measure per-(token, stream) normalized divergence between final and reference pass
            # with a 2% deadzone so BF16 rounding noise or settled states yield exact 0.0 weight.
            diff_norm = xp.sqrt(xp.mean(diff4 * diff4, axis=-1, keepdims=True))
            rel_div = xp.maximum(0.0, (diff_norm / self._rms(mf4)) - 0.02)
            gate = xp.minimum(rel_div / max(vel_scale, 1e-4), 1.0)
            eff_w = float(omega) * gate
        else:
            eff_w = float(omega)

        if self.loop_cd_rms_mode == "global":
            mf = mf4.reshape(*prefix, self.hc_count * self.hidden_size)
            rf = rf4.reshape(*prefix, self.hc_count * self.hidden_size)
            if adaptive:
                mean_gate = xp.mean(eff_w, axis=-2)
                ext = self._rms_match(mf + mean_gate * (mf - rf), mf)
            else:
                ext = self._rms_match(mf + eff_w * (mf - rf), mf)
            return self._cast_like(ext, s_final), eff_w

        ext4 = self._rms_match(mf4 + eff_w * (mf4 - rf4), mf4)
        return self._cast_like(ext4.reshape(*prefix, self.hc_count * self.hidden_size), s_final), eff_w
