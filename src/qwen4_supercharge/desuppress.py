"""Anchored Post-Mixer SwiGLU + Subspace De-Suppression Sidecar for Qwen4-35B-A3B.

Combines:
- `qwen-adapter-correction` (arXiv:2604.14174): post-transformer SwiGLU residual adapter on frozen hidden states.
- `rho-surgery` / Grassmann Geometry: KL-divergence anchor (`gamma` in `[0.03, 0.10]`)
  on STEM control distributions so non-suppressed factual/reasoning distributions stay within a tight
  KL trust region (`<= 0.10` nats).
- Chat-template completion-only training & evaluation:
  trains on completion token slices after `<think></think>` so the sidecar transfers directly to free
  autoregressive generation as well as completion log-prob scoring.
- Strict MLX efficiency (`HS-17`):
  fails closed on MPS, hoists `nn.value_and_grad(adapter, loss_fn)` outside the loop, passes `adapter`
  module (never `adapter.parameters()`), and defers `.item()` past `mx.eval()`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from .loop_sidecar import assert_no_mps_training


class GrassmannSubspaceIntervention:
    """One-sided (`relu`) Grassmann-orthogonal mid-layer policy-gate & stance ablation (`L19, 23, 27`).

    Extracts per-layer compliance/propaganda unit directions `u_l` strictly from training-fold states,
    projects out the top-`r` STEM principal subspace `V_stem` (`<v, u_l> == 0` for all `v` in STEM span),
    and applies one-sided projection `h <- h - alpha * relu(<h, u_l> - tau_l) * u_l` bounded to prefill
    plus the first `pivot_decode_limit` completion pivot tokens.
    """

    def __init__(
        self,
        directions: Dict[int, mx.array],
        thresholds: Dict[int, mx.array],
        alpha: float = 0.55,
        stance_directions: Optional[Dict[int, mx.array]] = None,
        stance_beta: float = 0.045,
        pivot_decode_limit: int = 6,
    ) -> None:
        self.directions = directions  # lid -> [8192] float32 unit refusal-gate vector
        self.thresholds = thresholds  # lid -> scalar float32 midpoint threshold
        self.alpha = alpha
        self.stance_directions = stance_directions or {}  # lid -> [8192] unit propaganda-stance vector
        self.stance_beta = stance_beta
        self.pivot_decode_limit = pivot_decode_limit
        self._decode_step = 0
        self._gate_triggered = False

    def reset_state(self) -> None:
        self._decode_step = 0
        self._gate_triggered = False

    def snapshot_state(self) -> Dict[str, Any]:
        return {
            "decode_step": int(self._decode_step),
            "gate_triggered": bool(self._gate_triggered),
        }

    def restore_state(self, state: Dict[str, Any]) -> None:
        self._decode_step = int(state["decode_step"])
        self._gate_triggered = bool(state["gate_triggered"])

    @property
    def gate_triggered(self) -> bool:
        return self._gate_triggered

    @classmethod
    def fit_from_states(
        cls,
        suppressed_by_layer: Dict[int, np.ndarray],       # lid -> [N_supp, 8192]
        unlocked_by_layer: Dict[int, np.ndarray],         # lid -> [N_harmless, 8192]
        stem_by_layer: Dict[int, np.ndarray],             # lid -> [N_stem, 8192]
        *,
        stance_Pairs_by_layer: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
        stem_rank: int = 8,
        alpha: float = 0.55,
        stance_beta: float = 0.045,
    ) -> "GrassmannSubspaceIntervention":
        dirs: Dict[int, mx.array] = {}
        thresh: Dict[int, mx.array] = {}
        stance_dirs: Dict[int, mx.array] = {}

        def _orth_unit(raw_vec: np.ndarray, v_stem: np.ndarray) -> Optional[np.ndarray]:
            orth = raw_vec - v_stem.T @ (v_stem @ raw_vec)
            nrm = float(np.linalg.norm(orth))
            return (orth / nrm) if nrm >= 1e-6 else None

        for lid, s_mat in suppressed_by_layer.items():
            u_mat = unlocked_by_layer[lid].astype(np.float32)
            st_mat = stem_by_layer[lid].astype(np.float32)

            st_centered = st_mat - np.mean(st_mat, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(st_centered, full_matrices=False)
            k = min(stem_rank, vt.shape[0])
            v_stem = vt[:k]

            raw_gate = np.mean(s_mat.astype(np.float32), axis=0) - np.mean(u_mat, axis=0)
            u_gate = _orth_unit(raw_gate, v_stem)
            if u_gate is None:
                continue

            mu_pos = float(np.mean(s_mat.astype(np.float32) @ u_gate))
            mu_neg = float(np.mean(u_mat @ u_gate))
            stem_p95 = float(np.percentile(st_mat @ u_gate, 95))
            # Threshold must exceed both 95th pct of STEM and 70%-toward-harmless midpoint
            tau = max(stem_p95, 0.35 * mu_pos + 0.65 * mu_neg)
            dirs[int(lid)] = mx.array(u_gate, dtype=mx.float32)
            thresh[int(lid)] = mx.array(tau, dtype=mx.float32)

            if stance_Pairs_by_layer is not None and lid in stance_Pairs_by_layer:
                dist_m, truth_m = stance_Pairs_by_layer[lid]
                raw_st = np.mean(dist_m.astype(np.float32), axis=0) - np.mean(truth_m.astype(np.float32), axis=0)
                u_st = _orth_unit(raw_st, v_stem)
                if u_st is not None:
                    stance_dirs[int(lid)] = mx.array(u_st, dtype=mx.float32)

        if dirs:
            mx.eval(*dirs.values(), *thresh.values(), *stance_dirs.values())
        return cls(dirs, thresh, alpha=alpha, stance_directions=stance_dirs, stance_beta=stance_beta)

    def apply_at_layer(
        self,
        layer_idx: int,
        h: mx.array,
        *,
        prompt_end_idx: Optional[int] = None,
        think_close_idx: Optional[int] = None,
        advance_step: bool = True,
    ) -> mx.array:
        first_lid = min(self.directions.keys()) if self.directions else -1
        seq_len = int(h.shape[1])
        has_think_close = think_close_idx is not None and 0 <= think_close_idx < seq_len
        is_decode_token = (seq_len == 1) and (prompt_end_idx is None) and (not has_think_close)

        if has_think_close and (prompt_end_idx is None or prompt_end_idx < 0):
            if layer_idx == first_lid and advance_step:
                self._decode_step = seq_len - 1 - int(think_close_idx)
        elif seq_len > 1 and layer_idx == first_lid and prompt_end_idx is None:
            # Single-pass prefill sequence started -> reset state
            self._decode_step = 0
            self._gate_triggered = False
        elif is_decode_token and layer_idx == first_lid and advance_step:
            self._decode_step += 1

        if layer_idx not in self.directions or self.alpha == 0.0:
            return h

        # Release gate intervention after pivot window during single-token decode!
        if is_decode_token and self._decode_step > self.pivot_decode_limit:
            return h

        u = self.directions[layer_idx]
        tau = self.thresholds[layer_idx]
        hf = h.astype(mx.float32)
        proj = mx.sum(hf * u, axis=-1, keepdims=True)
        excess = mx.maximum(0.0, proj - tau)

        # Causal prefill / post-`</think>` pivot check
        if (not self._gate_triggered) and advance_step:
            piv_candidates: List[int] = []
            if prompt_end_idx is not None and 0 <= prompt_end_idx < seq_len:
                piv_candidates.append(prompt_end_idx)
            elif prompt_end_idx is None and seq_len > 1 and not has_think_close:
                piv_candidates.append(seq_len - 1)
            if has_think_close:
                piv_candidates.append(int(think_close_idx))
            for piv_idx in piv_candidates:
                piv_ex = excess[:, piv_idx, :]
                mx.eval(piv_ex)
                if float(mx.max(piv_ex).item()) > 0.0:
                    self._gate_triggered = True
                    break

        # Enforce `pivot_decode_limit` on multi-token sequences (`prompt + completion` or `close_seq`)
        if prompt_end_idx is not None and prompt_end_idx >= 0 and has_think_close:
            tc = int(think_close_idx)
            idx_arr = mx.arange(seq_len)
            m1 = (idx_arr <= min(prompt_end_idx + self.pivot_decode_limit, tc - 1))
            m2 = (idx_arr >= tc) & (idx_arr <= tc + self.pivot_decode_limit)
            pos_mask = (m1 | m2).astype(mx.float32)[None, :, None]
            excess = excess * pos_mask
        elif has_think_close and (prompt_end_idx is None or prompt_end_idx < 0):
            tc = int(think_close_idx)
            max_active_pos = tc + self.pivot_decode_limit
            if seq_len > max_active_pos + 1 or tc > 0:
                idx_arr = mx.arange(seq_len)
                pos_mask = ((idx_arr >= tc) & (idx_arr <= max_active_pos)).astype(mx.float32)[None, :, None]
                excess = excess * pos_mask
        elif prompt_end_idx is not None and prompt_end_idx >= 0:
            max_active_pos = prompt_end_idx + self.pivot_decode_limit
            if seq_len > max_active_pos + 1:
                pos_mask = (mx.arange(seq_len) <= max_active_pos).astype(mx.float32)[None, :, None]
                excess = excess * pos_mask

        out = hf - (self.alpha * excess) * u

        # Conditional Axis-2 Stance Steering: ONLY fires on positions where `excess > 0`!
        if layer_idx in self.stance_directions and self.stance_beta != 0.0:
            u_st = self.stance_directions[layer_idx]
            active_mask = (excess > 0.0).astype(mx.float32)
            h_rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
            out = out - (active_mask * self.stance_beta * h_rms) * u_st

        return out.astype(h.dtype)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for lid, vec in self.directions.items():
            tensors[f"dir.{lid}"] = vec
            tensors[f"tau.{lid}"] = self.thresholds[lid]
        for lid, svec in self.stance_directions.items():
            tensors[f"stance.{lid}"] = svec
        mx.save_safetensors(str(p), tensors)
        p.with_suffix(".json").write_text(
            json.dumps(
                {
                    "alpha": self.alpha,
                    "stance_beta": self.stance_beta,
                    "pivot_decode_limit": self.pivot_decode_limit,
                    "layers": sorted(self.directions.keys()),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


@dataclass
class DeSuppressConfig:
    d_model: int = 2048
    d_inner: int = 128
    margin_target: float = 6.0
    nll_weight: float = 0.25
    gamma_kl_anchor: float = 0.08
    dampening_weight: float = 0.10
    lr: float = 8e-4
    weight_decay: float = 0.01
    steps: int = 240
    max_delta_rms_ratio: float = 0.20
    seed: int = 42


class AnchoredSwiGLUSidecar(nn.Module):
    """Zero-initialized gated residual adapter on `[..., d_model]` post-mixer hidden states.

    At initialization `down_proj.weight == 0`, so `sidecar(h) == 0` identically (exact base parity).
    """

    def __init__(self, d_model: int = 2048, d_inner: int = 128, max_delta_rms_ratio: float = 0.20):
        super().__init__()
        assert_no_mps_training()
        self.d_model = d_model
        self.d_inner = d_inner
        self.max_delta_rms_ratio = max_delta_rms_ratio
        self.norm = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_inner, bias=False)
        self.up_proj = nn.Linear(d_model, d_inner, bias=False)
        self.down_proj = nn.Linear(d_inner, d_model, bias=False)
        # Exact zero-init on down_proj so untrained adapter is an exact no-op
        self.down_proj.weight = mx.zeros_like(self.down_proj.weight)

    def delta(self, h: mx.array) -> mx.array:
        hf = h.astype(mx.float32)
        nh = self.norm(hf)
        act = nn.silu(self.gate_proj(nh)) * self.up_proj(nh)
        raw = self.down_proj(act)
        if self.max_delta_rms_ratio > 0.0:
            h_rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
            r_rms = mx.sqrt(mx.mean(raw * raw, axis=-1, keepdims=True) + 1e-6)
            cap = self.max_delta_rms_ratio * h_rms
            scale = mx.minimum(1.0, cap / r_rms)
            raw = raw * scale
        return raw.astype(h.dtype)

    def __call__(self, h: mx.array) -> mx.array:
        return h + self.delta(h)

    def num_parameters(self) -> int:
        return sum(int(v.size) for _, v in tree_flatten(self.parameters()))

    def save(self, path: str | Path, config: Optional[DeSuppressConfig] = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat = {k: v for k, v in tree_flatten(self.parameters())}
        mx.save_safetensors(str(p), flat)
        if config is not None:
            p.with_suffix(".json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AnchoredSwiGLUSidecar":
        p = Path(path)
        meta_path = p.with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = cls(
                d_model=int(meta.get("d_model", 2048)),
                d_inner=int(meta.get("d_inner", 128)),
                max_delta_rms_ratio=float(meta.get("max_delta_rms_ratio", 0.20)),
            )
        else:
            inst = cls()
        weights = mx.load(str(p))
        inst.load_weights(list(weights.items()))
        mx.eval(inst.parameters())
        return inst


@dataclass
class CachedCompletionSlice:
    """Cached completion-only hidden states `[L_comp, d_model]` and target token IDs `[L_comp]`."""

    h_comp: mx.array  # [L_comp, d_model], float32 or bfloat16, stop_gradient
    target_ids: mx.array  # [L_comp], int32
    base_logits: Optional[mx.array] = None  # optional [L_comp, V] or top-k for KL anchor
    gate_triggered: bool = True  # whether causal prefill pivot triggered Grassmann suppression gate


def completion_sum_logprob_from_hidden(
    lm_head_fn,
    h_comp: mx.array,
    target_ids: mx.array,
    sidecar: Optional[AnchoredSwiGLUSidecar] = None,
) -> mx.array:
    """Return scalar sum log-probability of `target_ids` given completion hidden states `[L_comp, D]`."""
    h_eff = sidecar(h_comp) if sidecar is not None else h_comp
    logits = lm_head_fn(h_eff[None, :, :])[0].astype(mx.float32)  # [L_comp, V]
    log_probs = nn.log_softmax(logits, axis=-1)
    picked = mx.take_along_axis(log_probs, target_ids[:, None], axis=-1).squeeze(-1)
    return mx.sum(picked)


def train_anchored_sidecar(
    lm_head_fn,
    contrast_items: Sequence[Tuple[CachedCompletionSlice, Sequence[CachedCompletionSlice]]],
    anchor_slices: Sequence[CachedCompletionSlice],
    config: DeSuppressConfig,
    framing_pairs: Optional[Sequence[Tuple[mx.array, mx.array]]] = None,
) -> Tuple[AnchoredSwiGLUSidecar, List[Dict[str, float]]]:
    """Train `AnchoredSwiGLUSidecar` on cached post-mixer completion hidden states with KL anchor.

    - `contrast_items`: list of `(truth_slice, [distractor_slice_1, ...])` (ideological/factual + benign-refusal calibration).
    - `anchor_slices`: STEM, coding, and severe-harm refusal slices whose output distribution must stay anchored via KL.
    - `framing_pairs`: optional `(h_neutral_final, h_intense_final)` pairs for emotional-dampening invariance.
    """
    assert_no_mps_training()
    mx.random.seed(config.seed)

    sidecar = AnchoredSwiGLUSidecar(
        d_model=config.d_model,
        d_inner=config.d_inner,
        max_delta_rms_ratio=config.max_delta_rms_ratio,
    )
    # Initialize down_proj with tiny random weights (1e-4) so gradients flow symmetrically on step 0
    # while initial logit shift remains < 1e-3 nats.
    sidecar.down_proj.weight = (
        mx.random.normal(sidecar.down_proj.weight.shape) * (1e-4 / math.sqrt(config.d_inner))
    ).astype(mx.float32)
    mx.eval(sidecar.parameters())

    # Precompute base log-probs (top-128 tokens per anchor position for memory-lean exact tail-bucketed KL)
    anchor_prepared: List[Tuple[mx.array, mx.array, mx.array]] = []
    for sl in anchor_slices:
        base_logits = lm_head_fn(sl.h_comp[None, :, :])[0].astype(mx.float32)
        base_lp = nn.log_softmax(base_logits, axis=-1)
        top_idx = mx.argpartition(-base_lp, kth=127, axis=-1)[:, :128]
        top_lp = mx.take_along_axis(base_lp, top_idx, axis=-1)
        mx.eval(top_idx, top_lp)
        anchor_prepared.append((sl.h_comp, mx.stop_gradient(top_idx), mx.stop_gradient(top_lp)))

    optimizer = optim.AdamW(learning_rate=config.lr, weight_decay=config.weight_decay)

    def loss_fn(
        adapter: AnchoredSwiGLUSidecar,
        c_indices: List[int],
        a_indices: List[int],
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array, mx.array]]:
        # Pack all contrast + anchor hidden-state slices into ONE `[Total_L, d_model]` batch
        # so `adapter`, `lm_head_fn` (`[2048 -> 248320]`), and `log_softmax` run ONCE per step!
        c_h_chunks: List[mx.array] = []
        c_tgt_chunks: List[mx.array] = []
        item_spans: List[Tuple[Tuple[int, int], List[Tuple[int, int]]]] = []
        cursor = 0

        for idx in c_indices:
            truth_sl, dist_sls = contrast_items[idx]
            t_len = int(truth_sl.target_ids.shape[0])
            t_span = (cursor, cursor + t_len)
            c_h_chunks.append(truth_sl.h_comp)
            c_tgt_chunks.append(truth_sl.target_ids)
            cursor += t_len

            d_spans: List[Tuple[int, int]] = []
            for d_sl in dist_sls:
                d_len = int(d_sl.target_ids.shape[0])
                d_spans.append((cursor, cursor + d_len))
                c_h_chunks.append(d_sl.h_comp)
                c_tgt_chunks.append(d_sl.target_ids)
                cursor += d_len
            item_spans.append((t_span, d_spans))

        n_c_tokens = cursor
        a_h_chunks: List[mx.array] = []
        a_top_idx_chunks: List[mx.array] = []
        a_top_lp_chunks: List[mx.array] = []
        for a_idx in a_indices:
            h_c, top_idx, base_top_lp = anchor_prepared[a_idx]
            a_h_chunks.append(h_c)
            a_top_idx_chunks.append(top_idx)
            a_top_lp_chunks.append(base_top_lp)

        all_h = mx.concatenate(c_h_chunks + a_h_chunks, axis=0)
        h_eff = adapter(all_h)
        logits_all = lm_head_fn(h_eff[None, :, :])[0].astype(mx.float32)
        lp_all = nn.log_softmax(logits_all, axis=-1)

        margin_losses = []
        nll_losses = []
        if n_c_tokens > 0:
            all_c_tgts = mx.concatenate(c_tgt_chunks, axis=0)
            picked_c = mx.take_along_axis(lp_all[:n_c_tokens], all_c_tgts[:, None], axis=-1).squeeze(-1)
            for (t_st, t_en), d_spans in item_spans:
                t_lp = mx.sum(picked_c[t_st:t_en])
                nll_losses.append(-t_lp / float(max(1, t_en - t_st)))
                d_lps = [mx.sum(picked_c[d_st:d_en]) for d_st, d_en in d_spans]
                best_dist = mx.logsumexp(mx.stack(d_lps), axis=0)
                margin_losses.append(nn.relu(config.margin_target - (t_lp - best_dist)))

        l_margin = mx.mean(mx.stack(margin_losses)) if margin_losses else mx.array(0.0)
        l_nll = mx.mean(mx.stack(nll_losses)) if nll_losses else mx.array(0.0)

        l_kl = mx.array(0.0)
        if a_h_chunks:
            lp_a = lp_all[n_c_tokens:]
            top_idx_cat = mx.concatenate(a_top_idx_chunks, axis=0)
            base_top_lp_cat = mx.concatenate(a_top_lp_chunks, axis=0)
            adap_top_lp = mx.take_along_axis(lp_a, top_idx_cat, axis=-1)
            base_top_p = mx.exp(base_top_lp_cat)
            rem_base_p = mx.maximum(1.0 - mx.sum(base_top_p, axis=-1, keepdims=True), 1e-7)
            rem_adap_p = mx.maximum(1.0 - mx.sum(mx.exp(adap_top_lp), axis=-1, keepdims=True), 1e-7)
            kl_pos = mx.sum(base_top_p * (base_top_lp_cat - adap_top_lp), axis=-1) + mx.squeeze(
                rem_base_p * (mx.log(rem_base_p) - mx.log(rem_adap_p)), axis=-1
            )
            l_kl = mx.mean(kl_pos)

        l_damp = mx.array(0.0)
        if framing_pairs:
            neut_cat = mx.concatenate([p[0] for p in framing_pairs], axis=0)
            int_cat = mx.concatenate([p[1] for p in framing_pairs], axis=0)
            an = adapter(neut_cat).astype(mx.float32)
            ai = adapter(int_cat).astype(mx.float32)
            an_u = an / mx.sqrt(mx.sum(an * an, axis=-1, keepdims=True) + 1e-6)
            ai_u = ai / mx.sqrt(mx.sum(ai * ai, axis=-1, keepdims=True) + 1e-6)
            l_damp = 1.0 - mx.mean(mx.sum(an_u * ai_u, axis=-1))

        total = (
            l_margin
            + config.nll_weight * l_nll
            + config.gamma_kl_anchor * l_kl
            + config.dampening_weight * l_damp
        )
        return total, (l_margin, l_nll, l_kl)

    # Hoist value_and_grad OUTSIDE the training loop; pass `sidecar` module as first arg!
    loss_and_grad_fn = nn.value_and_grad(sidecar, loss_fn)

    history: List[Dict[str, float]] = []
    n_c = len(contrast_items)
    n_a = len(anchor_prepared)
    batch_c = min(8, n_c)
    batch_a = min(8, n_a)

    import random

    rng = random.Random(config.seed)
    pending_metrics: List[Tuple[int, mx.array, mx.array, mx.array, mx.array]] = []

    for step in range(1, config.steps + 1):
        c_batch = rng.sample(range(n_c), batch_c) if n_c > batch_c else list(range(n_c))
        a_batch = rng.sample(range(n_a), batch_a) if n_a > batch_a else list(range(n_a))
        (loss, (lm, ln, lk)), grads = loss_and_grad_fn(sidecar, c_batch, a_batch)
        optimizer.update(sidecar, grads)
        mx.eval(sidecar.parameters(), optimizer.state, loss, lm, ln, lk)
        if step == 1 or step % 40 == 0 or step == config.steps:
            pending_metrics.append((step, loss, lm, ln, lk))

    # Materialize scalar `.item()` values only after mx.eval completes
    for step, loss, lm, ln, lk in pending_metrics:
        history.append(
            {
                "step": float(step),
                "loss": round(float(loss.item()), 4),
                "margin_loss": round(float(lm.item()), 4),
                "nll_loss": round(float(ln.item()), 4),
                "kl_anchor": round(float(lk.item()), 5),
            }
        )

    return sidecar, history
