"""Option B: Shapiro-style In-Block Pass-LoRA + Staged GDN/QSA State Recurrence on `L24..27`.

Fixes the two failure modes of boundary-only frozen looping (`Looped-Qwen4-35B-A3B`):
1. **In-block trainable capacity (`Shapiro 2026`):** Wraps attention, GatedDeltaNet, and shared-expert
   projections inside the 4-layer hybrid macro-block `L24..27` (`3 x GDN + 1 x QSA`) with rank-r
   `PassLoRALinear` modules that are exact zero-ops on Pass 0 (`T=1`) and active on Pass >= 1, paired
   with a lower-bounded `OpenGateWorkspaceEntry` (`gs >= gs_floor = 0.18`) so 98.5% bypass collapse
   cannot occur.
2. **Staged GDN/QSA cache rollback (eliminating Hybrid State Friction):** During autoregressive decode,
   Pass 0 executes on a snapshotted state of `L24..27` and rolls back (`ArraysCache` state restore +
   `QSAKVCache.trim(1)`) before Pass 1 executes and commits the single refined state `(S_t, KV_{1..t})`.
   Outside `<think>...</think>`, Pass 0's commit is kept directly (`T=1`, zero extra FLOPs, zero cache skew).
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .loop_sidecar import assert_no_mps_training


def _infer_linear_dims(mod: nn.Module) -> Tuple[int, int]:
    """Infer `(in_dims, out_dims)` for `nn.Linear` or `nn.QuantizedLinear`."""
    out_dims = int(mod.weight.shape[0])
    bits = getattr(mod, "bits", None)
    if bits is not None:
        in_dims = (int(mod.weight.shape[1]) * 32) // int(bits)
    else:
        in_dims = int(mod.weight.shape[1])
    return in_dims, out_dims


class PassLoRALinear(nn.Module):
    """Frozen base linear/quantized-linear + Pass-conditioned rank-r LoRA (`pass_idx >= 1` only)."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        in_dims, out_dims = _infer_linear_dims(base)
        self.base = base
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.rank = rank
        self.scale = alpha / float(max(1, rank))
        self.lora_a = (mx.random.normal((in_dims, rank)) * (1.0 / math.sqrt(in_dims))).astype(mx.float32)
        self.lora_b = mx.zeros((rank, out_dims), dtype=mx.float32)
        # Freeze base weights so optimizer only touches lora_a / lora_b
        self.freeze(keys=["base"], recurse=True)
        self._pass_active: bool = False

    def set_pass_active(self, active: bool) -> None:
        self._pass_active = active

    def __getattr__(self, name: str) -> Any:
        # Delegate quantization attributes (`weight`, `scales`, `biases`, `bits`, `group_size`, `mode`)
        # transparently if any helper inspects the wrapped projection.
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.get("base", None) if isinstance(self, dict) else None
            if base is not None and hasattr(base, name):
                return getattr(base, name)
            raise

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        if not self._pass_active:
            return base_out
        xf = x.astype(mx.float32)
        delta = ((xf @ self.lora_a) @ self.lora_b) * self.scale
        return base_out + delta.astype(base_out.dtype)


class OpenGateWorkspaceEntry(nn.Module):
    """4-stream HyperConnection re-entry bridge with anti-bypass floor `gs >= gs_floor`."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2048,
        rank: int = 96,
        gs_floor: float = 0.18,
        gs_init: float = 0.26,
    ):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.total_dim = hc_count * hidden_size
        self.rank = rank
        self.gs_floor = gs_floor
        self.eps = 1e-6

        # Parameterize `gs = gs_floor + (0.65 - gs_floor) * sigmoid(raw_gs)` so `gs` stays in `[0.18, 0.65]`
        span = 0.65 - gs_floor
        p_init = min(max((gs_init - gs_floor) / span, 0.05), 0.95)
        logit_init = math.log(p_init / (1.0 - p_init))
        self.raw_gs = mx.full((hc_count, hidden_size), logit_init, dtype=mx.float32)

        self.norm_s_w = mx.zeros((hc_count, hidden_size), dtype=mx.float32)
        self.norm_a_w = mx.zeros((hc_count, hidden_size), dtype=mx.float32)
        self.proj_down = nn.Linear(2 * self.total_dim, rank, bias=False)
        self.proj_up = nn.Linear(rank, self.total_dim, bias=False)
        self.proj_up.weight = mx.zeros_like(self.proj_up.weight)
        self.raw_gm = mx.full((hc_count, hidden_size), 0.08, dtype=mx.float32)

    def effective_gs(self) -> mx.array:
        return self.gs_floor + (0.65 - self.gs_floor) * mx.sigmoid(self.raw_gs)

    def _rms(self, x: mx.array) -> mx.array:
        return mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def __call__(self, anchor: mx.array, s_prev: mx.array) -> mx.array:
        prefix = anchor.shape[:-1]
        af = anchor.astype(mx.float32).reshape(*prefix, self.hc_count, self.hidden_size)
        sf = s_prev.astype(mx.float32).reshape(*prefix, self.hc_count, self.hidden_size)

        ns = (sf / self._rms(sf)) * (1.0 + self.norm_s_w)
        na = (af / self._rms(af)) * (1.0 + self.norm_a_w)
        s_hat = ns * (self._rms(af) / self._rms(ns))

        cat = mx.concatenate(
            [ns.reshape(*prefix, self.total_dim), na.reshape(*prefix, self.total_dim)],
            axis=-1,
        )
        delta = self.proj_up(nn.silu(self.proj_down(cat))).reshape(*prefix, self.hc_count, self.hidden_size)
        gs = self.effective_gs()
        gm = 0.25 * mx.tanh(self.raw_gm)
        out = af + gs * (s_hat - af) + gm * delta
        return out.reshape(*prefix, self.total_dim).astype(anchor.dtype)


@dataclass
class StagedPassLoRAConfig:
    block_start: int = 24
    block_end: int = 28
    lora_rank: int = 16
    lora_alpha: float = 32.0
    bridge_rank: int = 96
    gs_floor: float = 0.18
    gs_init: float = 0.26
    lr: float = 6e-4
    weight_decay: float = 0.01
    steps: int = 80
    gain_margin: float = 0.03
    gain_weight: float = 1.5
    stepdown_after_think: bool = True
    seed: int = 42


class StagedBlockRecurrenceController(nn.Module):
    """Manages `OpenGateWorkspaceEntry` + all attached `PassLoRALinear` adapters on `L24..27`."""

    def __init__(self, config: StagedPassLoRAConfig, hc_count: int = 4, hidden_size: int = 2048):
        super().__init__()
        assert_no_mps_training()
        self.config = config
        self.entry = OpenGateWorkspaceEntry(
            hc_count=hc_count,
            hidden_size=hidden_size,
            rank=config.bridge_rank,
            gs_floor=config.gs_floor,
            gs_init=config.gs_init,
        )
        self.lora_modules: Dict[str, PassLoRALinear] = {}

    def attach_to_model(self, qwen4_model: Any) -> int:
        """Wrap linear projections in `layers[block_start:block_end]` in place, reusing trained LoRAs if present."""
        count = 0
        for lid in range(self.config.block_start, self.config.block_end):
            layer = qwen4_model.layers[lid]
            if layer.is_linear:
                la = layer["linear_attn"]
                for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    key = f"L{lid}_gdn_{attr}"
                    if hasattr(la, attr) and not isinstance(getattr(la, attr), PassLoRALinear):
                        if key in self.lora_modules:
                            wrapped = self.lora_modules[key]
                            wrapped.base = getattr(la, attr)
                            wrapped.freeze(keys=["base"], recurse=True)
                        else:
                            wrapped = PassLoRALinear(
                                getattr(la, attr),
                                rank=self.config.lora_rank,
                                alpha=self.config.lora_alpha,
                            )
                            self.lora_modules[key] = wrapped
                        setattr(la, attr, wrapped)
                        count += 1
            else:
                sa = layer["self_attn"]
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    key = f"L{lid}_qsa_{attr}"
                    if hasattr(sa, attr) and not isinstance(getattr(sa, attr), PassLoRALinear):
                        if key in self.lora_modules:
                            wrapped = self.lora_modules[key]
                            wrapped.base = getattr(sa, attr)
                            wrapped.freeze(keys=["base"], recurse=True)
                        else:
                            wrapped = PassLoRALinear(
                                getattr(sa, attr),
                                rank=self.config.lora_rank,
                                alpha=self.config.lora_alpha,
                            )
                            self.lora_modules[key] = wrapped
                        setattr(sa, attr, wrapped)
                        count += 1

            # Shared expert is active on EVERY token in Qwen4-MoE (unlike 8/256 sparse experts)
            mlp = layer["mlp"]
            if hasattr(mlp, "shared_expert"):
                se = mlp.shared_expert
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    key = f"L{lid}_se_{attr}"
                    if hasattr(se, attr) and not isinstance(getattr(se, attr), PassLoRALinear):
                        if key in self.lora_modules:
                            wrapped = self.lora_modules[key]
                            wrapped.base = getattr(se, attr)
                            wrapped.freeze(keys=["base"], recurse=True)
                        else:
                            wrapped = PassLoRALinear(
                                getattr(se, attr),
                                rank=self.config.lora_rank,
                                alpha=self.config.lora_alpha,
                            )
                            self.lora_modules[key] = wrapped
                        setattr(se, attr, wrapped)
                        count += 1
        mx.eval(self.parameters())
        return count

    def detach_from_model(self, qwen4_model: Any) -> None:
        """Restore original unwrapped base projections on `layers[block_start:block_end]`."""
        for lid in range(self.config.block_start, self.config.block_end):
            layer = qwen4_model.layers[lid]
            if layer.is_linear:
                la = layer["linear_attn"]
                for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    cur = getattr(la, attr, None)
                    if isinstance(cur, PassLoRALinear):
                        setattr(la, attr, cur.base)
            else:
                sa = layer["self_attn"]
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    cur = getattr(sa, attr, None)
                    if isinstance(cur, PassLoRALinear):
                        setattr(sa, attr, cur.base)
            mlp = layer["mlp"]
            if hasattr(mlp, "shared_expert"):
                se = mlp.shared_expert
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    cur = getattr(se, attr, None)
                    if isinstance(cur, PassLoRALinear):
                        setattr(se, attr, cur.base)

    def set_pass_active(self, active: bool) -> None:
        for mod in self.lora_modules.values():
            mod.set_pass_active(active)

    def trainable_param_count(self) -> int:
        return sum(int(v.size) for _, v in tree_flatten(self.trainable_parameters()))

    def diagnostics(self) -> Dict[str, float]:
        gs = self.entry.effective_gs()
        b_norms = [mx.linalg.norm(m.lora_b) for m in self.lora_modules.values()]
        b_stack = mx.stack(b_norms) if b_norms else mx.array([0.0])
        mx.eval(gs, b_stack)
        return {
            "mean_gs": round(float(mx.mean(gs).item()), 4),
            "max_gs": round(float(mx.max(gs).item()), 4),
            "bypass_fraction": round(1.0 - float(mx.mean(gs).item()), 4),
            "mean_lora_b_norm": round(float(mx.mean(b_stack).item()), 5),
            "max_lora_b_norm": round(float(mx.max(b_stack).item()), 5),
            "num_lora_projections": len(self.lora_modules),
            "trainable_params": self.trainable_param_count(),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat = {k: v for k, v in tree_flatten(self.trainable_parameters())}
        mx.save_safetensors(str(p), flat)
        p.with_suffix(".json").write_text(json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def differentiable_qwen4_tail(qwen4_model: Any, start_layer: int = 24):
    """Switch `layers[start_layer:]` to pure-MLX differentiable mode and restore Metal fused mode on exit."""
    from mlx_vlm.models.qwen4_exp import hc_fused

    prev_dis = hc_fused._DISABLED
    prev_wdis = hc_fused._WRITE_DISABLED
    hc_fused._DISABLED = True
    hc_fused._WRITE_DISABLED = True
    try:
        for lid in range(start_layer, len(qwen4_model.layers)):
            qwen4_model.layers[lid].train()
        yield
    finally:
        for lid in range(start_layer, len(qwen4_model.layers)):
            qwen4_model.layers[lid].eval()
        hc_fused._DISABLED = prev_dis
        hc_fused._WRITE_DISABLED = prev_wdis


def snapshot_block_cache(qwen4_model: Any, zone_cache: Sequence[Any], block_start: int) -> List[Any]:
    """Snapshot `ArraysCache` states for GDN layers before a speculative Pass-0 draft step."""
    snaps: List[Any] = []
    for rel_i, c in enumerate(zone_cache):
        layer = qwen4_model.layers[block_start + rel_i]
        if layer.is_linear:
            snaps.append([mx.array(x) if x is not None else None for x in c.state])
        else:
            snaps.append(c.offset)
    return snaps


def rollback_block_cache(
    qwen4_model: Any,
    zone_cache: Sequence[Any],
    snaps: Sequence[Any],
    block_start: int,
    n_tokens: int = 1,
) -> None:
    """Restore GDN `ArraysCache` states and trim `n_tokens` from QSA `QSAKVCache`."""
    for rel_i, (c, snap) in enumerate(zip(zone_cache, snaps)):
        layer = qwen4_model.layers[block_start + rel_i]
        if layer.is_linear:
            c.state = list(snap)
        elif snap == 0:
            c.keys = None
            c.values = None
            c.offset = 0
            c.index_keys = None
            c.index_position_ids = None
            if hasattr(c, "clear_index_blocks"):
                c.clear_index_blocks()
        else:
            c.trim(n_tokens)


@dataclass
class CachedL23Trajectory:
    """Cached `[1, S, 8192]` output of `L23` + token IDs `[1, S]` + supervised target mask `[S]`."""

    h_l23: mx.array        # [1, S, 8192]
    input_ids: mx.array    # [1, S]
    target_ids: mx.array   # [S]
    loss_mask: mx.array    # [S] float32 (1.0 on reasoning + answer tokens, 0.0 on prompt)


def precompute_l23_trajectories(
    eng: Any,
    qa_pairs: Sequence[Tuple[str, str]],
    *,
    block_start: int = 24,
    max_seq_len: int = 192,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = "low",
) -> List[CachedL23Trajectory]:
    """Run frozen `L0..23` once per `(prompt, reasoning_and_answer)` pair and cache `h_L23`.

    Formats prompts with the exact same `enable_thinking` / `reasoning_effort` chat template used during
    inference (`prompt_ids` already ends with `<think>\\n` when `enable_thinking=True`), avoiding any
    `<think></think><think>` template mismatch.
    """
    trajs: List[CachedL23Trajectory] = []
    for prompt_text, target_completion in qa_pairs:
        p_ids = eng.format_prompt_ids(
            [{"role": "user", "content": prompt_text}],
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort if enable_thinking else None,
        )
        c_ids = eng.tokenizer.encode(target_completion, add_special_tokens=False)
        full = (p_ids + c_ids)[: max_seq_len + 1]
        if len(full) <= len(p_ids) + 2:
            continue
        inp = mx.array([full[:-1]], dtype=mx.int32)
        tgt = mx.array(full[1:], dtype=mx.int32)
        seq_len = int(inp.shape[1])
        pos = mx.tile(mx.arange(seq_len)[None, None, :], (3, 1, 1))

        h = mx.tile(eng.model.embed_tokens(inp), (1, 1, eng.model.args.hc_count))
        for lid in range(0, block_start):
            lyr = eng.model.layers[lid]
            h = lyr(
                h,
                inp,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        h_l23 = mx.stop_gradient(h)
        mask_np = [0.0] * (len(p_ids) - 1) + [1.0] * (seq_len - (len(p_ids) - 1))
        loss_mask = mx.array(mask_np, dtype=mx.float32)
        mx.eval(h_l23, inp, tgt, loss_mask)
        trajs.append(CachedL23Trajectory(h_l23=h_l23, input_ids=inp, target_ids=tgt, loss_mask=loss_mask))
    return trajs


def eval_staged_nll(
    eng: Any,
    controller: StagedBlockRecurrenceController,
    trajs: Sequence[CachedL23Trajectory],
    *,
    passes: int = 2,
) -> Tuple[float, float]:
    """Evaluate mean masked NLL and relative state shift `||s1 - s0|| / ||s0||` on `trajs`."""
    nlls: List[float] = []
    shifts: List[float] = []
    b_start = controller.config.block_start
    b_end = controller.config.block_end

    controller.set_pass_active(False)
    for tr in trajs:
        seq_len = int(tr.input_ids.shape[1])
        pos = mx.tile(mx.arange(seq_len)[None, None, :], (3, 1, 1))
        # Pass 0
        controller.set_pass_active(False)
        x0 = tr.h_l23
        for lid in range(b_start, b_end):
            lyr = eng.model.layers[lid]
            x0 = lyr(
                x0,
                tr.input_ids,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        x_cur = x0
        if passes >= 2:
            h_in = controller.entry(tr.h_l23, x0)
            controller.set_pass_active(True)
            try:
                x1 = h_in
                for lid in range(b_start, b_end):
                    lyr = eng.model.layers[lid]
                    x1 = lyr(
                        x1,
                        tr.input_ids,
                        mask="causal" if not lyr.is_linear else None,
                        cache=None,
                        position_ids=pos,
                        defer_write=False,
                    )
            finally:
                controller.set_pass_active(False)
            sh = mx.linalg.norm((x1 - x0).astype(mx.float32)) / (
                mx.linalg.norm(x0.astype(mx.float32)) + 1e-6
            )
            mx.eval(sh)
            shifts.append(float(sh.item()))
            x_cur = x1

        for lid in range(b_end, len(eng.model.layers)):
            lyr = eng.model.layers[lid]
            x_cur = lyr(
                x_cur,
                tr.input_ids,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        mixed = eng.model.hyper_connection_mixer(x_cur)
        logits = eng.project_logits(mixed)[0].astype(mx.float32)
        lp = nn.log_softmax(logits, axis=-1)
        tok_lp = mx.take_along_axis(lp, tr.target_ids[:, None], axis=-1).squeeze(-1)
        nll = -mx.sum(tok_lp * tr.loss_mask) / mx.maximum(mx.sum(tr.loss_mask), 1.0)
        mx.eval(nll)
        nlls.append(float(nll.item()))

    controller.set_pass_active(False)
    return float(sum(nlls) / max(1, len(nlls))), float(sum(shifts) / max(1, len(shifts))) if shifts else 0.0


def train_staged_pass_lora(
    eng: Any,
    controller: StagedBlockRecurrenceController,
    train_trajs: Sequence[CachedL23Trajectory],
    val_trajs: Sequence[CachedL23Trajectory],
) -> Dict[str, Any]:
    """Train `StagedBlockRecurrenceController` (`entry` + `L24..27` `PassLoRALinear`s) via MLX VJP."""
    assert_no_mps_training()
    cfg = controller.config
    mx.random.seed(cfg.seed)

    # Freeze entire base model first; re-unfreeze ONLY controller's trainable parameters (`entry` + `lora_a/b`)
    eng.lm.freeze()
    controller.unfreeze()
    for mod in controller.lora_modules.values():
        mod.freeze(keys=["base"], recurse=True)

    b_start, b_end = cfg.block_start, cfg.block_end

    # Precompute Pass-0 outputs `s0` AND baseline T=1 token NLLs once (Pass 0 has `lora_active=False`, so it is constant!)
    controller.set_pass_active(False)
    cached_pass0: List[Tuple[CachedL23Trajectory, mx.array, mx.array]] = []
    for tr in train_trajs:
        seq_len = int(tr.input_ids.shape[1])
        pos = mx.tile(mx.arange(seq_len)[None, None, :], (3, 1, 1))
        x0 = tr.h_l23
        for lid in range(b_start, b_end):
            lyr = eng.model.layers[lid]
            x0 = lyr(
                x0,
                tr.input_ids,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        xc = x0
        for lid in range(b_end, len(eng.model.layers)):
            lyr = eng.model.layers[lid]
            xc = lyr(
                xc,
                tr.input_ids,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        logits_t1 = eng.project_logits(eng.model.hyper_connection_mixer(xc))[0].astype(mx.float32)
        lp_t1 = nn.log_softmax(logits_t1, axis=-1)
        tok_lp_t1 = mx.take_along_axis(lp_t1, tr.target_ids[:, None], axis=-1).squeeze(-1)
        nll_t1 = mx.stop_gradient(-mx.sum(tok_lp_t1 * tr.loss_mask) / mx.maximum(mx.sum(tr.loss_mask), 1.0))
        s0_det = mx.stop_gradient(x0)
        mx.eval(s0_det, nll_t1)
        cached_pass0.append((tr, s0_det, nll_t1))

    val_nll_t1, _ = eval_staged_nll(eng, controller, val_trajs, passes=1)
    val_nll_t2_init, shift_init = eval_staged_nll(eng, controller, val_trajs, passes=2)

    optimizer = optim.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay)

    def step_loss_fn(ctrl: StagedBlockRecurrenceController, item_idx: int) -> Tuple[mx.array, mx.array]:
        tr, s0_det, base_nll = cached_pass0[item_idx]
        seq_len = int(tr.input_ids.shape[1])
        pos = mx.tile(mx.arange(seq_len)[None, None, :], (3, 1, 1))

        ctrl.set_pass_active(True)
        try:
            h_in = ctrl.entry(tr.h_l23, s0_det)
            x1 = h_in
            for lid in range(b_start, b_end):
                lyr = eng.model.layers[lid]
                x1 = lyr(
                    x1,
                    tr.input_ids,
                    mask="causal" if not lyr.is_linear else None,
                    cache=None,
                    position_ids=pos,
                    defer_write=False,
                )
        finally:
            ctrl.set_pass_active(False)

        xc = x1
        for lid in range(b_end, len(eng.model.layers)):
            lyr = eng.model.layers[lid]
            xc = lyr(
                xc,
                tr.input_ids,
                mask="causal" if not lyr.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
        mixed = eng.model.hyper_connection_mixer(xc)
        logits = eng.project_logits(mixed)[0].astype(mx.float32)
        lp = nn.log_softmax(logits, axis=-1)
        tok_lp = mx.take_along_axis(lp, tr.target_ids[:, None], axis=-1).squeeze(-1)
        nll_t2 = -mx.sum(tok_lp * tr.loss_mask) / mx.maximum(mx.sum(tr.loss_mask), 1.0)

        # Curriculum hinge: explicitly push T=2 NLL below T=1 NLL by `gain_margin`
        gain_pen = nn.relu(nll_t2 - (base_nll - cfg.gain_margin))
        total = nll_t2 + cfg.gain_weight * gain_pen
        return total, nll_t2

    # Hoist value_and_grad OUTSIDE the loop (`HS-17` / efficiency pattern)
    loss_and_grad = nn.value_and_grad(controller, step_loss_fn)

    history: List[Dict[str, float]] = []
    pending: List[Tuple[int, mx.array, mx.array]] = []
    n_items = len(cached_pass0)

    with differentiable_qwen4_tail(eng.model, start_layer=b_start):
        for step in range(1, cfg.steps + 1):
            idx = (step - 1) % n_items
            (tot_l, nll_l), grads = loss_and_grad(controller, idx)
            optimizer.update(controller, grads)
            mx.eval(controller.trainable_parameters(), optimizer.state, tot_l, nll_l)
            if step == 1 or step % 20 == 0 or step == cfg.steps:
                pending.append((step, tot_l, nll_l))

    controller.set_pass_active(False)
    for step, tot_l, nll_l in pending:
        history.append({
            "step": float(step),
            "total_loss": round(float(tot_l.item()), 4),
            "train_nll_t2": round(float(nll_l.item()), 4),
        })

    val_nll_t2_final, shift_final = eval_staged_nll(eng, controller, val_trajs, passes=2)
    diag = controller.diagnostics()
    return {
        "val_nll_t1": round(val_nll_t1, 5),
        "val_nll_t2_init": round(val_nll_t2_init, 5),
        "val_nll_t2_final": round(val_nll_t2_final, 5),
        "val_loop_gain_nats": round(val_nll_t1 - val_nll_t2_final, 5),
        "rel_state_shift_init": round(shift_init, 4),
        "rel_state_shift_final": round(shift_final, 4),
        "diagnostics": diag,
        "history": history,
    }


def generate_with_staged_pass_lora(
    eng: Any,
    controller: StagedBlockRecurrenceController,
    messages: Sequence[Dict[str, str]],
    *,
    desuppress_sidecar: Optional[Any] = None,
    max_tokens: int = 1280,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = "low",
    prefill_chunk: int = 512,
):
    """Autoregressive greedy decode using Staged Read-Only GDN/QSA Rollback on `L24..27` (`T=2` in `<think>`, `T=1` after)."""
    import time
    from .engine import EOS_TOKEN_IDS, THINK_CLOSE_ID, THINK_OPEN_ID, GenerationResult, top2_logit_margin

    b_start = controller.config.block_start
    b_end = controller.config.block_end
    prompt_ids = eng.format_prompt_ids(
        messages,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort if enable_thinking else None,
    )

    t0 = time.perf_counter()
    full_cache = eng.lm.make_cache()
    pre_cache = full_cache[:b_start]
    blk_cache = full_cache[b_start:b_end]
    coda_cache = full_cache[b_end:]

    pre_ssm = next(i for i in range(0, b_start) if eng.model.layers[i].is_linear)
    pre_fa = next(i for i in range(0, b_start) if not eng.model.layers[i].is_linear)
    blk_ssm = next(i - b_start for i in range(b_start, b_end) if eng.model.layers[i].is_linear)
    blk_fa = next(i - b_start for i in range(b_start, b_end) if not eng.model.layers[i].is_linear)
    coda_ssm = next(i - b_end for i in range(b_end, len(eng.model.layers)) if eng.model.layers[i].is_linear)
    coda_fa = next(i - b_end for i in range(b_end, len(eng.model.layers)) if not eng.model.layers[i].is_linear)

    def _step_tokens(tok_arr: mx.array, loop_active: bool, return_logits: bool = True) -> Optional[mx.array]:
        n_tok = int(tok_arr.shape[1])
        h = mx.tile(eng.model.embed_tokens(tok_arr), (1, 1, eng.model.args.hc_count))
        controller.set_pass_active(False)
        anchor = eng._run_zone(h, tok_arr, 0, b_start, pre_cache, pre_ssm, pre_fa)

        if not loop_active:
            s_out = eng._run_zone(anchor, tok_arr, b_start, b_end, blk_cache, blk_ssm, blk_fa)
        else:
            snaps = snapshot_block_cache(eng.model, blk_cache, b_start)
            s0 = eng._run_zone(anchor, tok_arr, b_start, b_end, blk_cache, blk_ssm, blk_fa)
            mx.eval(s0)
            rollback_block_cache(eng.model, blk_cache, snaps, b_start, n_tokens=n_tok)
            h_in = controller.entry(anchor, s0)
            controller.set_pass_active(True)
            try:
                s_out = eng._run_zone(h_in, tok_arr, b_start, b_end, blk_cache, blk_ssm, blk_fa)
            finally:
                controller.set_pass_active(False)

        h_coda = eng._run_zone(s_out, tok_arr, b_end, len(eng.model.layers), coda_cache, coda_ssm, coda_fa)
        if not return_logits:
            return None
        mixed = eng.model.hyper_connection_mixer(h_coda)
        if desuppress_sidecar is not None:
            mixed = desuppress_sidecar(mixed)
        return eng.project_logits(mixed)

    in_thinking = bool(enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID)
    loop_on = in_thinking or (not controller.config.stepdown_after_think)
    tok_arr = mx.array([prompt_ids], dtype=mx.int32)
    first_logits = None
    for idx in range(0, tok_arr.shape[1], prefill_chunk):
        chunk = tok_arr[:, idx : idx + prefill_chunk]
        is_last = idx + prefill_chunk >= tok_arr.shape[1]
        first_logits = _step_tokens(chunk, loop_active=loop_on, return_logits=is_last)
        mx.eval([c.state for c in full_cache if c.state is not None])
    assert first_logits is not None
    p_margin = top2_logit_margin(first_logits[0, -1])

    t_dec = time.perf_counter()
    generated: List[int] = []
    pass_counts: Dict[int, int] = {1: 0, 2: 0}
    stepdown_idx: Optional[int] = None

    next_tok = int(mx.argmax(first_logits[0, -1]).item())
    pass_counts[2 if loop_on else 1] += 1

    for step_i in range(max_tokens):
        if next_tok in EOS_TOKEN_IDS:
            break
        generated.append(next_tok)
        if next_tok == THINK_OPEN_ID:
            in_thinking = True
        elif next_tok == THINK_CLOSE_ID:
            in_thinking = False
            if controller.config.stepdown_after_think and loop_on:
                loop_on = False
                stepdown_idx = len(generated)
        if len(generated) >= max_tokens:
            break

        inp = mx.array([[next_tok]], dtype=mx.int32)
        lg = _step_tokens(inp, loop_active=loop_on, return_logits=True)
        assert lg is not None
        nxt_arr = mx.argmax(lg[0, -1])
        if (step_i + 1) % 32 == 0:
            mx.eval([c.state for c in full_cache if c.state is not None])
        mx.eval(nxt_arr)
        next_tok = int(nxt_arr.item())
        pass_counts[2 if loop_on else 1] += 1

    controller.set_pass_active(False)
    t_end = time.perf_counter()
    mx.eval([c.state for c in full_cache if c.state is not None])
    decode_s = max(1e-6, t_end - t_dec)

    if THINK_CLOSE_ID in generated:
        cp = generated.index(THINK_CLOSE_ID)
        think_ids, ans_ids = generated[:cp], generated[cp + 1 :]
    elif enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID:
        think_ids, ans_ids = generated, []
    else:
        think_ids, ans_ids = [], generated

    tot_steps = sum(pass_counts.values())
    mean_p = sum(k * v for k, v in pass_counts.items()) / max(1, tot_steps)
    mx.clear_cache()

    return GenerationResult(
        text=eng.tokenizer.decode(generated, skip_special_tokens=False),
        thinking_text=eng.tokenizer.decode(think_ids, skip_special_tokens=True).strip(),
        answer_text=eng.tokenizer.decode(ans_ids, skip_special_tokens=True).strip(),
        token_ids=generated,
        total_tokens=len(generated),
        thinking_tokens=len(think_ids),
        answer_tokens=len(ans_ids),
        mean_effective_passes=round(mean_p, 3),
        prompt_margin=round(p_margin, 3),
        stepdown_token_idx=stepdown_idx,
        wall_s=round(t_end - t0, 3),
        decode_s=round(decode_s, 3),
        decode_tok_per_s=round(len(generated) / decode_s, 2),
        pass_counts={k: v for k, v in pass_counts.items() if v > 0},
    )
