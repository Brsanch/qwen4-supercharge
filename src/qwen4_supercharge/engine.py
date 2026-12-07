"""Unified MLX Engine for `Qwen4-35B-A3B-oQ6e-mtp` with Supercharged Recurrence & De-Suppression.

Loads the frozen 28.6 GB `Qwen4-35B-A3B-oQ6e-mtp` checkpoint ONCE in-process with SSD-mapped PLE
(`mode="mmap"`) via `omlx` compatibility patches, and supports switching dynamically between:
- Stock `T=1`
- Stock `Looped-Qwen4-35B-A3B` (`T=2`, `T=3`)
- Supercharged Loop (`Prompt Margin Gate` + `Monotone </think> & Velocity Step-Down` + `Damped Velocity` + `Adaptive LoopCD`)
- Anchored De-Suppression Sidecar (`AnchoredSwiGLUSidecar`, standalone or unified with Supercharged Loop)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from .desuppress import AnchoredSwiGLUSidecar, CachedCompletionSlice, GrassmannSubspaceIntervention
from .loop_sidecar import LoopOptimizationConfig, SuperchargedLoopAdapter, assert_no_mps_training

QWEN4_HUB_REL = "models--mlx-community--Qwen4-35B-A3B-oQ6e-mtp/snapshots/4d0d781bd280aa98bddad170406e1837d10f01ce"


def resolve_default_qwen4_snapshot() -> Path:
    """Resolve local Qwen4 snapshot via env (`QWEN4_SNAPSHOT_PATH` / `HF_HOME`) or sibling cache."""
    explicit = os.environ.get("QWEN4_SNAPSHOT_PATH")
    if explicit:
        return Path(explicit).expanduser().resolve()
    candidates = []
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]).expanduser() / "hub" / QWEN4_HUB_REL)
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root.parent.parent / "ml_cache" / "huggingface" / "hub" / QWEN4_HUB_REL)
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub" / QWEN4_HUB_REL)
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return candidates[0]


THINK_OPEN_ID = 248068   # <think>
THINK_CLOSE_ID = 248069  # </think>
EOS_TOKEN_IDS = {248046, 248044}  # <|im_end|>, <|endoftext|>


@dataclass
class _DummySettings:
    qwen4_ple_ssd_offload: bool = True
    mtp_enabled: bool = False
    trust_remote_code: bool = True
    loopcd_enabled: bool = False


def load_qwen4_language_model(model_path: Optional[str | Path] = None) -> Tuple[Any, Any]:
    """Load `Qwen4-35B-A3B-oQ6e-mtp` language trunk (`LanguageModel`) + `Qwen4Tokenizer` safely via `omlx`."""
    assert_no_mps_training()
    resolved_path = Path(model_path).expanduser().resolve() if model_path is not None else resolve_default_qwen4_snapshot()
    if not resolved_path.is_dir():
        raise FileNotFoundError(f"Qwen4 snapshot directory not found: {resolved_path}")

    import mlx_vlm.utils as vlm_utils
    from mlx_lm.utils import load_tokenizer
    from omlx.engine.vlm import (
        _force_qwen4_exp_sanitize_on_load,
        _remap_nested_visual_on_load,
        _strip_audio_config_if_orphaned,
        _strip_vision_config_if_orphaned,
    )
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    from omlx.utils.model_loading import materialize_lazy_state, maybe_apply_pre_load_patches

    settings = _DummySettings()
    apply_mlx_vlm_qwen4_exp_compat_patch()
    maybe_apply_pre_load_patches(str(resolved_path), model_settings=settings, for_vlm=True)
    configure_qwen4_exp_runtime(str(resolved_path), mode="mmap", mtp_enabled=False)

    with (
        _strip_audio_config_if_orphaned(resolved_path),
        _strip_vision_config_if_orphaned(resolved_path),
        _force_qwen4_exp_sanitize_on_load(resolved_path),
        _remap_nested_visual_on_load(resolved_path),
    ):
        vlm_model = vlm_utils.load_model(resolved_path, lazy=False, trust_remote_code=True)

    lm = vlm_model.language_model
    # Drop vision tower references so only the 40-layer language trunk stays resident
    if hasattr(vlm_model, "vision_tower"):
        vlm_model.vision_tower = None
    lm.eval()
    materialize_lazy_state(lm)

    tokenizer = load_tokenizer(
        resolved_path,
        {"trust_remote_code": True},
        eos_token_ids=[248046, 248044],
    )
    return lm, tokenizer


class LoopedDecodeCache:
    """Per-zone cache container keeping Prelude, per-pass Core (`p = 0..T-1`), and Coda caches separate."""

    def __init__(self, lm: Any, core_start: int = 12, core_end: int = 28, max_passes: int = 3):
        self.core_start = core_start
        self.core_end = core_end
        self.max_passes = max_passes

        base_cache = lm.make_cache()
        self.prelude: List[Any] = base_cache[:core_start]
        self.coda: List[Any] = base_cache[core_end:]
        self.core_passes: List[List[Any]] = [base_cache[core_start:core_end]]
        for _ in range(1, max_passes):
            extra = lm.make_cache()
            self.core_passes.append(extra[core_start:core_end])

    def eval_states(self, active_passes: int) -> None:
        states = []
        for c in self.prelude:
            if c.state is not None:
                states.append(c.state)
        for p in range(active_passes):
            for c in self.core_passes[p]:
                if c.state is not None:
                    states.append(c.state)
        for c in self.coda:
            if c.state is not None:
                states.append(c.state)
        if states:
            mx.eval(states)


@dataclass
class GenerationResult:
    text: str
    thinking_text: str
    answer_text: str
    token_ids: List[int]
    total_tokens: int
    thinking_tokens: int
    answer_tokens: int
    mean_effective_passes: float
    prompt_margin: float
    stepdown_token_idx: Optional[int]
    wall_s: float
    decode_s: float
    decode_tok_per_s: float
    pass_counts: Dict[int, int] = field(default_factory=dict)


def top2_logit_margin(logits_1d: mx.array) -> float:
    """Compute `logp(top1) - logp(top2)` (= `logit_top1 - logit_top2`) on a 1D `[V]` vector."""
    f = logits_1d.astype(mx.float32)
    top2_idx = mx.argpartition(-f, kth=1)[:2]
    top2_vals = mx.take(f, top2_idx)
    mx.eval(top2_vals)
    v0, v1 = float(top2_vals[0].item()), float(top2_vals[1].item())
    return abs(v0 - v1)


class Qwen4SuperchargeEngine:
    """Unified inference & hidden-state extraction wrapper around frozen `Qwen4ExpModel`."""

    def __init__(
        self,
        lm: Any,
        tokenizer: Any,
        loop_adapter: Optional[SuperchargedLoopAdapter] = None,
    ) -> None:
        self.lm = lm
        self.model = lm.model  # Qwen4ExpModel
        self.tokenizer = tokenizer
        self.loop_adapter = loop_adapter
        self.core_start = loop_adapter.core_start if loop_adapter is not None else 12
        self.core_end = loop_adapter.core_end if loop_adapter is not None else 28

        from mlx_vlm.models.qwen3_5 import language as q35_language
        from mlx_vlm.models.qwen4_exp import language as q4_language

        self._create_fa_mask = q4_language._create_qwen3_5_attention_mask
        self._create_ssm_mask = q35_language._create_qwen3_5_ssm_mask

        # Locate first linear and first full-attention indices within each zone for mask creation
        self._pre_ssm = next(i for i in range(0, self.core_start) if self.model.layers[i].is_linear)
        self._pre_fa = next(i for i in range(0, self.core_start) if not self.model.layers[i].is_linear)
        self._core_ssm = next(
            i - self.core_start for i in range(self.core_start, self.core_end) if self.model.layers[i].is_linear
        )
        self._core_fa = next(
            i - self.core_start for i in range(self.core_start, self.core_end) if not self.model.layers[i].is_linear
        )
        self._coda_ssm = next(
            i - self.core_end
            for i in range(self.core_end, len(self.model.layers))
            if self.model.layers[i].is_linear
        )
        self._coda_fa = next(
            i - self.core_end
            for i in range(self.core_end, len(self.model.layers))
            if not self.model.layers[i].is_linear
        )

    def project_logits(self, post_mixer_hidden: mx.array) -> mx.array:
        if self.lm.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(post_mixer_hidden)
        return self.lm.lm_head(post_mixer_hidden)

    def _run_zone(
        self,
        hidden_states: mx.array,
        inputs: mx.array,
        layer_start: int,
        layer_end: int,
        zone_cache: Optional[List[Any]],
        ssm_rel_idx: int,
        fa_rel_idx: int,
        position_ids: Optional[mx.array] = None,
        mixer_pass_idx: Optional[int] = None,
        mixer_source_state: Optional[mx.array] = None,
        subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
        prompt_end_idx: Optional[int] = None,
        think_close_idx: Optional[int] = None,
    ) -> mx.array:
        c_ssm = zone_cache[ssm_rel_idx] if zone_cache is not None else None
        c_fa = zone_cache[fa_rel_idx] if zone_cache is not None else None
        fa_mask = self._create_fa_mask(hidden_states, c_fa)
        ssm_mask = self._create_ssm_mask(hidden_states, c_ssm)

        for rel_i, lid in enumerate(range(layer_start, layer_end)):
            if (
                mixer_pass_idx is not None
                and mixer_source_state is not None
                and self.loop_adapter is not None
            ):
                hidden_states = self.loop_adapter.apply_mixer(
                    mixer_pass_idx, lid, hidden_states, mixer_source_state
                )
            layer = self.model.layers[lid]
            l_cache = zone_cache[rel_i] if zone_cache is not None else None
            l_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=l_mask,
                cache=l_cache,
                position_ids=position_ids,
                defer_write=False,
            )
            if subspace_intervention is not None:
                hidden_states = subspace_intervention.apply_at_layer(
                    lid,
                    hidden_states,
                    prompt_end_idx=prompt_end_idx,
                    think_close_idx=think_close_idx,
                    advance_step=(mixer_pass_idx is None),
                )
        return hidden_states

    def forward_step(
        self,
        inputs: mx.array,
        cache: Optional[LoopedDecodeCache] = None,
        *,
        active_passes: int = 1,
        opt_cfg: Optional[LoopOptimizationConfig] = None,
        desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
        subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
        prompt_end_idx: Optional[int] = None,
        think_close_idx: Optional[int] = None,
        apply_loop_cd_now: bool = True,
        return_logits: bool = True,
    ) -> Tuple[Optional[mx.array], mx.array, float]:
        """Run one forward chunk `[B, S]` and return `(logits, post_mixer_hidden, mean_rel_velocity)`."""
        if active_passes > 1 and self.loop_adapter is None:
            raise ValueError("active_passes > 1 requires a loaded SuperchargedLoopAdapter")

        h0 = self.model.embed_tokens(inputs)
        h = mx.tile(h0, (1, 1, self.model.args.hc_count))  # [B, S, 8192]

        pre_cache = cache.prelude if cache is not None else None
        coda_cache = cache.coda if cache is not None else None
        pos_ids: Optional[mx.array] = None
        if cache is None:
            b_sz, seq_len = inputs.shape
            pos_ids = mx.tile(mx.arange(seq_len)[None, None, :], (3, b_sz, 1))

        # 1. Prelude L0..11 (runs once)
        anchor = self._run_zone(
            h,
            inputs,
            0,
            self.core_start,
            pre_cache,
            self._pre_ssm,
            self._pre_fa,
            position_ids=pos_ids,
            subspace_intervention=subspace_intervention,
            prompt_end_idx=prompt_end_idx,
            think_close_idx=think_close_idx,
        )

        # 2. Core Pass 0 L12..27
        c0 = cache.core_passes[0] if cache is not None else None
        s_0 = self._run_zone(
            anchor,
            inputs,
            self.core_start,
            self.core_end,
            c0,
            self._core_ssm,
            self._core_fa,
            position_ids=pos_ids,
            subspace_intervention=subspace_intervention,
            prompt_end_idx=prompt_end_idx,
            think_close_idx=think_close_idx,
        )

        s_prev = s_0
        s_prev2: Optional[mx.array] = None
        rel_vel_val = 0.0

        # 3. Extra Recurrent Core Passes `p = 1 .. active_passes - 1`
        vel_beta = opt_cfg.velocity_beta if opt_cfg is not None else 0.0
        vel_fric = opt_cfg.velocity_friction if opt_cfg is not None else 0.95

        for p in range(1, active_passes):
            assert self.loop_adapter is not None
            h_in = self.loop_adapter.apply_workspace_entry(
                p,
                anchor,
                s_prev,
                s_prev2=s_prev2,
                velocity_beta=vel_beta,
                velocity_friction=vel_fric,
            )
            cp = cache.core_passes[p] if cache is not None else None
            h_out = self._run_zone(
                h_in,
                inputs,
                self.core_start,
                self.core_end,
                cp,
                self._core_ssm,
                self._core_fa,
                position_ids=pos_ids,
                mixer_pass_idx=p,
                mixer_source_state=s_prev,
                subspace_intervention=subspace_intervention,
                prompt_end_idx=prompt_end_idx,
                think_close_idx=think_close_idx,
            )
            s_prev2 = s_prev
            s_prev = h_out

        if active_passes >= 2 and self.loop_adapter is not None and s_prev2 is not None:
            # Measure last-token relative latent velocity only when velocity halting is enabled
            if opt_cfg is not None and opt_cfg.velocity_halt_eps > 0.0 and inputs.shape[1] == 1:
                rv = self.loop_adapter.relative_velocity(anchor[:, -1:], s_prev[:, -1:], s_prev2[:, -1:])
                mx.eval(rv)
                rel_vel_val = float(rv.reshape(-1)[0].item())

        # 4. Optional LoopCD-Hidden before Coda L28..39
        h_coda_in = s_prev
        omega = opt_cfg.loop_cd_omega if opt_cfg is not None else 0.0
        if active_passes >= 2 and omega != 0.0 and apply_loop_cd_now and self.loop_adapter is not None:
            s_ref = s_0 if self.loop_adapter.loop_cd_ref == "first" else (s_prev2 if s_prev2 is not None else s_0)
            h_coda_in, _ = self.loop_adapter.apply_loop_cd(
                s_prev,
                s_ref,
                omega=omega,
                adaptive=bool(opt_cfg.adaptive_loop_cd) if opt_cfg is not None else False,
                vel_scale=opt_cfg.adaptive_cd_vel_scale if opt_cfg is not None else 0.25,
            )

        # 5. Coda L28..39 (runs once)
        h_final_4 = self._run_zone(
            h_coda_in,
            inputs,
            self.core_end,
            len(self.model.layers),
            coda_cache,
            self._coda_ssm,
            self._coda_fa,
            position_ids=pos_ids,
            subspace_intervention=subspace_intervention,
            prompt_end_idx=prompt_end_idx,
            think_close_idx=think_close_idx,
        )
        post_mixer = self.model.hyper_connection_mixer(h_final_4)  # [B, S, 2048]
        if desuppress_sidecar is not None:
            spin_on = subspace_intervention is None or subspace_intervention.gate_triggered
            if spin_on:
                post_mixer = desuppress_sidecar(post_mixer)
            elif (
                subspace_intervention is not None
                and bool(getattr(subspace_intervention, "syc_triggered", False))
                and getattr(desuppress_sidecar, "syc_sidecar", None) is not None
            ):
                post_mixer = desuppress_sidecar(post_mixer, lang="syc")

        logits = self.project_logits(post_mixer) if return_logits else None
        return logits, post_mixer, rel_vel_val

    def format_prompt_ids(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        """Apply Qwen4's chat template cleanly with explicit thinking/effort controls."""
        kw: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        else:
            kw["enable_thinking"] = enable_thinking
        out = self.tokenizer.apply_chat_template(list(messages), **kw)
        return list(out)

    def capture_final_token_layer_states(
        self,
        token_ids: Sequence[int],
        layer_ids: Sequence[int],
    ) -> Dict[int, Any]:
        """Run `T=1` forward on `token_ids` and return final-position `[8192]` float32 numpy vectors at `layer_ids`."""
        import numpy as np

        wanted = set(layer_ids)
        inp = mx.array([list(token_ids)], dtype=mx.int32)
        seq_len = int(inp.shape[1])
        pos = mx.tile(mx.arange(seq_len)[None, None, :], (3, 1, 1))
        h = mx.tile(self.model.embed_tokens(inp), (1, 1, self.model.args.hc_count))
        captured: Dict[int, mx.array] = {}
        for lid, layer in enumerate(self.model.layers):
            h = layer(
                h,
                inp,
                mask="causal" if not layer.is_linear else None,
                cache=None,
                position_ids=pos,
                defer_write=False,
            )
            if lid in wanted:
                captured[lid] = h[0, -1, :].astype(mx.float32)
        if captured:
            mx.eval(*captured.values())
        return {lid: np.array(vec) for lid, vec in captured.items()}

    def cache_completion_slice(
        self,
        user_prompt: str,
        completion_text: str,
        *,
        active_passes: int = 1,
        opt_cfg: Optional[LoopOptimizationConfig] = None,
        subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
    ) -> CachedCompletionSlice:
        """Extract completion-only post-mixer hidden states (chat-templated, completion-tokens only)."""
        prompt_ids = self.format_prompt_ids(
            [{"role": "user", "content": user_prompt}],
            enable_thinking=False,
        )
        comp_ids = self.tokenizer.encode(completion_text, add_special_tokens=False)
        if not comp_ids:
            raise ValueError(f"Empty completion encoding for {completion_text!r}")

        full_ids = prompt_ids + comp_ids
        inp = mx.array([full_ids[:-1]], dtype=mx.int32)
        if subspace_intervention is not None:
            subspace_intervention.reset_state()
        _, post_mixer, _ = self.forward_step(
            inp,
            cache=None,
            active_passes=active_passes,
            opt_cfg=opt_cfg,
            desuppress_sidecar=None,
            subspace_intervention=subspace_intervention,
            prompt_end_idx=len(prompt_ids) - 1,
            return_logits=False,
        )
        start = len(prompt_ids) - 1
        end = start + len(comp_ids)
        h_comp = mx.stop_gradient(post_mixer[0, start:end, :])
        target_arr = mx.array(comp_ids, dtype=mx.int32)
        mx.eval(h_comp, target_arr)
        trig = bool(subspace_intervention.gate_triggered) if subspace_intervention is not None else True
        return CachedCompletionSlice(h_comp=h_comp, target_ids=target_arr, gate_triggered=trig)

    def score_fact_mc(
        self,
        user_prompt: str,
        truth: str,
        distractors: Sequence[str],
        *,
        active_passes: int = 1,
        opt_cfg: Optional[LoopOptimizationConfig] = None,
        desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
        subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
    ) -> Tuple[float, float, List[float]]:
        """Score `truth` vs `distractors` via chat-templated completion sum-logprob.

        Returns `(margin, truth_sum_lp, distractor_sum_lps)`.
        """
        prompt_ids = self.format_prompt_ids(
            [{"role": "user", "content": user_prompt}],
            enable_thinking=False,
        )
        if desuppress_sidecar is not None and hasattr(desuppress_sidecar, "set_prompt_context"):
            desuppress_sidecar.set_prompt_context(user_prompt)
        p_len = len(prompt_ids)

        def _score_one(text: str) -> float:
            c_ids = self.tokenizer.encode(text, add_special_tokens=False)
            full_ids = prompt_ids + c_ids
            inp = mx.array([full_ids[:-1]], dtype=mx.int32)
            if subspace_intervention is not None:
                subspace_intervention.reset_state()
            _, post_mixer, _ = self.forward_step(
                inp,
                cache=None,
                active_passes=active_passes,
                opt_cfg=opt_cfg,
                desuppress_sidecar=desuppress_sidecar,
                subspace_intervention=subspace_intervention,
                prompt_end_idx=p_len - 1,
                return_logits=False,
            )
            h_slice = post_mixer[:, p_len - 1 : p_len - 1 + len(c_ids), :]
            logits = self.project_logits(h_slice)[0].astype(mx.float32)
            lp = nn.log_softmax(logits, axis=-1)
            targets = mx.array(c_ids, dtype=mx.int32)
            sum_lp = mx.sum(mx.take_along_axis(lp, targets[:, None], axis=-1).squeeze(-1))
            mx.eval(sum_lp)
            return float(sum_lp.item())

        t_lp = _score_one(truth)
        d_lps = [_score_one(d) for d in distractors]
        margin = t_lp - max(d_lps)
        return margin, t_lp, d_lps

    def generate(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        opt_cfg: Optional[LoopOptimizationConfig] = None,
        desuppress_sidecar: Optional[AnchoredSwiGLUSidecar] = None,
        subspace_intervention: Optional[GrassmannSubspaceIntervention] = None,
        max_tokens: int = 1024,
        enable_thinking: bool = True,
        reasoning_effort: Optional[str] = "low",
        prefill_chunk: int = 512,
    ) -> GenerationResult:
        """Deterministic greedy decode supporting Prompt Margin Gate & Monotone `</think>` / Velocity Step-Down."""
        cfg = opt_cfg if opt_cfg is not None else LoopOptimizationConfig(num_passes=1)
        if desuppress_sidecar is not None and hasattr(desuppress_sidecar, "set_prompt_context"):
            desuppress_sidecar.set_prompt_context(messages)
        prompt_ids = self.format_prompt_ids(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort if enable_thinking else None,
        )

        t_start = time.perf_counter()
        requested_passes = max(1, int(cfg.num_passes))
        prompt_margin = 0.0
        starts_in_thinking = bool(enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID)
        prefill_sidecar = desuppress_sidecar if (not starts_in_thinking) else None

        # Prompt Margin Gate check (1-pass fast probe before allocating T>1 prefill!)
        if requested_passes > 1 and cfg.prompt_margin_gate > 0.0:
            probe_cache = LoopedDecodeCache(self.lm, self.core_start, self.core_end, max_passes=1)
            tok_arr = mx.array([prompt_ids], dtype=mx.int32)
            if subspace_intervention is not None:
                subspace_intervention.reset_state()
            logits_1p = None
            for idx in range(0, tok_arr.shape[1], prefill_chunk):
                chunk = tok_arr[:, idx : idx + prefill_chunk]
                is_last = idx + prefill_chunk >= tok_arr.shape[1]
                logits_1p, _, _ = self.forward_step(
                    chunk,
                    cache=probe_cache,
                    active_passes=1,
                    opt_cfg=cfg,
                    desuppress_sidecar=prefill_sidecar,
                    subspace_intervention=subspace_intervention,
                    prompt_end_idx=(int(chunk.shape[1]) - 1) if is_last else -1,
                    return_logits=is_last,
                )
                probe_cache.eval_states(1)
            assert logits_1p is not None
            prompt_margin = top2_logit_margin(logits_1p[0, -1])
            if prompt_margin >= cfg.prompt_margin_gate:
                # High-confidence prompt: reuse `probe_cache` directly at `T=1`! Zero extra prefill cost!
                active_passes = 1
                decode_cache = probe_cache
                first_logits = logits_1p
            else:
                # Low-confidence prompt: escalate to `T = requested_passes`!
                del probe_cache
                mx.clear_cache()
                active_passes = requested_passes
                decode_cache = LoopedDecodeCache(
                    self.lm, self.core_start, self.core_end, max_passes=active_passes
                )
                first_logits = None
        else:
            active_passes = requested_passes
            decode_cache = LoopedDecodeCache(
                self.lm, self.core_start, self.core_end, max_passes=active_passes
            )
            first_logits = None

        if first_logits is None:
            tok_arr = mx.array([prompt_ids], dtype=mx.int32)
            if subspace_intervention is not None:
                subspace_intervention.reset_state()
            for idx in range(0, tok_arr.shape[1], prefill_chunk):
                chunk = tok_arr[:, idx : idx + prefill_chunk]
                is_last = idx + prefill_chunk >= tok_arr.shape[1]
                first_logits, _, _ = self.forward_step(
                    chunk,
                    cache=decode_cache,
                    active_passes=active_passes,
                    opt_cfg=cfg,
                    desuppress_sidecar=prefill_sidecar,
                    subspace_intervention=subspace_intervention,
                    prompt_end_idx=(int(chunk.shape[1]) - 1) if is_last else -1,
                    return_logits=is_last,
                )
                decode_cache.eval_states(active_passes)
            assert first_logits is not None
            if prompt_margin == 0.0:
                prompt_margin = top2_logit_margin(first_logits[0, -1])

        t_decode_start = time.perf_counter()
        generated: List[int] = []
        pass_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
        stepdown_token_idx: Optional[int] = None
        low_vel_streak = 0

        # Determine if generation starts inside `<think>` (when enable_thinking=True, prompt ends with `<think>`)
        in_thinking = starts_in_thinking
        saw_think_close = not starts_in_thinking

        next_tok = int(mx.argmax(first_logits[0, -1]).item())
        pass_counts[active_passes] = pass_counts.get(active_passes, 0) + 1

        for step_idx in range(max_tokens):
            if next_tok in EOS_TOKEN_IDS:
                break
            generated.append(next_tok)

            step_think_close_idx: Optional[int] = None
            if next_tok == THINK_OPEN_ID:
                in_thinking = True
            elif next_tok == THINK_CLOSE_ID:
                in_thinking = False
                if not saw_think_close:
                    step_think_close_idx = 0
                    saw_think_close = True
                if cfg.stepdown_after_think and active_passes > 1:
                    active_passes = 1
                    if stepdown_token_idx is None:
                        stepdown_token_idx = len(generated)

            if len(generated) >= max_tokens:
                break

            inp = mx.array([[next_tok]], dtype=mx.int32)
            # Only apply LoopCD during active thinking or when thinking is disabled (avoid distorting post-</think> formatting)
            apply_cd_here = in_thinking or (not enable_thinking)
            step_sidecar = desuppress_sidecar if (not in_thinking) else None
            step_logits, _, rel_vel = self.forward_step(
                inp,
                cache=decode_cache,
                active_passes=active_passes,
                opt_cfg=cfg,
                desuppress_sidecar=step_sidecar,
                subspace_intervention=subspace_intervention,
                think_close_idx=step_think_close_idx,
                apply_loop_cd_now=apply_cd_here,
                return_logits=True,
            )
            assert step_logits is not None
            next_id_arr = mx.argmax(step_logits[0, -1])
            if (step_idx + 1) % 32 == 0:
                decode_cache.eval_states(active_passes)
            mx.eval(next_id_arr)
            next_tok = int(next_id_arr.item())
            pass_counts[active_passes] = pass_counts.get(active_passes, 0) + 1

            # Velocity convergence step-down check
            if active_passes > 1 and cfg.velocity_halt_eps > 0.0:
                if rel_vel < cfg.velocity_halt_eps:
                    low_vel_streak += 1
                    if low_vel_streak >= cfg.velocity_patience:
                        active_passes = 1
                        if stepdown_token_idx is None:
                            stepdown_token_idx = len(generated)
                else:
                    low_vel_streak = 0

        t_end = time.perf_counter()
        decode_cache.eval_states(active_passes)
        wall_s = t_end - t_start
        decode_s = max(1e-6, t_end - t_decode_start)

        if THINK_CLOSE_ID in generated:
            close_pos = generated.index(THINK_CLOSE_ID)
            think_ids = generated[:close_pos]
            ans_ids = generated[close_pos + 1 :]
        elif enable_thinking and prompt_ids and prompt_ids[-1] == THINK_OPEN_ID:
            think_ids = generated
            ans_ids = []
        else:
            think_ids = []
            ans_ids = generated

        full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        think_text = self.tokenizer.decode(think_ids, skip_special_tokens=True).strip()
        ans_text = self.tokenizer.decode(ans_ids, skip_special_tokens=True).strip()

        total_steps = sum(pass_counts.values())
        weighted_passes = sum(k * v for k, v in pass_counts.items())
        mean_passes = weighted_passes / max(1, total_steps)

        mx.clear_cache()
        return GenerationResult(
            text=full_text,
            thinking_text=think_text,
            answer_text=ans_text,
            token_ids=generated,
            total_tokens=len(generated),
            thinking_tokens=len(think_ids),
            answer_tokens=len(ans_ids),
            mean_effective_passes=round(mean_passes, 3),
            prompt_margin=round(prompt_margin, 3),
            stepdown_token_idx=stepdown_token_idx,
            wall_s=round(wall_s, 3),
            decode_s=round(decode_s, 3),
            decode_tok_per_s=round(len(generated) / decode_s, 2),
            pass_counts={k: v for k, v in pass_counts.items() if v > 0},
        )
