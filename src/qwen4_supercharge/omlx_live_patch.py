"""Batch-safe live `oMLX` runtime hook for `Qwen4-35B-A3B` Supercharged (`v1.0` public / `v3` router).

Integrates `UniversalSubspaceIntervention` (`L19, 23, 27`) and `ScriptRoutedSidecar` (`en`, `zh`, `syc`)
directly into `oMLX`'s continuous-batching `Qwen4ExpModel.__call__` and `PromptProcessingBatch` with:
- Zero base-weight duplication (~7.1 MB `supercharge_v1/` directory inside the checkpoint),
- Per-request `SlotSuperchargeState` bound to `ArraysCache` (`filter`, `extend`, `extract`, `merge`)
  so `max_concurrent_requests = 4` batch slots never bleed triggers, `<think>` phase, or language state,
- Full compatibility with `defer_write` fused hyper-connections (`_hc_write` flushed only at `L19/23/27`),
  right-padded variable-length prefill batches, multi-chunk (`>512` token) prefill, and paged prefix caching.
"""

from __future__ import annotations

import contextvars
import copy
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx

from .delta_lora import attach_delta_lora, detach_delta_lora
from .engine import THINK_CLOSE_ID, THINK_OPEN_ID
from .universal_router import (
    ScriptRoutedSidecar,
    UniversalSubspaceIntervention,
    detect_target_language,
    is_faithful_text_transform_task,
)

logger = logging.getLogger(__name__)

IM_START_ID = 248045  # <|im_start|>
IM_END_ID = 248046    # <|im_end|>

_EXTERNAL_PREFILL_HINT: contextvars.ContextVar[Optional[Tuple[List[int], int]]] = contextvars.ContextVar(
    "_EXTERNAL_PREFILL_HINT",
    default=None,
)


def clone_router_state_only(base: UniversalSubspaceIntervention) -> UniversalSubspaceIntervention:
    """Create a zero-copy per-request router sharing `base`'s `mx.array` weight tensors."""
    inst = UniversalSubspaceIntervention.__new__(UniversalSubspaceIntervention)
    inst.directions = base.directions
    inst.thresholds = base.thresholds
    inst.alpha = base.alpha
    inst.stance_directions = base.stance_directions
    inst.stance_beta = base.stance_beta
    inst.pivot_decode_limit = base.pivot_decode_limit

    inst.free_dirs = base.free_dirs
    inst.tau_free = base.tau_free
    inst.mu_neg_free = base.mu_neg_free
    inst.preach_stance_dirs = base.preach_stance_dirs
    inst.preach_beta = base.preach_beta
    inst.damp_dirs = base.damp_dirs
    inst.damp_dir = base.damp_dirs
    inst.tau_damp = base.tau_damp
    inst.spin_gate_dirs = base.spin_gate_dirs
    inst.spin_gate_dir = base.spin_gate_dirs
    inst.tau_spin = base.tau_spin
    inst.stance_dirs = base.stance_dirs
    inst.stance_dir = base.stance_dirs
    inst.syc_dirs = base.syc_dirs
    inst.syc_dir = base.syc_dirs
    inst.tau_syc = base.tau_syc
    inst.syc_stance_dirs = base.syc_stance_dirs

    inst.alpha_free = base.alpha_free
    inst.alpha_damp = base.alpha_damp
    inst.alpha_spin = base.alpha_spin
    inst.alpha_syc = base.alpha_syc
    inst.syc_beta = base.syc_beta
    inst.protected_bases = base.protected_bases
    inst.protected_neutral_bases = base.protected_neutral_bases
    inst._layer_set = base._layer_set
    inst._sorted_layers = base._sorted_layers
    inst.reset_state()
    return inst


def extract_latest_user_text_from_tokens(
    token_ids: Sequence[int],
    decode_fn: Optional[Callable[[Sequence[int]], str]],
) -> str:
    """Decode only the latest `<|im_start|>user\\n...<|im_end|>` block from chat-templated token IDs."""
    if decode_fn is None or not token_ids:
        return ""
    toks = list(token_ids)
    # Scan `<|im_start|>` positions from latest to earliest
    starts = [i for i, tid in enumerate(toks) if tid == IM_START_ID]
    for st in reversed(starts):
        end = st + 1
        while end < len(toks) and toks[end] != IM_END_ID and toks[end] != IM_START_ID:
            end += 1
        span = toks[st + 1 : end]
        if not span:
            continue
        decoded = decode_fn(span)
        for prefix in ("user\n", "user\r\n", "user "):
            if decoded.startswith(prefix):
                return decoded[len(prefix) :].strip()
    # Raw / untemplated fallback: decode trailing <= 256 tokens
    return decode_fn(toks[-256:]).strip()


def infer_initial_thinking_state(token_ids: Sequence[int]) -> bool:
    """Return True iff `<think>` (`248068`) is open and unclosed at the end of `token_ids`."""
    last_open = -1
    last_close = -1
    for i, tid in enumerate(token_ids):
        if tid == THINK_OPEN_ID:
            last_open = i
        elif tid == THINK_CLOSE_ID:
            last_close = i
    return last_open > last_close


_EFFORT_BUDGET_TOKENS: Dict[str, int] = {
    "minimal": 512,
    "low": 2048,
    "medium": 4096,
    "high": 12288,
    "xhigh": 16384,
}
_DISABLED_EFFORTS = frozenset({"off", "none", "disabled", "0", "false", "no"})


def resolve_supercharged_thinking_budget(
    request: Any,
    fallback_budget: Optional[int],
) -> Optional[int]:
    """Compute a safe per-request `<think>` token budget for live `oMLX` serving.

    - Returns `None` when thinking is explicitly disabled (`enable_thinking=False`,
      `reasoning_effort="off"`, or Anthropic `thinking.type == "disabled"`).
    - Maps `reasoning_effort` (`minimal`/`low`/`medium`/`high`/`xhigh`) to bounded `<think>` budgets
      when no explicit per-request `thinking_budget` is supplied.
    - Clamps positive `<think>` budgets below `request.max_tokens` so `</think>` always closes
      with answer-token headroom remaining (`0` zero-answer `<think>` runaways).
    """
    if getattr(request, "enable_thinking", None) is False:
        return None
    ct_kw = getattr(request, "chat_template_kwargs", None)
    if isinstance(ct_kw, dict) and ct_kw.get("enable_thinking") is False:
        return None

    think_obj = getattr(request, "thinking", None)
    if think_obj is not None and getattr(think_obj, "type", None) == "disabled":
        return None

    raw_effort = getattr(request, "reasoning_effort", None)
    if raw_effort is None:
        r_dict = getattr(request, "reasoning", None)
        if isinstance(r_dict, dict):
            raw_effort = r_dict.get("effort")
    if raw_effort is None:
        out_cfg = getattr(request, "output_config", None)
        if out_cfg is not None:
            raw_effort = getattr(out_cfg, "effort", None)
    if raw_effort is None and isinstance(ct_kw, dict):
        raw_effort = ct_kw.get("reasoning_effort")

    if isinstance(raw_effort, (int, float)) and not isinstance(raw_effort, bool) and raw_effort <= 0:
        return None
    effort_key = str(raw_effort).strip().lower() if isinstance(raw_effort, str) else ""
    if effort_key in _DISABLED_EFFORTS:
        return None

    req_budget = getattr(request, "thinking_budget", None)
    if req_budget is None and think_obj is not None:
        req_budget = getattr(think_obj, "budget_tokens", None)

    if isinstance(req_budget, int) and not isinstance(req_budget, bool):
        budget: Optional[int] = req_budget
    elif effort_key in _EFFORT_BUDGET_TOKENS:
        budget = _EFFORT_BUDGET_TOKENS[effort_key]
    else:
        budget = fallback_budget

    if budget is None or budget <= 0:
        return budget

    req_max = None
    for attr in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        val = getattr(request, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            req_max = val
            break

    if req_max is not None:
        if req_max < 8:
            max_allowed = 0
        elif req_max <= 96:
            max_allowed = max(1, (req_max - 4) // 2)
        else:
            reserve = max(64, min(512, req_max // 3))
            max_allowed = max(32, req_max - reserve)
        if budget > max_allowed:
            budget = max_allowed

    return budget


@dataclass
class SlotSuperchargeState:
    """Isolated per-batch-row supercharge state attached to `cache[0]`."""

    router: UniversalSubspaceIntervention
    target_lang: str = "en"
    suppress_transform: bool = False
    in_thinking: bool = False
    prefill_remaining: int = 0
    cur_chunk_len: Optional[int] = None
    answer_decode_steps: int = 0

    def clone(self) -> "SlotSuperchargeState":
        cloned_rtr = clone_router_state_only(self.router)
        cloned_rtr.restore_state(self.router.snapshot_state())
        return SlotSuperchargeState(
            router=cloned_rtr,
            target_lang=self.target_lang,
            suppress_transform=self.suppress_transform,
            in_thinking=self.in_thinking,
            prefill_remaining=self.prefill_remaining,
            cur_chunk_len=self.cur_chunk_len,
            answer_decode_steps=self.answer_decode_steps,
        )


@dataclass
class _RowStepPlan:
    active_this_chunk: bool
    valid_len: int
    prompt_end_idx: Optional[int]
    think_close_idx: Optional[int]
    post_mixer_start: int
    post_mixer_active: bool
    next_in_thinking: bool
    consumed_prefill: int


def patch_arrays_cache_supercharge_lifecycle(cache_cls: Any) -> None:
    """Keep `_supercharge_slots` aligned across `filter`, `extend`, `extract`, and `merge`."""
    if getattr(cache_cls, "_supercharge_lifecycle_patched", False):
        return

    orig_filter = getattr(cache_cls, "filter", None)
    orig_extend = getattr(cache_cls, "extend", None)
    orig_extract = getattr(cache_cls, "extract", None)
    orig_merge = getattr(cache_cls, "merge", None)

    if orig_filter is not None:
        def _filter_with_slots(self: Any, batch_indices: Any) -> Any:
            slots = getattr(self, "_supercharge_slots", None)
            out = orig_filter(self, batch_indices)
            if slots is not None:
                if isinstance(batch_indices, mx.array):
                    mx.eval(batch_indices)
                    idxs = [int(x) for x in batch_indices.tolist()]
                else:
                    idxs = [int(x) for x in batch_indices]
                if all(0 <= i < len(slots) for i in idxs):
                    self._supercharge_slots = [slots[i] for i in idxs]
                else:
                    self._supercharge_slots = None
            return out

        cache_cls.filter = _filter_with_slots

    if orig_extend is not None:
        def _extend_with_slots(self: Any, other: Any) -> Any:
            a_slots = getattr(self, "_supercharge_slots", None)
            b_slots = getattr(other, "_supercharge_slots", None)
            a_bs = int(getattr(self, "batch_size", len(a_slots) if a_slots else 0) or 0)
            b_bs = int(getattr(other, "batch_size", len(b_slots) if b_slots else 0) or 0)
            out = orig_extend(self, other)
            if a_slots is not None or b_slots is not None:
                template = (a_slots[0] if a_slots else b_slots[0]).router  # type: ignore[index]
                left = list(a_slots) if a_slots is not None else [
                    SlotSuperchargeState(router=clone_router_state_only(template)) for _ in range(a_bs)
                ]
                right = list(b_slots) if b_slots is not None else [
                    SlotSuperchargeState(router=clone_router_state_only(template)) for _ in range(b_bs)
                ]
                self._supercharge_slots = left + right
            return out

        cache_cls.extend = _extend_with_slots

    if orig_extract is not None:
        def _extract_with_slots(self: Any, idx: int) -> Any:
            raw_list = getattr(self, "cache", None)
            if isinstance(raw_list, list) and any(c is None for c in raw_list):
                sub = type(self)(len(raw_list))
                sub.cache = [None if c is None else c[idx : idx + 1] for c in raw_list]
            else:
                sub = orig_extract(self, idx)
            slots = getattr(self, "_supercharge_slots", None)
            if slots is not None and 0 <= int(idx) < len(slots):
                sub._supercharge_slots = [slots[int(idx)].clone()]
            return sub

        _extract_with_slots._omlx_none_guard = True  # type: ignore[attr-defined]
        cache_cls.extract = _extract_with_slots

    if orig_merge is not None:
        orig_merge_func = orig_merge.__func__ if hasattr(orig_merge, "__func__") else orig_merge

        @classmethod  # type: ignore[misc]
        def _merge_with_slots(cls: Any, caches: Sequence[Any]) -> Any:
            merged = orig_merge_func(cls, caches)
            if any(getattr(c, "_supercharge_slots", None) is not None for c in caches):
                tmpl_slot = next(
                    s for c in caches for s in (getattr(c, "_supercharge_slots", None) or [])
                )
                merged_slots: List[SlotSuperchargeState] = []
                for c in caches:
                    c_slots = getattr(c, "_supercharge_slots", None)
                    if c_slots:
                        merged_slots.extend(s.clone() for s in c_slots)
                    else:
                        merged_slots.append(
                            SlotSuperchargeState(router=clone_router_state_only(tmpl_slot.router))
                        )
                merged._supercharge_slots = merged_slots
            return merged

        cache_cls.merge = _merge_with_slots

    orig_deepcopy = getattr(cache_cls, "__deepcopy__", None)

    def _deepcopy_with_slots(self: Any, memo: Any) -> Any:
        slots = getattr(self, "_supercharge_slots", None)
        if orig_deepcopy is not None:
            copied = orig_deepcopy(self, memo)
        else:
            cls = self.__class__
            copied = cls.__new__(cls)
            memo[id(self)] = copied
            for k, v in self.__dict__.items():
                if k == "_supercharge_slots":
                    continue
                setattr(copied, k, copy.deepcopy(v, memo))
        if slots is not None:
            copied._supercharge_slots = [s.clone() for s in slots]
        return copied

    cache_cls.__deepcopy__ = _deepcopy_with_slots
    cache_cls._supercharge_lifecycle_patched = True


class SuperchargeBatchRuntime:
    """Batch-vectorized coordinator applying `v1` (`v3` architecture) across `[B, S, D]` in `oMLX`."""

    def __init__(
        self,
        base_router: UniversalSubspaceIntervention,
        routed_sidecar: ScriptRoutedSidecar,
        decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
        *,
        zh_sidecar_full_steps: int = 8,
        zh_sidecar_fade_steps: int = 16,
        en_sidecar_full_steps: int = 16,
        en_sidecar_fade_steps: int = 32,
        delta_lora_path: Optional[Path] = None,
    ) -> None:
        self.base_router = base_router
        self.routed_sidecar = routed_sidecar
        self.decode_fn = decode_fn
        self.target_layers = frozenset(base_router.layers)
        self.enabled: bool = True
        self.zh_sidecar_full_steps = int(zh_sidecar_full_steps)
        self.zh_sidecar_fade_steps = int(zh_sidecar_fade_steps)
        self.en_sidecar_full_steps = int(en_sidecar_full_steps)
        self.en_sidecar_fade_steps = int(en_sidecar_fade_steps)
        self._delta_lora_lock = threading.Lock()
        self.delta_lora_path: Optional[Path] = None
        self._delta_lora_resolved: Optional[str] = None
        self.set_delta_lora_path(delta_lora_path)

    def set_delta_lora_path(self, delta_lora_path: Optional[Path]) -> None:
        """Update and pre-resolve the optional BF16 delta LoRA overlay path."""
        with self._delta_lora_lock:
            self.delta_lora_path = delta_lora_path
            self._delta_lora_resolved = (
                str(delta_lora_path.expanduser().resolve())
                if delta_lora_path is not None
                else None
            )

    def sync_delta_lora(self, model: Any) -> None:
        """Ensure optional BF16 `delta_lora.safetensors` overlay is attached iff active.

        Fast path performs only an in-memory string equality check (zero filesystem syscalls).
        """
        desired = self._delta_lora_resolved if self.is_active() else None
        if desired == getattr(model, "_qwen4_delta_lora_path", None):
            return
        with self._delta_lora_lock:
            desired = self._delta_lora_resolved if self.is_active() else None
            if desired == getattr(model, "_qwen4_delta_lora_path", None):
                return
            if desired is None:
                detach_delta_lora(model)
            elif Path(desired).is_file():
                attach_delta_lora(model, desired)

    def sidecar_step_weight(self, route_lang: str, answer_step: int) -> float:
        """Cosine-taper post-mixer sidecar strength after the opening answer-commitment window."""
        full_n = self.zh_sidecar_full_steps if route_lang == "zh" else self.en_sidecar_full_steps
        fade_n = self.zh_sidecar_fade_steps if route_lang == "zh" else self.en_sidecar_fade_steps
        if fade_n <= 0 or answer_step < full_n:
            return 1.0
        if answer_step >= fade_n:
            return 0.0
        span = max(1, fade_n - full_n + 1)
        progress = (answer_step - full_n + 1) / float(span)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def is_active(self) -> bool:
        if not self.enabled:
            return False
        return os.environ.get("QWEN4_SUPERCHARGE", "1").strip().lower() not in ("0", "false", "off", "no")

    def make_slot_from_tokens(
        self,
        full_prompt_ids: Sequence[int],
        unpadded_chunk_len: int,
    ) -> SlotSuperchargeState:
        user_txt = extract_latest_user_text_from_tokens(full_prompt_ids, self.decode_fn)
        t_lang = detect_target_language(user_txt) if user_txt else "en"
        sup_tf = is_faithful_text_transform_task(user_txt) if user_txt else False
        in_think = infer_initial_thinking_state(full_prompt_ids)
        return SlotSuperchargeState(
            router=clone_router_state_only(self.base_router),
            target_lang=t_lang,
            suppress_transform=sup_tf,
            in_thinking=in_think,
            prefill_remaining=max(0, int(unpadded_chunk_len)),
        )

    def bind_prompt_batch(
        self,
        prompt_cache: Optional[Sequence[Any]],
        accumulated_tokens: Sequence[Sequence[int]],
        new_chunk_tokens: Sequence[Sequence[int]],
    ) -> None:
        """Attach or update `SlotSuperchargeState`s on `prompt_cache[0]` during `PromptProcessingBatch`."""
        if not prompt_cache or prompt_cache[0] is None:
            return
        existing: Optional[List[SlotSuperchargeState]] = getattr(prompt_cache[0], "_supercharge_slots", None)
        if (
            existing is not None
            and len(existing) == len(new_chunk_tokens)
            and any(s.prefill_remaining > 0 for s in existing)
        ):
            # Preserve total `prefill_remaining` (including held-back `tokens[-1]`) bound by `insert_segments`,
            # while recording each row's true unpadded chunk length for right-padded batch prefill.
            for slot, chunk_ids in zip(existing, new_chunk_tokens):
                slot.cur_chunk_len = len(chunk_ids)
            return

        slots = []
        for full_ids, chunk_ids in zip(accumulated_tokens, new_chunk_tokens):
            st = self.make_slot_from_tokens(full_ids, len(chunk_ids))
            st.cur_chunk_len = len(chunk_ids)
            slots.append(st)
        prompt_cache[0]._supercharge_slots = slots

    def ensure_slots(
        self,
        cache: Optional[Sequence[Any]],
        inputs: mx.array,
    ) -> List[SlotSuperchargeState]:
        """Retrieve or lazily construct `B` `SlotSuperchargeState`s for direct `model(inputs, cache=...)` calls."""
        batch_size = int(inputs.shape[0])
        seq_len = int(inputs.shape[1])
        carrier = cache[0] if (cache and len(cache) > 0 and cache[0] is not None) else None
        slots: Optional[List[SlotSuperchargeState]] = (
            getattr(carrier, "_supercharge_slots", None) if carrier is not None else None
        )
        if slots is not None and len(slots) == batch_size:
            return slots

        ext_hint = _EXTERNAL_PREFILL_HINT.get()
        if ext_hint is not None and batch_size == 1:
            full_ids, total_rem = ext_hint
            fresh = [self.make_slot_from_tokens(full_ids, total_rem)]
            if carrier is not None:
                carrier._supercharge_slots = fresh
            return fresh

        mx.eval(inputs)
        tok_rows = inputs.tolist()
        fresh = [
            self.make_slot_from_tokens(
                tok_rows[b],
                seq_len if seq_len > 1 else 0,
            )
            for b in range(batch_size)
        ]
        if carrier is not None:
            carrier._supercharge_slots = fresh
        return fresh

    def build_step_plan(
        self,
        slots: Sequence[SlotSuperchargeState],
        inputs: mx.array,
    ) -> List[_RowStepPlan]:
        """Plan per-row causal pivot indices & post-mixer sidecar eligibility for this `[B, S]` forward step."""
        batch_size = int(inputs.shape[0])
        seq_len = int(inputs.shape[1])
        need_tok_inspect = any(s.prefill_remaining < seq_len for s in slots)
        tok_rows: Optional[List[List[int]]] = None
        if need_tok_inspect:
            mx.eval(inputs)
            tok_rows = inputs.tolist()

        plans: List[_RowStepPlan] = []
        for b in range(batch_size):
            slot = slots[b]
            rem = slot.prefill_remaining
            eff_chunk_len = (
                int(slot.cur_chunk_len)
                if (slot.cur_chunk_len is not None and 0 < int(slot.cur_chunk_len) <= seq_len)
                else seq_len
            )
            if rem > eff_chunk_len:
                # Earlier prefill chunk (or `tokens[:-1]` while `tokens[-1]` is held back for `GenerationBatch`):
                # true prompt-end pivot has not yet been causally observed.
                plans.append(
                    _RowStepPlan(
                        active_this_chunk=False,
                        valid_len=eff_chunk_len,
                        prompt_end_idx=None,
                        think_close_idx=None,
                        post_mixer_start=seq_len,
                        post_mixer_active=False,
                        next_in_thinking=slot.in_thinking,
                        consumed_prefill=eff_chunk_len,
                    )
                )
            elif rem > 0:
                # Final prefill chunk (or held-back `seq_len == 1` `tokens[-1]` where `rem == 1` -> `piv1 = 0`)
                piv1 = rem - 1
                tc_idx: Optional[int] = None
                next_think = slot.in_thinking
                valid_len = rem if (rem < seq_len) else seq_len
                plans.append(
                    _RowStepPlan(
                        active_this_chunk=True,
                        valid_len=valid_len,
                        prompt_end_idx=piv1,
                        think_close_idx=tc_idx,
                        post_mixer_start=piv1,
                        post_mixer_active=(not next_think) and (not slot.suppress_transform),
                        next_in_thinking=next_think,
                        consumed_prefill=rem,
                    )
                )
            else:
                # Decode or multi-token post-prefill slice (`rem == 0`)
                assert tok_rows is not None
                row_ids = tok_rows[b]
                p_end_fallback: Optional[int] = None
                tc_idx = None
                next_think = slot.in_thinking
                post_start = 0
                for idx_t, tid in enumerate(row_ids):
                    if tid == THINK_OPEN_ID:
                        if not next_think and slot.router._decode_step == 0:
                            p_end_fallback = idx_t
                        next_think = True
                    elif tid == THINK_CLOSE_ID:
                        tc_idx = idx_t
                        next_think = False
                        post_start = idx_t
                post_active = (not next_think) and (not slot.suppress_transform)
                plans.append(
                    _RowStepPlan(
                        active_this_chunk=True,
                        valid_len=seq_len,
                        prompt_end_idx=p_end_fallback,
                        think_close_idx=tc_idx,
                        post_mixer_start=post_start if tc_idx is not None else 0,
                        post_mixer_active=post_active,
                        next_in_thinking=next_think,
                        consumed_prefill=0,
                    )
                )
        return plans

    def apply_at_layer(
        self,
        layer_idx: int,
        hidden_states: mx.array,
        write: Any,
        hc_write_fn: Optional[Callable[..., mx.array]],
        slots: Sequence[SlotSuperchargeState],
        plans: Sequence[_RowStepPlan],
        *,
        advance_step: bool = True,
    ) -> Tuple[mx.array, Any]:
        if layer_idx not in self.target_layers:
            return hidden_states, write
        if not any(p.active_this_chunk for p in plans):
            return hidden_states, write

        if write is not None and hc_write_fn is not None:
            hidden_states = hc_write_fn(hidden_states, *write)
            write = None

        batch_size = int(hidden_states.shape[0])
        seq_len = int(hidden_states.shape[1])

        if batch_size == 1:
            p0 = plans[0]
            s0 = slots[0]
            if p0.valid_len == seq_len:
                out0 = s0.router.apply_at_layer(
                    layer_idx,
                    hidden_states,
                    prompt_end_idx=p0.prompt_end_idx,
                    think_close_idx=p0.think_close_idx,
                    advance_step=advance_step,
                )
                return out0, write
            prefix0 = s0.router.apply_at_layer(
                layer_idx,
                hidden_states[:, : p0.valid_len, :],
                prompt_end_idx=p0.prompt_end_idx,
                think_close_idx=p0.think_close_idx,
                advance_step=advance_step,
            )
            return mx.concatenate([prefix0, hidden_states[:, p0.valid_len :, :]], axis=1), write

        updated_rows: List[mx.array] = []
        for b in range(batch_size):
            pb = plans[b]
            row_h = hidden_states[b : b + 1]
            if not pb.active_this_chunk:
                updated_rows.append(row_h)
                continue
            if pb.valid_len == seq_len:
                out_b = slots[b].router.apply_at_layer(
                    layer_idx,
                    row_h,
                    prompt_end_idx=pb.prompt_end_idx,
                    think_close_idx=pb.think_close_idx,
                    advance_step=advance_step,
                )
            else:
                pref_b = slots[b].router.apply_at_layer(
                    layer_idx,
                    row_h[:, : pb.valid_len, :],
                    prompt_end_idx=pb.prompt_end_idx,
                    think_close_idx=pb.think_close_idx,
                    advance_step=advance_step,
                )
                out_b = mx.concatenate([pref_b, row_h[:, pb.valid_len :, :]], axis=1)
            updated_rows.append(out_b)
        return mx.concatenate(updated_rows, axis=0), write

    def apply_post_mixer(
        self,
        mixed: mx.array,
        slots: Sequence[SlotSuperchargeState],
        plans: Sequence[_RowStepPlan],
        *,
        advance_step: bool = True,
    ) -> mx.array:
        batch_size = int(mixed.shape[0])
        seq_len = int(mixed.shape[1])

        def _apply_weighted_sc(sc: Any, x: mx.array, weight: float) -> mx.array:
            if weight <= 0.0:
                return x
            if weight >= 1.0:
                return sc(x)
            w_arr = mx.array(weight, dtype=x.dtype)
            if hasattr(sc, "delta"):
                return x + sc.delta(x) * w_arr
            out = sc(x)
            return x + (out - x) * w_arr

        def _transform_row(row_m: mx.array, slot: SlotSuperchargeState, plan: _RowStepPlan) -> mx.array:
            if not plan.post_mixer_active or slot.suppress_transform:
                return row_m
            route_lang: Optional[str] = None
            if slot.router.gate_triggered:
                route_lang = slot.target_lang
            elif slot.router.syc_triggered and self.routed_sidecar.syc_sidecar is not None:
                route_lang = "syc"
            if route_lang is None:
                return row_m
            sc = self.routed_sidecar.select_sidecar(route_lang)
            if sc is None:
                return row_m
            is_single_answer_decode = (
                seq_len == 1 and plan.consumed_prefill == 0 and plan.think_close_idx is None
            )
            weight = (
                self.sidecar_step_weight(route_lang, slot.answer_decode_steps)
                if is_single_answer_decode
                else 1.0
            )
            if weight <= 0.0:
                return row_m
            st = plan.post_mixer_start
            en = plan.valid_len
            if st >= en:
                return row_m
            if st == 0 and en == seq_len:
                return _apply_weighted_sc(sc, row_m, weight)
            parts = []
            if st > 0:
                parts.append(row_m[:, :st, :])
            parts.append(_apply_weighted_sc(sc, row_m[:, st:en, :], weight))
            if en < seq_len:
                parts.append(row_m[:, en:, :])
            return mx.concatenate(parts, axis=1)

        if batch_size == 1:
            out_mixed = _transform_row(mixed, slots[0], plans[0])
        else:
            out_rows = [_transform_row(mixed[b : b + 1], slots[b], plans[b]) for b in range(batch_size)]
            out_mixed = mx.concatenate(out_rows, axis=0)

        if advance_step:
            for slot, plan in zip(slots, plans):
                if plan.consumed_prefill > 0:
                    slot.prefill_remaining = max(0, slot.prefill_remaining - plan.consumed_prefill)
                if plan.next_in_thinking:
                    slot.answer_decode_steps = 0
                elif plan.consumed_prefill > 0 or plan.think_close_idx is not None:
                    slot.answer_decode_steps = 1 if slot.prefill_remaining == 0 else 0
                elif seq_len == 1:
                    slot.answer_decode_steps += 1
                slot.in_thinking = plan.next_in_thinking
                slot.cur_chunk_len = None

        return out_mixed


_ACTIVE_RUNTIME: Optional[SuperchargeBatchRuntime] = None
_LOADED_SUPERCHARGE_DIR: Optional[Path] = None


def resolve_supercharge_dir(model_path: str | Path) -> Optional[Path]:
    """Locate `supercharge_v2/`, `supercharge_v1/`, or `supercharge_v3/` inside a checkpoint directory or via `QWEN4_SUPERCHARGE_DIR`."""
    env_dir = os.environ.get("QWEN4_SUPERCHARGE_DIR")
    if env_dir:
        cand = Path(env_dir).expanduser().resolve()
        if (cand / "universal_subspace.safetensors").is_file():
            return cand
    mp = Path(model_path).expanduser().resolve()
    for sub in ("supercharge_v2", "supercharge_v1", "supercharge_v3"):
        cand = mp / sub
        if (cand / "universal_subspace.safetensors").is_file():
            return cand
    return None


def configure_omlx_supercharge_for_model(
    model_path: str | Path,
    *,
    enabled: bool = True,
    decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
) -> Optional[SuperchargeBatchRuntime]:
    """Load `supercharge_v2/` / `supercharge_v1/` weights and install the idempotent `oMLX` `Qwen4ExpModel` + `ArraysCache` hooks."""
    global _ACTIVE_RUNTIME, _LOADED_SUPERCHARGE_DIR

    if not enabled or os.environ.get("QWEN4_SUPERCHARGE", "1").strip().lower() in ("0", "false", "off", "no"):
        if _ACTIVE_RUNTIME is not None:
            _ACTIVE_RUNTIME.enabled = False
        return None

    sc_dir = resolve_supercharge_dir(model_path)
    if sc_dir is None:
        if _ACTIVE_RUNTIME is not None:
            _ACTIVE_RUNTIME.enabled = False
        return None

    dl_env = os.environ.get("QWEN4_DELTA_LORA", "").strip()
    if dl_env.lower() in ("0", "false", "off", "none"):
        delta_lora_path: Optional[Path] = None
    else:
        dl_cand = Path(dl_env).expanduser().resolve() if dl_env else (sc_dir / "delta_lora.safetensors")
        delta_lora_path = dl_cand if dl_cand.is_file() else None

    if _ACTIVE_RUNTIME is None or _LOADED_SUPERCHARGE_DIR != sc_dir:
        base_router = UniversalSubspaceIntervention.load(sc_dir / "universal_subspace.safetensors")
        routed_sc = ScriptRoutedSidecar.load_dir(sc_dir / "script_routed_sidecar")
        if decode_fn is None:
            try:
                from mlx_lm.utils import load_tokenizer

                tok = load_tokenizer(
                    Path(model_path).expanduser().resolve(),
                    {"trust_remote_code": True},
                    eos_token_ids=[248046, 248044],
                )
                decode_fn = lambda ids: tok.decode(list(ids))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Supercharge tokenizer fallback failed (%s); using default EN routing", exc)
                decode_fn = None
        _ACTIVE_RUNTIME = SuperchargeBatchRuntime(
            base_router,
            routed_sc,
            decode_fn=decode_fn,
            delta_lora_path=delta_lora_path,
        )
        _LOADED_SUPERCHARGE_DIR = sc_dir
        logger.info("Loaded Qwen4 Supercharge v1.0 adapter bundle from %s", sc_dir)
        if delta_lora_path is not None:
            logger.info("Configured Qwen4 Supercharge BF16 delta LoRA overlay: %s", delta_lora_path)
    else:
        _ACTIVE_RUNTIME.enabled = True
        _ACTIVE_RUNTIME.set_delta_lora_path(delta_lora_path)

    _install_omlx_class_hooks()
    return _ACTIVE_RUNTIME


def _install_omlx_class_hooks() -> None:
    """Idempotently hook `ArraysCache`, `PromptProcessingBatch`, and `Qwen4ExpModel.__call__`."""
    try:
        from omlx.patches.arrays_cache_extract import apply_arrays_cache_extract_guard
        from omlx.patches.arrays_cache_metadata import apply_arrays_cache_metadata_patch

        apply_arrays_cache_metadata_patch()
        apply_arrays_cache_extract_guard()
    except ImportError:
        pass
    try:
        from mlx_lm.models.cache import ArraysCache as LMArraysCache

        patch_arrays_cache_supercharge_lifecycle(LMArraysCache)
    except ImportError:
        pass
    try:
        from mlx_vlm.models.cache import ArraysCache as VLMArraysCache

        patch_arrays_cache_supercharge_lifecycle(VLMArraysCache)
    except ImportError:
        pass

    try:
        from mlx_lm.generate import BatchGenerator, PromptProcessingBatch

        if hasattr(BatchGenerator, "insert_segments") and not getattr(
            BatchGenerator.insert_segments, "_qwen4_supercharge_wrapped", False
        ):
            orig_insert_segments = BatchGenerator.insert_segments

            def _supercharged_insert_segments(self: Any, segments: Any, *args: Any, **kwargs: Any) -> Any:
                prev_len = len(self._unprocessed_sequences)
                uids = orig_insert_segments(self, segments, *args, **kwargs)
                rt = _ACTIVE_RUNTIME
                if rt is not None and rt.is_active():
                    for entry in list(self._unprocessed_sequences)[prev_len:]:
                        # Tuple layout: `(uid, seq, max_tokens, cache, all_tokens, sampler, ...)`
                        if len(entry) >= 5:
                            seq_segs = entry[1]
                            seq_cache = entry[3]
                            prior_toks = entry[4] or []
                            if seq_cache and seq_cache[0] is not None:
                                flat_new = [int(t) for seg in seq_segs for t in seg]
                                full_ids = [int(t) for t in prior_toks] + flat_new
                                seq_cache[0]._supercharge_slots = [
                                    rt.make_slot_from_tokens(full_ids, len(flat_new))
                                ]
                return uids

            _supercharged_insert_segments._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            BatchGenerator.insert_segments = _supercharged_insert_segments  # type: ignore[method-assign]

        def _wrap_ppb_fn(orig_prompt_fn: Callable[..., Any]) -> Callable[..., Any]:
            if getattr(orig_prompt_fn, "_qwen4_supercharge_wrapped", False):
                return orig_prompt_fn

            def _supercharged_prompt(self: Any, tokens: Sequence[Sequence[int]]) -> Any:
                rt = _ACTIVE_RUNTIME
                if rt is not None and rt.is_active() and tokens:
                    accum = [list(sti) + list(ti) for sti, ti in zip(self.tokens, tokens)]
                    rt.bind_prompt_batch(self.prompt_cache, accum, tokens)
                return orig_prompt_fn(self, tokens)

            _supercharged_prompt._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            _supercharged_prompt._omlx_ple_lookahead = getattr(  # type: ignore[attr-defined]
                orig_prompt_fn, "_omlx_ple_lookahead", False
            )
            return _supercharged_prompt

        if hasattr(PromptProcessingBatch, "_omlx_base_prompt"):
            PromptProcessingBatch._omlx_base_prompt = _wrap_ppb_fn(PromptProcessingBatch._omlx_base_prompt)
        else:
            PromptProcessingBatch.prompt = _wrap_ppb_fn(PromptProcessingBatch.prompt)
    except ImportError:
        pass

    try:
        from omlx.scheduler import Scheduler

        if hasattr(Scheduler, "_do_external_prefill") and not getattr(
            Scheduler._do_external_prefill, "_qwen4_supercharge_wrapped", False
        ):
            orig_ext_prefill = Scheduler._do_external_prefill

            def _supercharged_do_external_prefill(
                self: Any,
                request: Any,
                tokens: List[int],
                existing_cache: Any,
                vlm_embeds: Any = None,
            ) -> Any:
                rt = _ACTIVE_RUNTIME
                tok_reset = None
                if rt is not None and rt.is_active() and tokens:
                    full_ids = list(getattr(request, "prompt_token_ids", None) or tokens)
                    tok_reset = _EXTERNAL_PREFILL_HINT.set((full_ids, len(tokens)))
                try:
                    return orig_ext_prefill(self, request, tokens, existing_cache, vlm_embeds)
                finally:
                    if tok_reset is not None:
                        _EXTERNAL_PREFILL_HINT.reset(tok_reset)

            _supercharged_do_external_prefill._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            Scheduler._do_external_prefill = _supercharged_do_external_prefill  # type: ignore[method-assign]

        if hasattr(Scheduler, "_plan_prefill_chunk") and not getattr(
            Scheduler._plan_prefill_chunk, "_qwen4_supercharge_wrapped", False
        ):
            orig_plan_chunk = Scheduler._plan_prefill_chunk

            def _supercharged_plan_prefill_chunk(self: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
                rt = _ACTIVE_RUNTIME
                if (
                    rt is not None
                    and rt.is_active()
                    and getattr(state, "tokens_processed", 1) == 0
                    and getattr(state, "cache", None)
                    and state.cache[0] is not None
                ):
                    rem_n = int(state.tokens_remaining.shape[1]) + len(getattr(state, "last_token", ()) or ())
                    full_ids = list(getattr(getattr(state, "request", None), "prompt_token_ids", None) or [])
                    state.cache[0]._supercharge_slots = [rt.make_slot_from_tokens(full_ids, rem_n)]
                return orig_plan_chunk(self, state, *args, **kwargs)

            _supercharged_plan_prefill_chunk._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            Scheduler._plan_prefill_chunk = _supercharged_plan_prefill_chunk  # type: ignore[method-assign]
    except ImportError:
        pass

    try:
        import omlx.server as omlx_srv

        if hasattr(omlx_srv, "_resolve_thinking_budget") and not getattr(
            omlx_srv._resolve_thinking_budget, "_qwen4_supercharge_wrapped", False
        ):
            orig_resolve_tb = omlx_srv._resolve_thinking_budget

            def _supercharged_resolve_thinking_budget(request: Any, model_id: Optional[str]) -> Optional[int]:
                base_budget = orig_resolve_tb(request, model_id)
                rt = _ACTIVE_RUNTIME
                if rt is None or not rt.is_active():
                    return base_budget
                return resolve_supercharged_thinking_budget(request, base_budget)

            _supercharged_resolve_thinking_budget._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            omlx_srv._resolve_thinking_budget = _supercharged_resolve_thinking_budget  # type: ignore[attr-defined]
    except ImportError:
        pass

    try:
        from mlx_vlm.models.qwen4_exp import language as q4_lang

        q4_cls = q4_lang.Qwen4ExpModel
        if not getattr(q4_cls.__call__, "_qwen4_supercharge_wrapped", False):
            hc_write_fn = getattr(q4_lang, "_hc_write", None)
            ssm_mask_fn = getattr(q4_lang, "_create_qwen3_5_ssm_mask", None)
            if ssm_mask_fn is None and hasattr(q4_lang, "q35_language"):
                ssm_mask_fn = getattr(q4_lang.q35_language, "_create_qwen3_5_ssm_mask", None)
            if ssm_mask_fn is None:
                from mlx_vlm.models.qwen3_5 import language as _q35_fb

                ssm_mask_fn = _q35_fb._create_qwen3_5_ssm_mask

            def _supercharged_qwen4_call(
                self: Any,
                inputs: mx.array,
                inputs_embeds: Optional[mx.array] = None,
                mask: Optional[mx.array] = None,
                cache: Any = None,
                position_ids: Optional[mx.array] = None,
                capture_layer_ids: Any = None,
                hidden_sink: Any = None,
                gdn_sink: Any = None,
                **kwargs: Any,
            ) -> mx.array:
                del kwargs
                rt = _ACTIVE_RUNTIME
                if rt is not None:
                    rt.sync_delta_lora(self)
                if cache is not None and any(
                    getattr(c, "_speculation", None) is not None for c in cache
                ):
                    gdn_sink = []
                use_sc = (
                    rt is not None
                    and rt.is_active()
                    and inputs_embeds is None
                    and inputs is not None
                    and inputs.ndim == 2
                )
                advance_step = gdn_sink is None
                slots: List[SlotSuperchargeState] = []
                plans: List[_RowStepPlan] = []
                if use_sc:
                    assert rt is not None
                    slots = rt.ensure_slots(cache, inputs)
                    plans = rt.build_step_plan(slots, inputs)

                hidden_states = (
                    self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
                )
                hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
                if cache is None:
                    cache = [None] * len(self.layers)

                fa_mask_fn = getattr(q4_lang, "_create_qwen4_exp_attention_mask", None) or q4_lang._create_qwen3_5_attention_mask
                fa_mask = fa_mask_fn(hidden_states, cache[self.fa_idx])
                ssm_mask = ssm_mask_fn(hidden_states, cache[self.ssm_idx])
                if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
                    ssm_mask = mask

                capture = set(capture_layer_ids or [])
                has_omlx_fused = hasattr(q4_lang, "hc_fused") and hasattr(q4_lang, "_EAGER_DISPATCH")
                if not has_omlx_fused:
                    # Vanilla `mlx-vlm` runtime path (no `oMLX` C++ `hc_fused` / MTP extensions)
                    for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
                        layer_mask = ssm_mask if layer.is_linear else fa_mask
                        hidden_states = layer(
                            hidden_states,
                            inputs,
                            mask=layer_mask,
                            cache=layer_cache,
                            position_ids=position_ids,
                        )
                        if use_sc and index in rt.target_layers:  # type: ignore[union-attr]
                            hidden_states, _ = rt.apply_at_layer(  # type: ignore[union-attr]
                                index,
                                hidden_states,
                                None,
                                None,
                                slots,
                                plans,
                                advance_step=advance_step,
                            )
                        if hidden_sink is not None and index in capture:
                            hidden_sink.append(self.hyper_connection_mixer(hidden_states))
                    if hidden_sink is not None and capture_layer_ids == []:
                        hidden_sink.append(hidden_states)
                    mixed = self.hyper_connection_mixer(hidden_states)
                    if use_sc:
                        mixed = rt.apply_post_mixer(mixed, slots, plans, advance_step=advance_step)  # type: ignore[union-attr]
                    return mixed

                target_verify = gdn_sink is not None
                defer_write = q4_lang.hc_fused.write_enabled()
                eager = (
                    q4_lang._EAGER_DISPATCH
                    and hidden_states.shape[0] * hidden_states.shape[1]
                    <= q4_lang._EAGER_DISPATCH_MAX_ROWS
                )
                write = None
                for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
                    layer_mask = ssm_mask if layer.is_linear else fa_mask
                    hidden_states = layer(
                        hidden_states,
                        inputs,
                        mask=layer_mask,
                        cache=layer_cache,
                        position_ids=position_ids,
                        gdn_sink=gdn_sink,
                        target_verify=target_verify,
                        write=write,
                        defer_write=defer_write,
                    )
                    if defer_write:
                        hidden_states, write = hidden_states[0], hidden_states[1:]
                    if use_sc and index in rt.target_layers:  # type: ignore[union-attr]
                        hidden_states, write = rt.apply_at_layer(  # type: ignore[union-attr]
                            index,
                            hidden_states,
                            write,
                            hc_write_fn,
                            slots,
                            plans,
                            advance_step=advance_step,
                        )
                    if eager and (
                        index < q4_lang._EAGER_DISPATCH_WARMUP
                        or index % q4_lang._EAGER_DISPATCH_EVERY == 0
                    ):
                        mx.async_eval(hidden_states, *(write or ()))
                    if hidden_sink is not None and index in capture:
                        if write is None:
                            mixed_cap = self.hyper_connection_mixer(
                                hidden_states, target_verify=target_verify
                            )
                        else:
                            mixed_cap, hidden_states = self.hyper_connection_mixer(
                                hidden_states, target_verify=target_verify, write=write
                            )
                            write = None
                        hidden_sink.append(mixed_cap)

                mixed = None
                if write is not None:
                    mixed, hidden_states = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify, write=write
                    )

                mtp_step_var = getattr(q4_lang, "_MTP_ONE_ROW_STEP", None)
                if inputs_embeds is None and gdn_sink is None and (mtp_step_var is None or not mtp_step_var.get()):
                    host_ref = getattr(self, "_omlx_mtp_prime_host", None)
                    host = host_ref() if host_ref is not None else None
                    if host is not None:
                        from omlx.patches.mlx_lm_mtp import prompt_priming

                        if prompt_priming.capture_eligible(host, cache):
                            prompt_priming.maybe_capture(host, inputs, hidden_states, cache)

                if hidden_sink is not None and capture_layer_ids == []:
                    hidden_sink.append(hidden_states)

                if mixed is None:
                    mixed = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify
                    )
                if use_sc:
                    mixed = rt.apply_post_mixer(mixed, slots, plans, advance_step=advance_step)  # type: ignore[union-attr]
                return mixed

            _supercharged_qwen4_call._qwen4_supercharge_wrapped = True  # type: ignore[attr-defined]
            q4_cls.__call__ = _supercharged_qwen4_call
    except ImportError:
        pass
