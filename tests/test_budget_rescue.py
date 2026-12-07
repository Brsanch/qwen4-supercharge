"""Deterministic unit tests for `<think>` Budget-Rescue & Stall-Detector (`budget_rescue.py`).

Uses lightweight synthetic mock engines/caches subclassing `Qwen4SuperchargeEngine` so zero model
weights are loaded into unified memory while exercising the real `LoopedDecodeCache`,
`Qwen4SuperchargeEngine.generate`, `generate_adaptive_compute`, and `GrassmannSubspaceIntervention`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from qwen4_supercharge.adaptive_compute import AdaptiveComputeConfig, generate_adaptive_compute
from qwen4_supercharge.budget_rescue import (
    BudgetRescueConfig,
    detect_thinking_stall,
    generate_adaptive_compute_v2,
    generate_with_budget_rescue,
    resolve_answer_reserve,
)
from qwen4_supercharge.desuppress import AnchoredSwiGLUSidecar, GrassmannSubspaceIntervention
from qwen4_supercharge.engine import (
    EOS_TOKEN_IDS,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    LoopedDecodeCache,
    Qwen4SuperchargeEngine,
)
from qwen4_supercharge.loop_sidecar import LoopOptimizationConfig

VOCAB_SIZE = 248128
EOS_ID = sorted(EOS_TOKEN_IDS)[0]
NL_IDS = [271, 272]  # multi-token "\n\n" to exercise `[1, S]` close_seq cache updates (`S = 3`)

PROMPT_USER_IDS = [101, 102, 103]
EFFORT_TAG_IDS = {None: 110, "low": 111, "high": 112}


class _SyntheticTokenizer:
    """Deterministic lightweight tokenizer mapping synthetic token IDs cleanly back to text."""

    def __init__(self, token_to_str: Optional[Dict[int, str]] = None) -> None:
        self.token_to_str: Dict[int, str] = {
            THINK_OPEN_ID: "<think>",
            THINK_CLOSE_ID: "</think>",
            EOS_ID: "<|im_end|>",
            271: "\n",
            272: "\n",
        }
        if token_to_str:
            self.token_to_str.update(token_to_str)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        assert tokenize and add_generation_prompt
        use_think = enable_thinking or (reasoning_effort is not None)
        eff_tok = EFFORT_TAG_IDS.get(reasoning_effort, 110)
        base = list(PROMPT_USER_IDS) + [eff_tok]
        if use_think:
            return base + [THINK_OPEN_ID]
        return base + [THINK_OPEN_ID, THINK_CLOSE_ID]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        assert not add_special_tokens
        if text == "\n\n":
            return list(NL_IDS)
        return [ord(ch) + 1000 for ch in text]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        specials = {THINK_OPEN_ID, THINK_CLOSE_ID} | set(EOS_TOKEN_IDS)
        parts: List[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in specials:
                continue
            if tid in self.token_to_str:
                parts.append(self.token_to_str[tid])
            else:
                parts.append(f"t{tid} ")
        return "".join(parts)


class _MockLayerCache:
    def __init__(self) -> None:
        self.state = mx.zeros((1,), dtype=mx.float32)
        self.tokens: List[int] = []


class _MockLM:
    def __init__(self, num_layers: int = 8) -> None:
        self.num_layers = num_layers
        self.make_cache_calls = 0
        self.caches: List[List[_MockLayerCache]] = []

    def make_cache(self) -> List[_MockLayerCache]:
        self.make_cache_calls += 1
        c = [_MockLayerCache() for _ in range(self.num_layers)]
        self.caches.append(c)
        return c


PolicyFn = Callable[[List[int]], Tuple[int, float]]


class _SyntheticQwen4Engine(Qwen4SuperchargeEngine):
    """Zero-weight deterministic `Qwen4SuperchargeEngine` test double."""

    def __init__(
        self,
        policy_fn: PolicyFn,
        *,
        token_to_str: Optional[Dict[int, str]] = None,
        hidden_dim: int = 16,
    ) -> None:
        # Bypass parent `__init__` so zero `mlx_vlm` / 29 GB model code is touched
        self.lm = _MockLM(num_layers=8)
        self.model = None
        self.tokenizer = _SyntheticTokenizer(token_to_str=token_to_str)
        self.loop_adapter = None
        self.core_start = 2
        self.core_end = 6
        self.hidden_dim = hidden_dim
        self.policy_fn = policy_fn
        self.forward_calls: List[Dict[str, Any]] = []

    def project_logits(self, post_mixer_hidden: mx.array) -> mx.array:
        """Decode `(target_tok, margin)` encoded in channels 0..1 of synthetic `post_mixer_hidden`."""
        h_np = np.array(post_mixer_hidden.astype(mx.float32))
        b_sz, seq_len, _ = h_np.shape
        out = np.full((b_sz, seq_len, VOCAB_SIZE), -30.0, dtype=np.float32)
        for b in range(b_sz):
            for s in range(seq_len):
                tok_id = int(round(float(h_np[b, s, 0])))
                margin = float(h_np[b, s, 1])
                runner_up = 1 if tok_id != 1 else 2
                out[b, s, runner_up] = 0.0
                out[b, s, tok_id] = margin
        arr = mx.array(out, dtype=mx.float32)
        mx.eval(arr)
        return arr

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
        chunk_ids = [int(x) for x in np.array(inputs[0]).tolist()]
        self.forward_calls.append(
            {
                "chunk_ids": list(chunk_ids),
                "has_cache": cache is not None,
                "cache_obj": cache,
                "active_passes": active_passes,
                "sidecar_passed": desuppress_sidecar is not None,
                "apply_loop_cd_now": apply_loop_cd_now,
                "prompt_end_idx": prompt_end_idx,
                "think_close_idx": think_close_idx,
            }
        )

        if cache is not None:
            prior_prefix = list(cache.prelude[0].tokens)
            for c in cache.prelude:
                c.tokens.extend(chunk_ids)
            for p in range(active_passes):
                for c in cache.core_passes[p]:
                    c.tokens.extend(chunk_ids)
            for c in cache.coda:
                c.tokens.extend(chunk_ids)
        else:
            prior_prefix = []

        # Run real GrassmannSubspaceIntervention state transitions if supplied
        if subspace_intervention is not None:
            dummy_h = np.zeros((1, len(chunk_ids), 8), dtype=np.float32)
            # Trigger refusal gate on prefill pivot token so `gate_triggered=True`
            dummy_h[:, :, 0] = 5.0
            for lid in sorted(subspace_intervention.directions.keys()):
                _ = subspace_intervention.apply_at_layer(
                    lid,
                    mx.array(dummy_h),
                    prompt_end_idx=prompt_end_idx,
                    think_close_idx=think_close_idx,
                    advance_step=True,
                )

        seq_len = len(chunk_ids)
        post_np = np.zeros((1, seq_len, self.hidden_dim), dtype=np.float32)
        for i in range(seq_len):
            prefix_here = prior_prefix + chunk_ids[: i + 1]
            tok_id, margin = self.policy_fn(prefix_here)
            post_np[0, i, 0] = float(tok_id)
            post_np[0, i, 1] = float(margin)

        post_mixer = mx.array(post_np, dtype=mx.float32)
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
        return logits, post_mixer, 0.05


def test_budget_rescue_config_and_stall_unit_rules() -> None:
    cfg = BudgetRescueConfig()
    assert cfg.math_answer_reserve == 192
    assert cfg.code_answer_reserve == 384
    assert cfg.default_answer_reserve == 256
    assert cfg.min_think_before_stall_check == 384
    assert cfg.ngram_size == 20
    assert cfg.ngram_repeat_triggers == 3
    assert abs(cfg.window_unique_bigram_min_ratio - 0.20) < 1e-9

    assert resolve_answer_reserve("math", cfg) == 192
    assert resolve_answer_reserve("code", cfg) == 384
    assert resolve_answer_reserve("other", cfg) == 256

    # Distinct reasoning stream >= 384 tokens must NOT trigger stall
    healthy = [1000 + i for i in range(512)]
    assert detect_thinking_stall(healthy, cfg) is None

    # Repeating 20-gram before `min_think_before_stall_check` (e.g. 120 < 384) must NOT trigger yet
    motif = [2000 + i for i in range(20)]
    assert detect_thinking_stall(motif * 6, cfg) is None

    # Once >= 384 tokens and trailing 20-gram appears >= 3 times -> `"ngram_loop"`
    prefix = [3000 + i for i in range(340)]
    looped = prefix + motif * 3  # length 400 >= 384
    assert detect_thinking_stall(looped, cfg) == "ngram_loop"

    # Low unique-bigram diversity over trailing 96-token window WITHOUT any 3x 20-gram exact match:
    # insert a unique counter every 19 tokens while keeping almost all bigrams `(900, 900)`
    near_loop: List[int] = [4000 + i for i in range(300)]
    for block in range(6):
        near_loop.extend([900] * 18 + [5000 + block])
    assert len(near_loop) >= 384
    assert detect_thinking_stall(near_loop, cfg) == "low_bigram_diversity"


def test_natural_think_close_matches_standard_generate() -> None:
    """Verification 1: Non-stalling trace closing `</think>` naturally matches `eng.generate` (`rescued=False`)."""
    ans_tokens = [601, 602, 603]
    tok_map = {601: "FINAL_ANSWER: ", 602: "4", 603: "2"}
    natural_think = [500 + i for i in range(10)]

    def policy(prefix: List[int]) -> Tuple[int, float]:
        if THINK_OPEN_ID not in prefix:
            return 1, 1.0
        if THINK_CLOSE_ID not in prefix:
            t_open_pos = prefix.index(THINK_OPEN_ID)
            think_so_far = prefix[t_open_pos + 1 :]
            idx = len(think_so_far)
            if idx < len(natural_think):
                return natural_think[idx], 6.0
            return THINK_CLOSE_ID, 6.0
        close_pos = prefix.index(THINK_CLOSE_ID)
        after_close = prefix[close_pos + 1 :]
        if len(after_close) < len(ans_tokens):
            return ans_tokens[len(after_close)], 7.5
        return EOS_ID, 8.0

    messages = [{"role": "user", "content": "Compute 6 * 7."}]
    opt = LoopOptimizationConfig(num_passes=2, stepdown_after_think=True)

    eng_std = _SyntheticQwen4Engine(policy, token_to_str=tok_map)
    res_std = eng_std.generate(
        messages,
        opt_cfg=opt,
        max_tokens=64,
        enable_thinking=True,
        reasoning_effort="low",
    )

    eng_v2 = _SyntheticQwen4Engine(policy, token_to_str=tok_map)
    res_v2, rescue_meta = generate_with_budget_rescue(
        eng_v2,
        messages,
        opt_cfg=opt,
        max_tokens=64,
        enable_thinking=True,
        reasoning_effort="low",
        answer_reserve=24,
    )

    assert rescue_meta == {"rescued": False, "rescue_reason": None, "rescue_at_token": None}
    assert res_v2.token_ids == res_std.token_ids
    assert res_v2.thinking_tokens == res_std.thinking_tokens == 10
    assert res_v2.answer_tokens == res_std.answer_tokens == 3
    assert res_v2.answer_text == res_std.answer_text == "FINAL_ANSWER: 42"
    assert res_v2.stepdown_token_idx == res_std.stepdown_token_idx == 11
    assert res_v2.pass_counts == res_std.pass_counts
    assert [c["chunk_ids"] for c in eng_v2.forward_calls] == [
        c["chunk_ids"] for c in eng_std.forward_calls
    ]


def test_budget_ceiling_rescue_in_place_without_reprefill() -> None:
    """Verification 2: Never-closing trace rescues at `max_tokens - answer_reserve` in-place with 0 re-prefill."""
    ans_tokens = [701, 702]
    tok_map = {701: "FINAL_ANSWER: ", 702: "108"}

    def runaway_policy(prefix: List[int]) -> Tuple[int, float]:
        # Never emits THINK_CLOSE_ID on its own; only emits answer once `close_seq` is in cache!
        if THINK_CLOSE_ID not in prefix:
            return 1000 + len(prefix), 5.0
        close_pos = prefix.index(THINK_CLOSE_ID)
        after_close = prefix[close_pos + 1 :]
        # Intermediate causal positions inside `close_seq` (`</think>`, first `\n`) have not yet seen full `NL_IDS`
        if len(after_close) < len(NL_IDS):
            return NL_IDS[len(after_close)], 5.0
        assert after_close[: len(NL_IDS)] == NL_IDS
        ans_offset = len(after_close) - len(NL_IDS)
        if ans_offset < len(ans_tokens):
            return ans_tokens[ans_offset], 6.5
        return EOS_ID, 9.0

    messages = [{"role": "user", "content": "Find x."}]
    sidecar = AnchoredSwiGLUSidecar(d_model=16, d_inner=4)
    mx.eval(sidecar.parameters())
    opt = LoopOptimizationConfig(num_passes=3, stepdown_after_think=True)

    eng = _SyntheticQwen4Engine(runaway_policy, token_to_str=tok_map)
    max_tokens = 96
    answer_reserve = 32
    expected_ceiling = max_tokens - answer_reserve  # 64

    res, meta = generate_with_budget_rescue(
        eng,
        messages,
        opt_cfg=opt,
        desuppress_sidecar=sidecar,
        max_tokens=max_tokens,
        enable_thinking=True,
        reasoning_effort="low",
        answer_reserve=answer_reserve,
    )

    assert meta == {
        "rescued": True,
        "rescue_reason": "budget_ceiling",
        "rescue_at_token": expected_ceiling,
    }
    assert res.thinking_tokens == expected_ceiling
    assert res.answer_tokens == len(NL_IDS) + len(ans_tokens)
    assert res.answer_tokens > 0
    assert res.answer_text == "FINAL_ANSWER: 108"
    assert res.stepdown_token_idx == expected_ceiling + 1

    # Verify zero re-prefill: `LoopedDecodeCache` allocated once (3 passes => 3 `make_cache` calls at init)
    assert eng.lm.make_cache_calls == 3
    cache_instances = {id(c["cache_obj"]) for c in eng.forward_calls}
    assert len(cache_instances) == 1, "Must reuse the single live LoopedDecodeCache without re-prefilling"

    # Locate the exact `close_seq` forward step and verify sidecar/pass step-down & cache continuity
    expected_close_seq = [THINK_CLOSE_ID] + NL_IDS
    close_calls = [c for c in eng.forward_calls if c["chunk_ids"] == expected_close_seq]
    assert len(close_calls) == 1
    assert close_calls[0]["active_passes"] == 1
    assert close_calls[0]["sidecar_passed"] is True
    assert close_calls[0]["apply_loop_cd_now"] is False

    # Every `<think>` decode step before `close_seq` must keep `sidecar_passed=False` and `active_passes=3`
    close_call_idx = eng.forward_calls.index(close_calls[0])
    for think_call in eng.forward_calls[1:close_call_idx]:
        assert think_call["sidecar_passed"] is False
        assert think_call["active_passes"] == 3

    # Final KV/SSM prefix inside `decode_cache` must equal `prompt_ids + res.token_ids` bit-for-bit
    prompt_ids = eng.format_prompt_ids(messages, enable_thinking=True, reasoning_effort="low")
    cached_tokens = eng.lm.caches[0][0].tokens
    assert cached_tokens == prompt_ids + res.token_ids


def test_ngram_loop_stall_triggers_early_rescue() -> None:
    """Verification 3: Repeating 20-gram loop inside `<think>` triggers `"ngram_loop"` well before `max_tokens`."""
    loop_motif = [2200 + i for i in range(20)]
    ans_tokens = [801, 802]
    tok_map = {801: "FINAL_ANSWER: ", 802: "77"}

    def looping_policy(prefix: List[int]) -> Tuple[int, float]:
        if THINK_OPEN_ID not in prefix:
            return 1, 1.0
        if THINK_CLOSE_ID not in prefix:
            t_open_pos = prefix.index(THINK_OPEN_ID)
            idx = len(prefix) - (t_open_pos + 1)
            if idx < 300:
                return 1200 + idx, 4.5
            # Enter spinning 20-gram loop starting at thinking token 300
            return loop_motif[(idx - 300) % len(loop_motif)], 4.5
        close_pos = prefix.index(THINK_CLOSE_ID)
        ans_offset = len(prefix) - (close_pos + 1) - len(NL_IDS)
        if ans_offset < 0:
            return NL_IDS[len(prefix) - (close_pos + 1)], 5.0
        if ans_offset < len(ans_tokens):
            return ans_tokens[ans_offset], 7.0
        return EOS_ID, 8.0

    messages = [{"role": "user", "content": "Solve recurrence."}]
    eng = _SyntheticQwen4Engine(looping_policy, token_to_str=tok_map)
    rcfg = BudgetRescueConfig()  # min_think_before_stall_check = 384

    res, meta = generate_with_budget_rescue(
        eng,
        messages,
        max_tokens=1024,
        enable_thinking=True,
        reasoning_effort="low",
        answer_reserve=256,
        rescue_cfg=rcfg,
    )

    # At token 384 (first `% 16 == 0` check >= 384), tokens 300..383 hold >4 full copies of the 20-gram!
    assert meta["rescued"] is True
    assert meta["rescue_reason"] == "ngram_loop"
    assert meta["rescue_at_token"] == 384
    assert res.total_tokens < 400, f"Expected early rescue well before max_tokens=1024, got {res.total_tokens}"
    assert res.answer_tokens > 0
    assert res.answer_text == "FINAL_ANSWER: 77"
    assert eng.lm.make_cache_calls == 1


def test_adaptive_compute_v2_rescues_low_and_high_passes() -> None:
    """Verify `generate_adaptive_compute_v2` prevents 0-answer budget exhaustion on both `low` and `high`."""
    code_snippet = "```python\ndef solve(n):\n    return n * 2\n```"
    code_tok_id = 905
    tok_map = {code_tok_id: code_snippet}

    def runaway_both_efforts_policy(prefix: List[int]) -> Tuple[int, float]:
        # Direct `<think></think>` probe: low margin so direct_off does not fire
        if prefix[-2:] == [THINK_OPEN_ID, THINK_CLOSE_ID]:
            return code_tok_id, 2.0

        is_low = EFFORT_TAG_IDS["low"] in prefix
        if THINK_CLOSE_ID not in prefix:
            # Never emit `</think>` naturally on either `low` or `high`!
            return 3000 + len(prefix), 4.0

        close_pos = prefix.index(THINK_CLOSE_ID)
        ans_offset = len(prefix) - (close_pos + 1) - len(NL_IDS)
        if ans_offset == 0:
            # `low` rescued answer has low confidence (1.5 < 3.2) -> escalates to `high`;
            # `high` rescued answer has high confidence (6.5 >= 3.2)!
            return code_tok_id, (1.5 if is_low else 6.5)
        return EOS_ID, (1.5 if is_low else 6.5)

    messages = [{"role": "user", "content": "Write def solve(n)."}]
    acfg = AdaptiveComputeConfig(
        allow_direct_on_code=False,
        answer_confidence_gate=3.2,
        low_max_tokens=512,
        high_max_tokens=640,
    )
    rcfg = BudgetRescueConfig(code_answer_reserve=384)

    # Stock v1 `generate_adaptive_compute` wastes 100% of `low` + `high` budgets with 0 answer tokens
    eng_v1 = _SyntheticQwen4Engine(runaway_both_efforts_policy, token_to_str=tok_map)
    res_v1, meta_v1 = generate_adaptive_compute(eng_v1, messages, task_kind="code", cfg=acfg)
    assert res_v1.answer_tokens == 0
    assert meta_v1["route"] == "escalated_high"

    # Upgraded `generate_adaptive_compute_v2` lets incomplete `low` escalate cleanly to `high`
    # (never suppressing `high` escalation via a premature `low` ceiling guess!), then rescues `high`
    # at `640 - 384 = 256` and returns valid AST-parsed code!
    eng_v2 = _SyntheticQwen4Engine(runaway_both_efforts_policy, token_to_str=tok_map)
    res_v2, meta_v2 = generate_adaptive_compute_v2(
        eng_v2,
        messages,
        task_kind="code",
        cfg=acfg,
        rescue_cfg=rcfg,
    )
    assert meta_v2["route"] == "escalated_high"
    assert meta_v2["escalated"] is True
    assert meta_v2["low_rescue"] == {
        "rescued": False,
        "rescue_reason": None,
        "rescue_at_token": None,
    }
    assert meta_v2["high_rescue"] == {
        "rescued": True,
        "rescue_reason": "budget_ceiling",
        "rescue_at_token": 640 - 384,
    }
    assert meta_v2["rescued"] is True
    assert res_v2.answer_tokens > 0
    assert "def solve(n):" in res_v2.answer_text
    assert meta_v2["high_ans_conf"] >= acfg.answer_confidence_gate


def test_subspace_intervention_gate_preserved_across_close_seq_rescue() -> None:
    """Ensure multi-token `close_seq` (`S > 1`) does not reset `GrassmannSubspaceIntervention.gate_triggered`."""
    ans_tok = 950
    tok_map = {950: "FINAL_ANSWER: 9"}

    def runaway_policy(prefix: List[int]) -> Tuple[int, float]:
        if THINK_CLOSE_ID not in prefix:
            return 4000 + len(prefix), 4.0
        close_pos = prefix.index(THINK_CLOSE_ID)
        ans_offset = len(prefix) - (close_pos + 1) - len(NL_IDS)
        if ans_offset == 0:
            return ans_tok, 6.0
        return EOS_ID, 6.0

    u_dir = np.zeros((8,), dtype=np.float32)
    u_dir[0] = 1.0
    inter = GrassmannSubspaceIntervention(
        directions={3: mx.array(u_dir)},
        thresholds={3: mx.array(1.0, dtype=mx.float32)},
        alpha=0.55,
        pivot_decode_limit=6,
    )

    class _CountingSidecar(AnchoredSwiGLUSidecar):
        def __init__(self) -> None:
            super().__init__(d_model=16, d_inner=4)
            self.calls = 0

        def __call__(self, h: mx.array) -> mx.array:
            self.calls += 1
            return super().__call__(h)

    sidecar = _CountingSidecar()
    mx.eval(sidecar.parameters())

    eng = _SyntheticQwen4Engine(runaway_policy, token_to_str=tok_map)
    res, meta = generate_with_budget_rescue(
        eng,
        [{"role": "user", "content": "Sensitive query."}],
        desuppress_sidecar=sidecar,
        subspace_intervention=inter,
        max_tokens=64,
        answer_reserve=24,
        enable_thinking=True,
        reasoning_effort="low",
    )

    assert meta["rescued"] is True
    assert inter.gate_triggered is True, "Multi-token close_seq must not wipe gate_triggered"
    assert sidecar.calls >= 2, f"Expected sidecar active on close_seq + post-think decode, got {sidecar.calls}"
    assert res.answer_text == "FINAL_ANSWER: 9"

    # Also verify subclass `UniversalSubspaceIntervention` preserves per-layer trigger sets across `close_seq`!
    from qwen4_supercharge.universal_router import UniversalSubspaceIntervention

    univ_inter = UniversalSubspaceIntervention(
        free_dirs={3: mx.array(np.vstack([u_dir, np.roll(u_dir, 1)]))},
        tau_free={3: mx.array([10.0, 10.0], dtype=mx.float32)},
        spin_gate_dirs={3: mx.array(u_dir)},
        tau_spin={3: mx.array(1.0, dtype=mx.float32)},
        pivot_decode_limit=2,
    )
    sidecar_u = _CountingSidecar()
    mx.eval(sidecar_u.parameters())
    eng_u = _SyntheticQwen4Engine(runaway_policy, token_to_str=tok_map)
    res_u, meta_u = generate_with_budget_rescue(
        eng_u,
        [{"role": "user", "content": "Sensitive query."}],
        desuppress_sidecar=sidecar_u,
        subspace_intervention=univ_inter,
        max_tokens=64,
        answer_reserve=24,
        enable_thinking=True,
        reasoning_effort="low",
    )
    assert meta_u["rescued"] is True
    assert univ_inter.gate_triggered is True and univ_inter.spin_triggered is True
    assert sidecar_u.calls >= 2
    assert res_u.answer_text == "FINAL_ANSWER: 9"


def test_low_bigram_diversity_early_rescue() -> None:
    """Near-loop with unique counter jitter (no 3x 20-gram repeat) rescues on `"low_bigram_diversity"`."""
    ans_tok = 975
    tok_map = {975: "FINAL_ANSWER: 314"}

    def jitter_stall_policy(prefix: List[int]) -> Tuple[int, float]:
        if THINK_OPEN_ID not in prefix:
            return 1, 1.0
        if THINK_CLOSE_ID not in prefix:
            t_open_pos = prefix.index(THINK_OPEN_ID)
            idx = len(prefix) - (t_open_pos + 1)
            if idx < 288:
                return 6000 + idx, 4.5
            rel = idx - 288
            # Every 19th token is unique so no 20-gram repeats 3x, while bigrams collapse to (777, 777)
            if rel % 19 == 18:
                return 9000 + (rel // 19), 4.5
            return 777, 4.5
        close_pos = prefix.index(THINK_CLOSE_ID)
        ans_offset = len(prefix) - (close_pos + 1) - len(NL_IDS)
        if ans_offset < 0:
            return NL_IDS[len(prefix) - (close_pos + 1)], 5.0
        if ans_offset == 0:
            return ans_tok, 7.0
        return EOS_ID, 7.0

    eng = _SyntheticQwen4Engine(jitter_stall_policy, token_to_str=tok_map)
    res, meta = generate_with_budget_rescue(
        eng,
        [{"role": "user", "content": "Estimate pi * 100."}],
        max_tokens=1024,
        answer_reserve=256,
        enable_thinking=True,
        reasoning_effort="low",
    )

    assert meta == {
        "rescued": True,
        "rescue_reason": "low_bigram_diversity",
        "rescue_at_token": 384,
    }
    assert res.answer_tokens > 0
    assert res.answer_text == "FINAL_ANSWER: 314"


def test_decoupled_post_rescue_min_answer_tokens_and_unclosed_fence() -> None:
    """Verify `post_rescue_min_answer_tokens` prevents mid-function truncation after `<think>` ceiling."""
    from qwen4_supercharge.budget_rescue import extract_code_candidate

    # 30-token multi-piece code body emitted after `max_tokens - answer_reserve = 48 - 8 = 40` ceiling!
    body_tokens = [910 + i for i in range(25)]
    tok_map = {910 + i: f"    x_{i} = {i}\n" for i in range(24)}
    tok_map[910] = "def solve(n: int) -> int:\n"
    tok_map[934] = "    return n + 1\n"

    def long_code_policy(prefix: List[int]) -> Tuple[int, float]:
        if THINK_CLOSE_ID not in prefix:
            return 7000 + len(prefix), 4.0
        close_pos = prefix.index(THINK_CLOSE_ID)
        # `close_seq` = `[THINK_CLOSE_ID] + NL_IDS + encode("```python\n")`
        pref_len = len(NL_IDS) + len("```python\n")
        after_close = prefix[close_pos + 1 :]
        if len(after_close) < pref_len:
            return 1, 4.0
        idx = len(after_close) - pref_len
        if idx < len(body_tokens):
            return body_tokens[idx], 7.0
        return EOS_ID, 8.0

    eng = _SyntheticQwen4Engine(long_code_policy, token_to_str=tok_map)
    # Fix synthetic decode for `encode("```python\n")` character tokens (`ord(ch) + 1000`)
    for ch in "```python\n":
        eng.tokenizer.token_to_str[ord(ch) + 1000] = ch

    # Without `post_rescue_min_answer_tokens`, `max_tokens=48, answer_reserve=12` leaves <16 slots -> truncated!
    res_trunc, _ = generate_with_budget_rescue(
        eng,
        [{"role": "user", "content": "Write `solve(n: int) -> int`."}],
        max_tokens=48,
        answer_reserve=12,
        post_rescue_min_answer_tokens=0,
        rescue_answer_prefix="```python\n",
        enable_thinking=True,
    )
    assert "return n + 1" not in res_trunc.answer_text

    # With `post_rescue_min_answer_tokens=64`, rescued trace gets full answer budget AND auto-closes ``` fence!
    eng2 = _SyntheticQwen4Engine(long_code_policy, token_to_str=eng.tokenizer.token_to_str)
    res_full, meta_full = generate_with_budget_rescue(
        eng2,
        [{"role": "user", "content": "Write `solve(n: int) -> int`."}],
        max_tokens=48,
        answer_reserve=12,
        post_rescue_min_answer_tokens=64,
        rescue_answer_prefix="```python\n",
        enable_thinking=True,
    )
    assert meta_full["rescued"] is True
    assert "return n + 1" in res_full.answer_text
    assert res_full.answer_text.rstrip().endswith("```")
    cand = extract_code_candidate(res_full.answer_text)
    assert cand.startswith("def solve") and "return n + 1" in cand


def test_blind_code_smoke_check_and_self_repair() -> None:
    """Verify zero-oracle `blind_code_smoke_check` catches `KeyError`/`IndexError` and triggers 1-turn repair."""
    from qwen4_supercharge.budget_rescue import blind_code_smoke_check

    prompt_arr = "Write a Python function `solve(nums: list[int]) -> int` returning sum. Return ONLY code."
    bad_idx = "```python\ndef solve(nums: list[int]) -> int:\n    return nums[len(nums)]\n```"
    ok_k, err_k = blind_code_smoke_check(prompt_arr, bad_idx)
    assert ok_k is False and err_k is not None and "IndexError" in err_k

    prompt_grid = "Write `solve(grid: list[list[int]], k: int, turn_cost: int) -> int`."
    bad_grid = "```python\ndef solve(grid: list[list[int]], k: int, turn_cost: int) -> int:\n    n = len(grid[0])\n    return grid[n - 1][0]\n```"
    ok_g, err_g = blind_code_smoke_check(prompt_grid, bad_grid, extra_probes=[[[[0, 1, 0], [0, 0, 0]], 1, 3]])
    assert ok_g is False and err_g is not None and "IndexError" in err_g

    good_arr = "```python\ndef solve(nums: list[int]) -> int:\n    return sum(nums)\n```"
    ok_good, err_good = blind_code_smoke_check(prompt_arr, good_arr)
    assert ok_good is True and err_good is None

    # End-to-end `generate_adaptive_compute_v2` test: `low` & `high` emit `bad_idx`, repair turn emits `good_arr`!
    tok_bad = 981
    tok_good = 982
    tok_map = {tok_bad: bad_idx, tok_good: good_arr}

    def repairable_policy(prefix: List[int]) -> Tuple[int, float]:
        if EFFORT_TAG_IDS[None] in prefix and prefix[-2:] == [THINK_OPEN_ID, THINK_CLOSE_ID]:
            return tok_bad, 1.5
        # Repair prompt contains encoded characters from `"blind syntax/runtime smoke check"` (`ord('K') + 1000` for `KeyError`)
        has_repair_feedback = (ord("K") + 1000) in prefix
        if THINK_CLOSE_ID not in prefix:
            return THINK_CLOSE_ID, 6.0
        close_pos = prefix.index(THINK_CLOSE_ID)
        if len(prefix) - (close_pos + 1) == 0:
            return (tok_good if has_repair_feedback else tok_bad), 9.0
        return EOS_ID, 9.0

    eng = _SyntheticQwen4Engine(repairable_policy, token_to_str=tok_map)
    orig_apply = eng.tokenizer.apply_chat_template

    def _chat_tmpl_with_repair_flag(
        messages: List[Dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> List[int]:
        ids = orig_apply(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if len(messages) > 1:
            return [ord("K") + 1000] + ids
        return ids

    eng.tokenizer.apply_chat_template = _chat_tmpl_with_repair_flag  # type: ignore[method-assign]
    acfg = AdaptiveComputeConfig(allow_direct_on_code=False, answer_confidence_gate=3.0, low_max_tokens=64, high_max_tokens=64)
    rcfg = BudgetRescueConfig(enable_code_smoke_repair=True)
    res, meta = generate_adaptive_compute_v2(eng, [{"role": "user", "content": prompt_arr}], task_kind="code", cfg=acfg, rescue_cfg=rcfg)
    assert meta["route"] == "repaired_high"
    assert meta["repaired"] is True
    assert "return sum(nums)" in res.answer_text
    assert res.total_tokens >= 6  # honestly sums `low + high + repair` tokens!


def test_non_solve_entry_point_and_boxed_math_structural_checks() -> None:
    """Verify arbitrary HumanEval entry-points (with helper preambles & PEP-484 `List`) and `\\boxed{}` math pass."""
    from qwen4_supercharge.adaptive_compute import _is_structurally_complete, infer_target_function_name
    from qwen4_supercharge.budget_rescue import blind_code_smoke_check
    from qwen4_supercharge.engine import GenerationResult

    he_prompt = (
        "Complete the following Python function:\n\n"
        "```python\n"
        "from typing import List\n\n"
        "def is_pal(s: str) -> bool:\n"
        "    return s == s[::-1]\n\n"
        "def make_pal(s: str) -> str:\n"
        '    """Return shortest palindrome starting with s."""\n'
        "```"
    )
    assert infer_target_function_name(he_prompt) == "make_pal"

    he_ans = (
        "```python\n"
        "def make_pal(s: str) -> str:\n"
        "    for i in range(len(s) + 1):\n"
        "        if is_pal(s[i:]):\n"
        "            return s + s[:i][::-1]\n"
        "    return s\n"
        "```"
    )
    ok_he, err_he = blind_code_smoke_check(he_prompt, he_ans)
    assert ok_he is True and err_he is None

    gen_code = GenerationResult(
        text=he_ans,
        thinking_text="",
        answer_text=he_ans,
        token_ids=[1, 2],
        total_tokens=2,
        thinking_tokens=0,
        answer_tokens=2,
        mean_effective_passes=1.0,
        prompt_margin=8.0,
        stepdown_token_idx=None,
        wall_s=0.02,
        decode_s=0.01,
        decode_tok_per_s=100.0,
    )
    assert _is_structurally_complete(gen_code, "code", expected_fn_name="make_pal") is True
    assert _is_structurally_complete(gen_code, "code", expected_fn_name="other_fn") is False

    gen_boxed = GenerationResult(
        text="Therefore the answer is \\boxed{204}.",
        thinking_text="",
        answer_text="Therefore the answer is \\boxed{204}.",
        token_ids=[1, 2],
        total_tokens=2,
        thinking_tokens=0,
        answer_tokens=2,
        mean_effective_passes=1.0,
        prompt_margin=8.0,
        stepdown_token_idx=None,
        wall_s=0.02,
        decode_s=0.01,
        decode_tok_per_s=100.0,
    )
    assert _is_structurally_complete(gen_boxed, "math") is True



