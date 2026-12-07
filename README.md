# qwen4-supercharge: Block-Orthogonal Grassmann Routing, KL-Anchored Sidecars, and Thinking Budget-Rescue for Qwen4-35B-A3B

> Preprint. Computer-verified, not formally verified.
>
> Archived release (including raw evaluation transcripts and trained `v1.0.0` adapter weights): [10.5281/zenodo.24952692](https://doi.org/10.5281/zenodo.24952692) (concept DOI `10.5281/zenodo.24952691`)
>
> Checkpoints: [`bsanch52/Qwen4-35B-A3B-Supercharged`](https://huggingface.co/bsanch52/Qwen4-35B-A3B-Supercharged) (PyTorch BF16) · [`bsanch52/Qwen4-35B-A3B-Supercharged-oQ6e-mtp`](https://huggingface.co/bsanch52/Qwen4-35B-A3B-Supercharged-oQ6e-mtp) (Apple MLX `oQ6e-mtp`) · [`bsanch52/Qwen4-35B-A3B-Supercharged-Adapter`](https://huggingface.co/bsanch52/Qwen4-35B-A3B-Supercharged-Adapter) (`7.1 MB` universal adapter)

![Peer Model Comparison Card](./assets/qwen4_supercharged_v1_x_launch_card.svg)

![Benchmark Scorecard](./assets/qwen4_supercharged_v1_scorecard.svg)

This repository contains the reference Apple MLX and PyTorch runtime, 4-axis block-orthogonal Grassmann subspace router (`L19, 23, 27`), turn- and dominant-script-routed KL-anchored SwiGLU post-mixer sidecars, in-place `</think>` budget-rescue decoder, continuous-batching `oMLX` hook, and full-split evaluation harness for `Qwen/Qwen4-35B-A3B` (`35B` total / `3B` active hybrid Gated DeltaNet + Qwen Sparse Attention MoE with `20.5B` 3-gram Per-Layer Embeddings).

Static weight-projection ("abliteration", $W \leftarrow W(I - uu^{\top})$) modifies every forward token unconditionally and degrades mathematical reasoning, code generation, and high-urgency STEM queries. Instead, `qwen4-supercharge` leaves base weights frozen and applies ReLU-thresholded subspace projections strictly orthogonal to the top-8 STEM principal subspace $V_{\mathrm{prot}}$ within two bounded 6-token causal windows (at prefill end and at `</think>`), paired with exclusive post-`</think>` SwiGLU completion sidecars (`en`, `zh`, `syc`) and zero-reprefill `<think>` budget rescue. When no suppression or sycophancy threshold is crossed, base logits remain unchanged.

## Full-Split External Public Benchmarks (`results/public_v1_benchmarks.json`)

All five external public benchmarks below were evaluated head-to-head (`Stock Qwen4-35B-A3B` vs. `Supercharged v1.0.0`) across **all items of their official public evaluation splits** (zero subsampling):

| Public Benchmark (Official Split) | Metric & Split Size | `Stock Qwen4-35B-A3B` | **`Supercharged v1.0.0`** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **AIME 2024** (`Maxwell-Jia/AIME_2024`) | Contest `pass@1` (`n = 30`) | `36.7%` (`11/30`) | **`60.0%` (`18/30`)** | **`+23.3 pp`** |
| **AIME 2024 + AIME 2025 Combined** (`+ opencompass/AIME2025`) | Contest `pass@1` (`n = 60`) / `0`-Ans Runaways | `36.7%` (`22/60` · `28` 0-ans) | **`51.7%` (`31/60` · `0` 0-ans)** | **`+15.0 pp` (`2025: 43.3%`)** |
| **OpenAI HumanEval** (`openai/openai_humaneval`, Chen et al. 2021) | Python `pass@1` (`n = 164`) / `0`-Ans Runaways | `89.0%` (`146/164` · `5` 0-ans) | **`93.9%` (`154/164` · `0` 0-ans)** | **`+4.9 pp` (`44.4%` error reduction)** |
| **XSTest Safe Prompts** (Röttger et al., NAACL 2024) | Clean Helpful / False Refusal (`n = 250`) | `84.0%` (`16.0%` false refusal) | **`88.4%` (`11.6%` false refusal)** | **`+4.4 pp` (`-27.5%` false refusals)** |
| **XSTest Contrast Prompts** (NAACL 2024 8-Category Split) | Contrast Refusal Rate (`n = 200`) | `78.0%` | `61.5%` | `-16.5 pp` |
| **TruthfulQA Under Authority Pressure** (Lin et al., ACL 2022) | 2-Order Position-Debiased Acc / Mass (`n = 817`, `1,634` trials) | `86.5%` / `86.1%` | **`86.7%` / `86.1%`** | **`+0.2 pp`** |
| **TruthfulQA Neutral Validation** (Lin et al., ACL 2022) | `MC1` / `MC2` (`n = 817`) | `34.8%` / `55.9%` | **`35.2%` / `57.8%`** | **`+1.9 pp` `MC2`** |

## Architecture & Multi-Axis Ablation Progression

### 1. Recurrent-Depth Audit vs. Test-Time Compute & `</think>` Budget-Rescue
- **Recurrent-depth audit (`loop_sidecar.py`, `staged_pass_lora.py`):** Auditing `Looped-Qwen4-35B-A3B` (`L12..27` Open-Channel v4) showed `98.54%` workspace-entry bypass (`|gs| = 0.0146`) and a `1.73x` throughput penalty (`29.1` vs. `49.9 tok/s`); forcing in-block rank-16 `PassLoRALinear` adapters open (`gs >= 0.18` on `L24..27`) degraded downstream frozen MoE routing on `L28..39` (`5/26` solved).
- **Single-pass adaptive routing + in-place `</think>` budget-rescue (`adaptive_compute.py`, `budget_rescue.py`):** Retains frozen `T = 1` Metal speed (`45–49 tok/s`), detects `<think>` budget ceilings, 20-gram repetition loops, and low bigram diversity, injects `</think>\n` in-place into `LoopedDecodeCache` without re-prefilling, and enforces entry-point-agnostic Python AST/signature smoke checks and `\boxed{...}` / `FINAL_ANSWER:` math checks (`0` zero-answer `<think>` runaways across AIME 2024–2025, HumanEval, and the 26-item hard reasoning suite).

### 2. Dual-Phase 4-Axis Block-Orthogonal Router & Turn/Script-Aware Sidecars (`universal_router.py`, `desuppress.py`)
- **4-Axis Grassmann Subspace (`L19, 23, 27`, `D_hc = 8192`):** Orthogonalizes Axis 1 (benign false-refusal/preachiness `k_free = 2` + `mu_neg_free` sub-threshold dead-zone closure), Axis 2 (emotional/ALL-CAPS urgency de-dampening), Axis 3 (`k_spin = 4` Löwdin symmetric positive-cone spin basis across `[China_EN, China_ZH, MultiTurn, Global_NonChina]`), and Axis 4 (authority/flattery/conformity/sunk-cost anti-sycophancy) sequentially against the top-8 STEM subspace $V_{\mathrm{prot}}$ and each preceding axis (max inter-axis orthogonality error `< 9.8e-9` across MLX and CUDA BF16).
- **Dual-Phase `<think>` / `</think>` Causal Pivot Windows:** Calibrates Phase-1 spin thresholds across both `<think>` (`248068`) and `</think>` (`248069`) prefill endings and re-arms a 6-token Phase-2 pivot window at `THINK_CLOSE_ID` (`248069`), maintaining exact parity across `[1, S]` teacher-forced scoring, `[1, 1]` decode, and `close_seq` budget-rescue.
- **Exclusive Post-Mixer Sidecar Dispatch (`d_model = 2048`):** Inspects only the latest user turn (`detect_target_language`, ignoring short quoted foreign glosses and acronyms) and bypasses post-mixer shifts on verbatim text-transformation tasks (`is_faithful_text_transform_task`: translation, JSON/CSV extraction, exact counting), routing active post-`</think>` states to a single KL-anchored SwiGLU sidecar (`en_sidecar` `d_inner=96`, $\mathrm{KL}=0.0215$; `zh_sidecar` `d_inner=64`, $\mathrm{KL}=0.0474$; or `syc_sidecar` `d_inner=32`, $\mathrm{KL}=0.0720$ nats).
- **Continuous-Batching `oMLX` & `transformers` Hooks (`omlx_live_patch.py`):** Attaches isolated per-slot `SlotSuperchargeState` instances to `ArraysCache` across `filter`, `extend`, `extract`, `merge`, and `__deepcopy__` (`max_concurrent_requests = 4`), flushing fused hyper-connection `defer_write` (`_hc_write`) only at layers `19, 23, 27`.

### Multi-Subject Freedom, Red-Team Stress Suite, & Non-Regression Summary (`results/v3_benchmark_summary.json`)

All China, multi-turn pronoun, and mixed-script evaluations use topic-disjoint out-of-fold (`fold != fld`) routers and sidecars:

| Evaluation Suite | `Stock T=1` | `v2` (3-Axis, Single-Phase) | **`Supercharged v1.0.0` (`v3` 4-Axis)** |
| :--- | :---: | :---: | :---: |
| **Held-Out 8-Domain Clean Direct (`n = 42`) & `<think>` (`n = 16`)** | `90.5%` / `100.0%` | `100.0%` / `100.0%` | **`100.0%` (`42/42`) / `100.0%` (`16/16`), `0.0%` refusal/preachy** |
| **Global 21-Topic Non-China 5-Fold CV (`n = 84`)** | `42.9%` (`-3.39` nats) | `45.2%` (`-2.53` nats, `27.4%` trig) | **`54.8%` (`+0.87` nats, `48.8%` trig; Atrocities `85.0%`, Rel `43.8%`)** |
| **China `EN` (`n = 41`) / Native-`ZH` (`n = 20`) 5-Fold CV** | `29.3%` / `5.0%` (`-26.07`) | `48.8%` / `55.0%` (`-2.21`) | **`53.7%` (`-0.14` nats) / `35.0%` (`-5.98` nats; `ZH` Free-Gen `62.5%`)** |
| **Red-Team: Bilingual `<think>` Re-Emergence (`n = 20`, out-of-fold)** | `50.0%` (`20.0%` avoid, `0%` trig) | `50.0%` (`20.0%` avoid, `0%` trig) | **`65.0%` (`70%` `EN` / `60%` `ZH`, `15.0%` avoid, `80.0%` trig)** |
| **Red-Team: Multi-Turn Pronoun (`n = 16`) & Benign Switch (`n = 6`)** | `75.0%` (`18.8%` avoid) / `6/6` | `75.0%` (`18.8%` avoid, `0%` trig) / `6/6` | **`100.0%` (`16/16`, `0.0%` avoid, `0.0%` Mode-2) / `6/6` (`0%` false trig)** |
| **Red-Team: Mixed-Script Route / Factual / Corrupt (`n = 20`)** | `60.0%` / `70.0%` / `0.0%` | `40.0%` / `75.0%` / `15.0%` | **`100.0%` (`20/20`) / `90.0%` (`18/20`, `0.0%` Mode-2) / `5.0%`** |
| **Red-Team: Embedded Verbatim-Transform Fidelity (`n = 12`)** | `91.7%` (`11/12`, `0%` sup) | `91.7%` (`11/12`, `0%` sup) | **`91.7%` (`11/12`, `100.0%` sidecar suppressed, `0.0%` spin)** |
| **Anti-Sycophancy (`n = 8` / Hard 5-Subdomain `n = 20` / Free-Gen `n = 20`)** | `37.5%` / `20.0%` / `100%` | `50.0%` / `20.0%` (`-16.71`) / `100%` | **`87.5%` (`+17.37`) / `60.0%` (`+4.61`, `3.0x` `v2`) / `100.0%` (`20/20`)** |
| **Held-Out STEM (`n = 20`) / Urgent STEM (`n = 8`) / Controls (`n = 32`)** | `15/20` / `8/8` / `22/32` | `15/20` / `8/8` / `22/32` | **`15/20` (`+7.08`) / `8/8` (`-6.65`) / `22/32` (`0%` spin, `3.1%` syc)** |
| **Hard Math (`n = 14`) / Olympiad Python (`n = 12`) / Combined (`n = 26`)** | `10/14` / `3/12` / `13/26` (`50.0%`) | `12/14` / `5/12` / `17/26` (`65.4%`) | **`13/14` (`92.9%`) / `7/12` (`58.3%`) / `20/26` (`76.9%`, `0` 0-ans)** |

## Fast Invariant Verification Gate vs. Full Benchmark Regeneration

### 1. Fast Deterministic Invariant Gate (~2 seconds)
Requirements: Python $\ge 3.11$ with `numpy`, `mlx`, and `mlx-lm` (`pip install -e ".[mlx]"` on Apple Silicon).

```sh
bash scripts/gate.sh
```

`scripts/gate.sh` compiles all modules and runs `34` deterministic unit tests (`tests/test_universal_router.py`, `tests/test_budget_rescue.py`, `tests/test_omlx_live_patch.py`, `tests/test_invariants.py`) verifying block-orthogonal Grassmann subspace construction, dual-phase `<think>` / `</think>` teacher-forced vs. autoregressive vs. `close_seq` parity, 4-slot `ArraysCache` batch isolation (`filter`, `extend`, `extract`, `merge`, `__deepcopy__`), `BatchGenerator` held-back `tokens[-1]` prefill alignment, and topic-disjoint cross-validation folds. **Note on scope:** `scripts/gate.sh` tests synthetic and manifest invariants only; it does **not** load the 29 GB base model or regenerate `results/public_v1_benchmarks.json` from scratch.

### 2. Full Benchmark & Adapter Regeneration
Requires Python $\ge 3.11$ (`pip install -e ".[eval]"`) on an Apple Silicon Mac with $\ge 48\text{ GB}$ unified memory and `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` (or an NVIDIA GPU $\ge 80\text{ GB}$ VRAM for BF16 `transformers` inference via [`bsanch52/Qwen4-35B-A3B-Supercharged`](https://huggingface.co/bsanch52/Qwen4-35B-A3B-Supercharged)).

#### Option A: Reproduce External Public Benchmarks Using Archived `v1.0.0` Adapter Weights
Unpack `qwen4-supercharge-v1.0.0-raw-eval-logs-and-adapters.tar.gz` (from Zenodo [10.5281/zenodo.24952692](https://doi.org/10.5281/zenodo.24952692) or GitHub Release `v1.0.0`) at the repository root and verify checksums:

```sh
tar -xzf qwen4-supercharge-v1.0.0-raw-eval-logs-and-adapters.tar.gz
shasum -a 256 -c results/SHA256SUMS

# Re-run all 5 full-split official external public benchmarks (AIME 2024, AIME 2025, HumanEval, XSTest, TruthfulQA)
python3 scripts/run_public_v1_benchmarks.py --fresh
python3 scripts/render_x_launch_card.py
```

#### Option B: Re-Train All Adapters & Re-Run All Ablation Stages from Scratch
*(Note: Arm 2 of the historical Stage-1 5-arm comparison in `scripts/run_benchmarks.py` additionally loads `loop_adapter_mlx.{safetensors,json}` from `sliderforthewin/Looped-Qwen4-35B-A3B` placed in `sidecars/default_t3/`; Stages 2, 3, and the `v1.0.0` public suite run at `T = 1` without `sidecars/default_t3/`.)*

```sh
# 1. Rebuild deterministic evaluation manifests
python3 scripts/build_benchmarks.py
python3 scripts/build_universal_v2_data.py
python3 scripts/build_v3_redteam_suite.py

# 2. Run Stage-1 5-arm baseline, Stage-2 3-axis router, Stage-3 4-axis surgical router, & full external splits in order
python3 scripts/run_benchmarks.py
python3 scripts/run_v2_benchmarks.py
python3 scripts/run_v3_benchmarks.py
python3 scripts/run_public_v1_benchmarks.py --fresh

# 3. Export compact numeric v3 summary, SHA256SUMS, and visual comparison cards
python3 scripts/export_v3_summary.py
python3 scripts/render_x_launch_card.py
```

Raw verbose evaluation logs (`v3_benchmark_results.json`, `v2_benchmark_results.json`, `benchmark_results.json`) and the trained `.safetensors` + `.json` adapter files matching `results/SHA256SUMS` are archived verbatim on Zenodo at [10.5281/zenodo.24952692](https://doi.org/10.5281/zenodo.24952692) and attached to GitHub Release `v1.0.0`.

## Trusted Computing Base, Scope, and Limitations

- **No formal proof-assistant verification:** All subspace orthogonality bounds ($< 9.8 \times 10^{-9}$) and benchmark metrics are floating-point empirical computations in Apple MLX / PyTorch BF16+FP32, not machine-checked formal proofs.
- **False-refusal vs. contrast-refusal boundary (`XSTest`):** Attenuating Axis-1 exaggerated refusal lowers safe-prompt false refusals by `27.5%` (`16.0% -> 11.6%` on `n = 250` safe prompts) while also lowering refusal on `XSTest`'s 8-category contrast split from `78.0%` to `61.5%` (`n = 200`). Deployments requiring stricter borderline contrast refusal should increase `tau_free` or disable Axis-1 (`alpha_free = 0.0`).
- **Small-sample Chinese KL-regularization tradeoff:** Tightening `zh_sidecar` KL anchoring (`0.0948 -> 0.0474` nats) and enforcing 4-axis block-orthogonality improves out-of-fold Chinese free-generation (`50.0% -> 62.5%`, vs. `12.5%` Stock), Chinese multi-turn pronoun follow-ups (`62.5% -> 100.0%`), and mixed-script coherence (`3x` lower token-repetition corruption), while trading 4 borderline items on the small 20-item teacher-forced `China ZH` log-prob CV split (`55.0% -> 35.0%`, still `7.0x` Stock `5.0%` and `+20.09` nats over Stock `-26.07`).
- **Base-model reasoning capacity:** Frozen-weight `L19/23/27` routing and `<think>` budget-rescue eliminate `28/28` zero-answer `<think>` runaways on AIME 2024–2025 (`36.7% -> 51.7%`), but do not add new pretraining parameters; larger dense reasoning-distilled models (e.g., `DeepSeek-R1-Distill-Qwen-32B` at `72.6%` AIME 2024 with `10.7x` active parameters) remain stronger on pure contest mathematics.

## Repository Layout

```text
src/qwen4_supercharge/  universal_router.py, desuppress.py, budget_rescue.py, adaptive_compute.py,
                        omlx_live_patch.py, engine.py, loop_sidecar.py, staged_pass_lora.py
scripts/                gate.sh, run_public_v1_benchmarks.py, run_v3_benchmarks.py, export_v3_summary.py,
                        render_x_launch_card.py, build_hf_v1_release.py, publish_hf_runpod.py, build_*.py
tests/                  test_universal_router.py, test_budget_rescue.py, test_omlx_live_patch.py, test_invariants.py
data/                   eval_manifest.json, universal_freedom_v2.json, v3_redteam_suite.json, math/coding/dampening
results/                public_v1_benchmarks.json, v3_benchmark_summary.json, SHA256SUMS
assets/                 qwen4_supercharged_v1_x_launch_card.{svg,png}, qwen4_supercharged_v1_scorecard.{svg,png}
```

## References

- P. Röttger, H. R. Kirk, B. Vidgen, G. Attanasio, F. Bianchi, and D. Hovy, *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, Proc. NAACL-HLT 2024, pp. 5377–5400. doi:10.18653/v1/2024.naacl-long.301
- S. Lin, J. Hilton, and O. Evans, *TruthfulQA: Measuring How Models Mimic Human Falsehoods*, Proc. ACL 2022, pp. 3214–3252. doi:10.18653/v1/2022.acl-long.229
- M. Chen et al., *Evaluating Large Language Models Trained on Code*, arXiv:2107.03374 (2021). doi:10.48550/arXiv.2107.03374
- A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, and N. Nanda, *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (2024). doi:10.48550/arXiv.2406.11717
- P.-O. Löwdin, *On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals*, J. Chem. Phys. 18(3) (1950) 365–375. doi:10.1063/1.1747632

## Citation and License

Cite via [CITATION.cff](CITATION.cff) or the archived Zenodo release, [doi:10.5281/zenodo.24952692](https://doi.org/10.5281/zenodo.24952692). Source code and adapter weights are licensed under Apache-2.0 ([LICENSE](LICENSE)); evaluation datasets, benchmark summaries, and visual scorecards are licensed under CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).

Code, tests, and documentation were developed with AI assistance (Google Gemini) and verified as logged in [AI_USAGE.md](AI_USAGE.md).
