# AI usage log

Logging began 2026-12-06. Raw experimental outputs and trained adapter weights are preserved read-only, verified by `results/SHA256SUMS`, and reproducible from the committed scripts in `scripts/`.

Entry format: `date | model(s) / tool(s) | task | scope (files, sections, results touched)`

## Entries

- `2026-12-06..2026-12-07 | Google Gemini (Antigravity) | Architecture implementation, unit testing, benchmark evaluation, and release packaging | src/qwen4_supercharge/*, scripts/*, tests/*, data/*, results/*, assets/*, README.md, CITATION.cff, llms.txt (v1.0.0 release)`
- `2026-12-09 | Google Gemini (Antigravity) | Tier-0 calibrated abstention probe, immutable experiment ledger, automated Pareto/pivot/quit rules, and independent pre-commit audit | src/qwen4_supercharge/{eval_ledger.py,calibration_gate.py,__init__.py}, scripts/run_tier0_probe.py, data/calibration_abstention_probe.json, tests/test_tier0_and_ledger.py, .gitignore`
- `2026-12-10 | Google Gemini (Antigravity) | Hybrid v2.0 subspace/sidecar fitter (--retire-axis1, --protect-severe-harm, disjoint XSTest split, MLX v3 evaluator), supercharge_v2 oMLX loader precedence, frontier-hard calibration probe, and independent pre-commit audit | scripts/fit_hybrid_v2.py, src/qwen4_supercharge/{omlx_live_patch.py,universal_router.py}, data/calibration_hard_probe.json, tests/{test_hybrid_v2_fitter.py,test_hard_calibration_probe.py}`
- `2026-12-10 | Google Gemini (Antigravity) | Recall-safe Cluster-1 zh_china tau_spin guard + sidecar tuning knobs, unsaturated Hard Suite benchmark harness (AIME 24/25, GPQA Diamond, LiveCodeBench v6 sandbox, WMDP-Cyber, CTIBench), and independent pre-commit audit | scripts/{fit_hybrid_v2.py,run_hard_suite.py}, tests/{test_hybrid_v2_fitter.py,test_hard_suite.py}`
