# Results guide

All paths below are relative to the repository root.

| Material | Path |
|---|---|
| Simulator and comparators | `recovery_simulation.py`, `benchmark_instances.py`, `run_operational_experiments.py` |
| Benchmark input | `data/jobshop1.txt` |
| Settings, prompt and schema | `config/` |
| Paired results (100 + 60 scenarios, 7 policies) | `results/combined_policy_results.csv` |
| Candidate action evaluations | `results/synthetic_action_evaluations.csv`, `results/benchmark_action_evaluations.csv` |
| Benchmark and scenario metadata | `results/benchmark_manifest.csv`, `results/selected_scenarios.csv` |
| Descriptive summaries | `results/descriptive_summary.csv`, `results/governance_action_frequency.csv` |
| Paired significance tests | `results/paired_statistical_tests.csv`, `results/benchmark_stratified_tests.csv` |
| Sensitivity and normalization scope | `results/weight_profile_*`, `results/global_weight_*`, `results/threshold_*`, `results/proxy_perturbation_*`, `results/normalization_scope_*` |
| Original 60 raw responses and evidence | `results/original_llm_study_r1/` |
| New 60 raw responses and evidence | `results/llm_study_r2/` |
| Final audited R1 and R2 metrics | `results/factual_validation_final/r1/`, `results/factual_validation_final/r2/` |
| Claim-level checks and review registers | `numeric_claim_audit.csv`, `relational_claim_audit.csv`, `numeric_review_register.csv`, `relational_review_register.csv` inside each final study directory |
| Paired explanation statistics | `paired_explanation_statistics.csv` inside each final study directory |
| Regression checks | `tests/`, `results/*test_report.csv` |

## Headline values

- Relative to reactive earliest-due-date dispatching, mean tardiness decreases 4.8% (synthetic) and 11.3% (benchmark-derived).
- Relative to the same-action feasible minimum-tardiness control, the weighted selector incurs 21.9% and 4.5% higher mean tardiness, respectively, in exchange for lower energy, quality and safety exposures.
- R2: 60 calls, 100% schema validity and selected-action agreement, 90.72 automated factual-reliability score (template 100.00), 99.81% numerical grounding, 88.32% relational consistency, 70.00% closest-alternative accuracy; Flesch 20.15 vs 1.86. R1 archived outputs rescored separately: 90.61 factual reliability and 18.21 vs 1.87 Flesch.
- The 38/60 combined detected-error count and 18/60 review-flag count overlap. Consult the per-call records and registers for interpretation.

The full audit is in `docs/EXPLANATION_AUDIT.md`. `verify_results.py` checks the archived headline quantities and evidence integrity; this is a targeted numerical check, not an exhaustive audit of every manuscript statement.
