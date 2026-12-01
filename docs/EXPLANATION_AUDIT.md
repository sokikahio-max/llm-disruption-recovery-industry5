# R2 factual validation — offline audit report

**Manuscript:** Beyond Rescheduling: Human-Centric Governance and LLM Explanation Support for Manufacturing Disruption Recovery in Industry 5.0

**Scope:** Reviewer #7, points 5–7,. This report does not replace the manuscript consistency audit. No operational simulations or live LLM requests were needed to obtain the explanation rescoring results. The original and R2 calls are audited as separate experiments.

## 1. Code changes and evidence integrity

- `claim_grounding.py`: recognizes numerical statements, binds them to a named action (or the explicit selected/alternative context) and a metric, and checks the resulting value against the bound evidence. Configured thresholds, aggregate exposure and maximum operation-level risk are distinguished. The evaluator allows rounding at the displayed decimal precision; zero is checked as zero. Unsupported or unresolved statements receive no numerical grounding credit.
- `explanation_evaluation.py`: strengthens explicit comparison, score, threshold and aggregate-versus-maximum checks; records determinate contradictions and separate review-required flags. Decimal-safe sentence counting is directly tested.
- `rescore_explanation_studies.py`: uses distinct immutable archives for R1 and R2, checks all 120 call-to-payload hashes, all scenario/repetition keys, and raw-versus-parsed output equality. It scores all 120 responses and 24 deterministic templates offline. SHA-256 checks before and after each audit verify that the raw inputs are unchanged.
- `rescore_original_llm_outputs.py`: explicitly uses the R1 archive, not the current R2 working results.
- `tests/test_operational.py`: adds an injected all-incomplete-simulations test. All four candidates are forced incomplete at the simulator/selector interface. The selector returns no action, no selected result, and an escalation flag. This tests the exceptional branch; it is not an observed industrial disruption.
- The 20 explanation checks include wrong-action, wrong-metric, threshold/value, multi-action, closest-alternative, unrelated-quantity, zero-risk and original-reviewer-example tests. Pytest wrappers allow standard test discovery.
- `run_llm_explanation_study.py`: prevents resuming old calls against different payload hashes or model settings.

**Validation:** 17/17 operational checks, 7/7 statistical checks, 20/20 explanation checks. `python -m pytest tests -q` completed with three passing suite-level tests (44 internal checks). The offline audit ran successfully. Environment used here: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, statsmodels 0.14.6.

## 2. Original 60 calls preserved and rescored

The response explicitly identified in Reviewer #7's point 6 is `benchmark_derived:50`, repetition 1 in the R1 archive. It says that reschedule-only complies with the safety thresholds, unlike bypass and degraded mode. Bypass has maximum safety risk **0.0148**, below the configured **0.08** limit, and is governance-feasible. The false contrast is detected as `safety:false_threshold_contrast:bypass`. Its previous perfect automated score of 100.00 is replaced by **98.61** under the current rubric. The original response and evidence have not been edited.

The R1 archive's raw-record SHA-256 is `e474b32bc2c13b83b031556292b487eaecc9acbc6bd59d3694dd467825fca635`; the R2 archive's is `271b1688ab38ebba922b70a2024d608d5ec49fcaec68abbc53a6858e44da0da0`.

## 3. Authoritative rescoring values

| Metric | R1 archived calls, current evaluator | R2 calls, current evaluator |
|---|---:|---:|
| Calls / scenarios | 60 / 12 | 60 / 12 |
| Validity / action agreement | 100% / 100% | 100% / 100% |
| Governance F1 / four-criterion coverage | 1.00 / 1.00 | 1.00 / 1.00 |
| Closest feasible alternative accuracy | 78.33% | 70.00% |
| Numeric grounding, mean response-level ratio | 99.79% | 99.81% |
| Numeric claims supported / contradicted / unresolved | 403 / 0 / 1 | 395 / 0 / 1 |
| Matched determinate relation checks supported / contradicted | 211 / 18 | 284 / 39 |
| Review-required relation flags (claim-level) | 25 | 23 |
| Relational consistency, mean response-level ratio | 94.01% | 88.32% |
| Limitations explicitly acknowledged | 43.33% | 58.33% |
| Template composite automated factual reliability | 100.00 | 100.00 |
| LLM composite automated factual reliability | 90.61 | 90.72 |
| Calls with detected numeric/relational contradiction | 16/60 | 27/60 |
| Calls with incorrect closest alternative | 13/60 | 18/60 |
| Calls with either detected contradiction or wrong alternative | 24/60 | 38/60 |
| Calls with review-required flag(s), numeric or relational | 20/60 | 18/60 |
| Calls with either detected error or review flag | 36/60 | 42/60 |
| Mean template / LLM word count | 151.17 / 184.83 | 152.00 / 189.33 |
| Mean template / LLM Flesch | 1.87 / 18.21 | 1.86 / 20.15 |
| Mean pairwise Jaccard | 0.602 | 0.580 |
| Mean / median / p95 latency (seconds) | 4.31 / 4.26 / 5.91 | 4.21 / 3.97 / 4.96 |
| Input / output tokens | 103970 / 19126 | 103805 / 19457 |
| Estimated total API cost (USD, original live-run metadata) | 0.0721896 | 0.0726532 |

The R2 headline operational results do not change because the evaluator is downstream of frozen selection. R1 and R2 explanation results have different evidence sets and should not be pooled or interpreted as a controlled longitudinal improvement in the LLM.

### Paired scenario-level statistics

Each LLM metric is averaged over the five calls for that scenario, and paired with its deterministic-template value. Bootstrap CIs use 5,000 resamples of the 12 scenario-level differences, with seed 2026. Tests are two-sided Wilcoxon signed-rank tests. The factual composite retains the equal-weight nine-component rubric. Numeric claims unresolved by the rules receive no grounding credit; review-required relational statements are reported separately and excluded from the determinate ratio.

| Study | Metric | Mean LLM − template | 95% CI | Wilcoxon p | Paired Cohen dz |
|---|---|---:|---|---:|---:|
| R1 | Factual reliability | −9.39 | [−12.84, −6.33] | 0.000488 | −1.53 |
| R1 | Flesch reading ease | +16.34 | [14.41, 18.39] | 0.000488 | +4.43 |
| R2 | Factual reliability | −9.28 | [−12.87, −5.79] | 0.000977 | −1.40 |
| R2 | Flesch reading ease | +18.29 | [16.35, 20.06] | 0.000488 | +5.32 |
| R2 | Word count | +37.33 | [32.52, 42.52] | 0.000488 | +3.98 |

## 4. Interpretation limitations

The claim checker is deliberately bounded. It checks recognized numerical and relational patterns and provides traceable evidence and review flags. It is not a general natural-language entailment model, cannot establish that every unchecked or ambiguous statement is true, and does not replace independent expert review. All calls were processed by the same evaluator; the targeted checks and registers should not be described as a human-participant or independently blinded expert-rating study. In particular, lexical or pragmatic claims about physical safety, quality assurance or operator benefit are not established by simulation proxies or by the composite score.

## 5. Reproduction commands

Run from the extracted repository root with the dependencies installed:

```powershell
python -m pytest tests -q
python rescore_explanation_studies.py
```

No API key or network request is needed for either command. The source archives and derived outputs are separate. The authoritative summaries are `results/factual_validation_final/r1/summary.json` and `results/factual_validation_final/r2/summary.json`; the paired results and claim-level audit registers sit alongside them.
