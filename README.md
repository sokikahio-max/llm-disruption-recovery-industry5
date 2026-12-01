# Beyond Rescheduling: Human-Centric Governance and LLM Explanation Support for Manufacturing Disruption Recovery in Industry 5.0

Reproducibility materials for the governance-first, common-state recovery study. This archive contains the complete deterministic simulation, six comparator policies, paired statistics, sensitivity analyses and both preserved LLM explanation experiments. Operational selection does not use the LLM.

## Quick start (offline; no API key or paid calls)

Extract into a short path (e.g. `C:\CAIE_R2`). Open the directory containing this README in VS Code or a terminal. The archived results were validated with Python 3.13.5; Python 3.12 may also be used with compatible dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-offline.txt
python -m pytest tests -q
python rescore_explanation_studies.py
python verify_results.py
```

On Linux/macOS, use `python3 -m venv .venv` and `source .venv/bin/activate`. The three pytest suites execute 44 internal checks (17 operational, 7 statistical, 20 explanation). The rescorer independently checks all 120 call-to-payload hashes and preserves both source archives. Verify the headline results with `verify_results.py`. `requirements-offline.txt` pins the direct dependencies used in the validation environment; `requirements.txt` also includes the optional live API/tokenizer dependencies.

## Reproduce the operational experiments

In a **separate extracted copy** (to preserve the deposited results), run:

```powershell
python run_all.py
python -m pytest tests -q
python rescore_explanation_studies.py
python verify_results.py
```

`run_all.py` regenerates deterministic scenarios, comparisons, sensitivity results and working explanation preparation. It does not call an API unless explicitly given `--with-llm`. The archived evidence and response records are stored separately and are not overwritten by this pipeline. Working token estimates may vary depending on whether the optional tokenizer is installed. Recorded historical latency and cost are measurements/estimates from the saved calls, not newly reproduced timings.

## Where to find the data

See [RESULTS_GUIDE.md](RESULTS_GUIDE.md) for the exact result files corresponding to the reported experiments. The authoritative explanation metrics are the summaries and per-call scores in `results/factual_validation_final/r1/` and `results/factual_validation_final/r2/`. Files named `before_final_audit` and historical scores inside the R1 archive are preserved for provenance, not used as final manuscript results. The two sets of 60 calls have different evidence sets and must not be pooled as a single experiment.

The full OR-Library `jobshop1.txt` benchmark file is preserved with its original attribution and source information. The simulator uses FT06, LA01 and LA06. The benchmark file is third-party material, not claimed as original author-created data. Configuration files document the settings, while the simulator and analysis code define executable defaults.

## Interpretation

Quality, energy and safety are experimental proxies, not certified industrial measurements. The rule-based factual evaluator checks recognized action–metric–value and relational patterns and records unresolved claims; it does not prove complete semantic correctness or physical safety. No human-participant study was performed. See `docs/EXPLANATION_AUDIT.md` for detailed results and limitations.

## Optional live replication

Install `requirements.txt` and set `OPENAI_API_KEY` in your local environment only. The optional `run_llm_explanation_study.py` script uses the configured model and checks payload/model settings before resuming calls. It may incur API charges and model availability may change. It is not required for reproduction of the archived results. Never commit an API key. Use a separate working copy for new live calls.

`SHA256SUMS.txt` lists hashes of the files as distributed. Regenerated outputs may differ in formatting, environment metadata or timestamps; the manifest describes the distributed snapshot, not mutable outputs after rerunning scripts.

## Citation and release

Proposed software release: v3.0.0. See `CITATION.cff`. Cite the version-specific DOI once the archive has been published. The prior DOI refers to an earlier version. Preserve the existing repository license and third-party notices when updating the repository.
