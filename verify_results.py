"""Verify archived data and main reported numerical results, without API calls."""
from pathlib import Path
import hashlib, json, math
import pandas as pd
ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

def check(label, actual, expected, tolerance=0):
    if isinstance(expected, (float, int)):
        assert math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance), (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)
    print(f"PASS: {label}: {actual}")

for study, folder, expected in [("r1", "original_llm_study_r1", 90.61), ("r2", "llm_study_r2", 90.72)]:
    s = json.loads((R / "factual_validation_final" / study / "summary.json").read_text())
    for name, key in [("llm_call_records.jsonl", "raw_records_sha256"), ("evidence_payloads.jsonl", "payloads_sha256")]:
        p = R / folder / name
        check(study + " " + name + " SHA256", hashlib.sha256(p.read_bytes()).hexdigest(), s[key])
    check(study + " calls", s["calls"], 60)
    check(study + " verified payloads", s["verified_payload_hashes"], 60)
    scores = pd.read_csv(R / "factual_validation_final" / study / "llm_automated_scores.csv")
    check(study + " factual score", round(scores.factual_reliability_score.mean(), 2), expected, 1e-8)
    t = pd.read_csv(R / "factual_validation_final" / study / "template_automated_scores.csv")
    check(study + " template score", t.factual_reliability_score.mean(), 100, 1e-8)
    check(study + " LLM Flesch", round(scores.flesch_reading_ease.mean(), 2), 18.21 if study == "r1" else 20.15, 1e-8)
    check(study + " template Flesch", round(t.flesch_reading_ease.mean(), 2), 1.87 if study == "r1" else 1.86, 1e-8)
    check(study + " schema validity", s["schema_validity"], 1)
    check(study + " action agreement", s["selected_action_accuracy"], 1)
    check(study + " governance F1", s["governance_f1"], 1)
    if study == "r2":
        check("R2 numeric grounding (%)", round(s["numeric_grounding_mean_response_ratio"]*100,2),99.81,1e-8)
        check("R2 relational consistency (%)", round(s["relational_consistency_mean_response_ratio"]*100,2),88.32,1e-8)
        check("R2 wrong closest alternative", s["calls_with_wrong_closest_alternative"],18)
        check("R2 detected contradictions", s["calls_with_detected_numeric_or_relational_contradiction"],27)
        check("R2 either error", s["calls_with_either_detected_contradiction_or_wrong_closest_alternative"],38)
        check("R2 review flags", s["calls_with_review_flags"],18)
        check("R2 either error or flag", s["calls_with_either_error_or_review_flag"],42)

x=pd.read_csv(R/"combined_policy_results.csv")
for dataset,n,expected in [("synthetic",100,4.8),("benchmark_derived",60,11.3)]:
    d=x[x.dataset==dataset]
    check(dataset+" policies", d.policy.nunique(),7)
    assert d.groupby("policy").size().eq(n).all()
    m=d.groupby("policy").tardiness.mean()
    check(dataset+" EDD tardiness reduction (%)", round(100*(m.reactive_edd-m.governance_aware_no_llm)/m.reactive_edd,1), expected, 1e-8)
    check(dataset+" tardiness premium vs same-action control (%)", round(100*(m.governance_aware_no_llm/m.feasible_min_tardiness-1),1),21.9 if n==100 else 4.5,1e-8)
    base=d[d.policy=="governance_aware_no_llm"]
    assert base.completed.all() and not base.escalation_required.any()
    assert (base.max_quality_risk<=0.10+1e-12).all() and (base.max_safety_risk<=0.08+1e-12).all()
    print("PASS: "+dataset+" base selection governance")
for name,count in [("operational",17),("statistical",7),("explanation",20)]:
    df=pd.read_csv(R/f"{name}_test_report.csv")
    check(name+" internal checks",len(df),count)
    assert df.passed.all()
print("Archived headline values and integrity checks passed.")
