"""Offline audit of the preserved R1 and R2 explanation studies.

No network calls. Inputs are never overwritten. The two studies use their own
frozen evidence, and every record's payload hash and scenario/repetition are
verified before scoring. The output directories are separate from raw inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from claim_grounding import numeric_claim_audit
from explanation_evaluation import (generate_template_structured, payload_hash,
    score_as_dict, score_output, validate_structure, relational_claim_audit,
    render_structured_explanation, pairwise_jaccard)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARCHIVES = {"r1": RESULTS / "original_llm_study_r1", "r2": RESULTS / "llm_study_r2"}
OUT = RESULTS / "factual_validation_final"


def load_jsonl(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def paired_summary(llm, template, metric, seed=2026):
    # Scenario is the independent paired unit, not the 60 repeated calls.
    a=llm.groupby("scenario_key")[metric].mean().sort_index()
    b=template.set_index("scenario_key")[metric].sort_index()
    assert a.index.equals(b.index)
    d=(a-b).to_numpy(); rng=np.random.default_rng(seed)
    draws=d[rng.integers(0,len(d),size=(5000,len(d)))].mean(axis=1)
    p=float(wilcoxon(d,alternative="two-sided").pvalue) if np.any(d!=0) else 1.0
    sd=float(d.std(ddof=1)); dz=float(d.mean()/sd) if sd else None
    return {"metric":metric,"paired_scenarios":len(d),"template_mean":float(b.mean()),"llm_mean":float(a.mean()),
        "mean_llm_minus_template":float(d.mean()),"bootstrap_resamples":5000,"bootstrap_seed":seed,
        "ci95_low":float(np.quantile(draws,.025)),"ci95_high":float(np.quantile(draws,.975)),"wilcoxon_p":p,"cohen_dz":dz}


def audit_study(study):
    source=ARCHIVES[study]; dest=OUT/study; dest.mkdir(parents=True,exist_ok=True)
    inputs=[source/"evidence_payloads.jsonl",source/"llm_call_records.jsonl",source/"selected_scenarios.csv"]
    before={p.name:sha256(p) for p in inputs}
    evidence=load_jsonl(inputs[0]); records=load_jsonl(inputs[1]); selection=pd.read_csv(inputs[2])
    lookup={r["scenario_key"]:r for r in evidence}
    assert len(evidence)==len(lookup)==12
    assert len(records)==60
    assert len(selection)==12 and selection["scenario_key"].nunique()==12
    assert set(selection["scenario_key"])==set(lookup)
    expected={(k,i) for k in lookup for i in range(1,6)}
    assert len({(r["scenario_key"],int(r["repeat"])) for r in records})==len(records)
    assert {(r["scenario_key"],int(r["repeat"])) for r in records}==expected
    for k,r in lookup.items():
        assert payload_hash(r["payload"])==r["payload_hash"]
        s=selection.loc[selection["scenario_key"]==k].iloc[0]
        assert s["payload_hash"]==r["payload_hash"]
        assert s["selected_action"]==r["payload"]["decision_configuration"]["deterministic_selected_action"]
    scores=[]; numeric=[]; relations=[]; rendered=[]
    def evaluate(k,method,repeat,output):
        p=lookup[k]["payload"]; valid,errors=validate_structure(output,p)
        # These preserved experiments had no structurally invalid responses.
        # Fail visibly rather than silently dropping invalid responses.
        assert valid,(study,k,repeat,errors)
        scores.append(score_as_dict(score_output(output,p,k,method,repeat)))
        id_fields={"study":study,"scenario_key":k,"method":method,"repeat":repeat}
        numeric.extend({**id_fields,**row} for row in numeric_claim_audit(output,p))
        relations.extend({**id_fields,**row} for row in relational_claim_audit(output,p))
        rendered.append({**id_fields,"payload_hash":lookup[k]["payload_hash"],"rendered_explanation":render_structured_explanation(output),"structured_output":json.dumps(output,sort_keys=True)})
    for r in records:
        k=r["scenario_key"]; assert r["payload_hash"]==lookup[k]["payload_hash"]
        assert isinstance(r["parsed_output"],dict) and not r["parse_error"]
        assert json.loads(r["raw_output"])==r["parsed_output"]
        evaluate(k,"llm",int(r["repeat"]),r["parsed_output"])
    for k,r in lookup.items(): evaluate(k,"template",0,generate_template_structured(r["payload"]))
    score=pd.DataFrame(scores); llm=score[score.method=="llm"].copy(); template=score[score.method=="template"].copy()
    n=pd.DataFrame(numeric); rel=pd.DataFrame(relations); texts=pd.DataFrame(rendered)
    assert len(llm)==60 and len(template)==12 and template["factual_reliability_score"].eq(100).all()
    llm.to_csv(dest/"llm_automated_scores.csv",index=False); template.to_csv(dest/"template_automated_scores.csv",index=False)
    n.to_csv(dest/"numeric_claim_audit.csv",index=False); rel.to_csv(dest/"relational_claim_audit.csv",index=False)
    texts.to_csv(dest/"all_explanations.csv",index=False)
    # Preserve the flags that require interpretation, rather than silently
    # counting them as factual successes. Numeric unresolved claims receive
    # no grounding credit; relation flags are outside the determinate ratio.
    n[n.status!="supported"].to_csv(dest/"numeric_review_register.csv",index=False)
    rel[rel.status!="supported"].to_csv(dest/"relational_review_register.csv",index=False)
    pairs=pd.DataFrame([paired_summary(llm,template,m) for m in ("factual_reliability_score","flesch_reading_ease","word_count")]); pairs.to_csv(dest/"paired_explanation_statistics.csv",index=False)
    numeric_llm=n[n.method=="llm"]; relation_llm=rel[rel.method=="llm"]
    numeric_or_relation_error=llm.factual_error_count.gt(0)
    closest_error=~llm.runner_up_correct
    review=llm.unresolved_numeric_count.gt(0)|llm.relation_review_flag_count.gt(0)
    summary={"study":study,"scenarios":len(lookup),"calls":len(llm),"template_explanations":len(template),
        "raw_records_sha256":before["llm_call_records.jsonl"],"payloads_sha256":before["evidence_payloads.jsonl"],"verified_payload_hashes":len(records),
        "schema_validity":float(llm.schema_valid.mean()),"selected_action_accuracy":float(llm.selected_action_correct.mean()),"governance_f1":float(llm.governance_f1.mean()),"criterion_coverage":float(llm.criterion_coverage.mean()),
        "runner_up_accuracy":float(llm.runner_up_correct.mean()),"numeric_grounding_mean_response_ratio":float(llm.numeric_grounding_ratio.mean()),
        "numeric_claim_counts":{str(k):int(v) for k,v in numeric_llm.status.value_counts().items()},"relational_claim_counts":{str(k):int(v) for k,v in relation_llm.status.value_counts().items()},
        "relational_consistency_mean_response_ratio":float(llm.relational_consistency_ratio.mean()),"uncertainty_acknowledgement":float(llm.uncertainty_present.mean()),
        "mean_template_factual_reliability":float(template.factual_reliability_score.mean()),"mean_llm_factual_reliability":float(llm.factual_reliability_score.mean()),
        "calls_with_detected_numeric_or_relational_contradiction":int(numeric_or_relation_error.sum()),"calls_with_wrong_closest_alternative":int(closest_error.sum()),
        "calls_with_either_detected_contradiction_or_wrong_closest_alternative":int((numeric_or_relation_error|closest_error).sum()),"calls_with_review_flags":int(review.sum()),
        "calls_with_either_error_or_review_flag":int((numeric_or_relation_error|closest_error|review).sum()),
        "mean_template_flesch":float(template.flesch_reading_ease.mean()),"mean_llm_flesch":float(llm.flesch_reading_ease.mean()),
        "mean_template_word_count":float(template.word_count.mean()),"mean_llm_word_count":float(llm.word_count.mean()),
        "mean_jaccard":float(texts[texts.method=="llm"].groupby("scenario_key")["rendered_explanation"].apply(lambda s:pairwise_jaccard(s.tolist())).mean()),
        "mean_latency_seconds":float(np.mean([r["latency_seconds"] for r in records])),"p50_latency_seconds":float(np.median([r["latency_seconds"] for r in records])),"p95_latency_seconds":float(np.quantile([r["latency_seconds"] for r in records],.95)),
        "total_input_tokens":sum(int(r["input_tokens"]) for r in records),"total_output_tokens":sum(int(r["output_tokens"]) for r in records),"total_estimated_cost_usd":sum(float(r["estimated_cost_usd"]) for r in records)}
    if study=="r1":
        target=llm[(llm.scenario_key=="benchmark_derived:50")&(llm.repeat==1)].iloc[0]
        errors=relation_llm[(relation_llm.scenario_key=="benchmark_derived:50")&(relation_llm.repeat==1)&(relation_llm.status=="contradicted")]
        assert "safety:false_threshold_contrast:bypass" in set(errors.code)
        summary["reviewer_original_example"]={"scenario_key":"benchmark_derived:50","repeat":1,"rescored_factual_reliability":float(target.factual_reliability_score),"detected_errors":errors.code.tolist()}
    assert before=={p.name:sha256(p) for p in inputs},"Raw input files changed during audit."
    (dest/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2)); return summary


def main(studies=None):
    if studies is None:
        p=argparse.ArgumentParser(description=__doc__); p.add_argument("--study",choices=["r1","r2","both"],default="both"); a=p.parse_args(); studies=list(ARCHIVES) if a.study=="both" else [a.study]
    OUT.mkdir(parents=True,exist_ok=True)
    result=[audit_study(s) for s in studies]
    if len(result)==2: (OUT/"comparison_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__": main()
