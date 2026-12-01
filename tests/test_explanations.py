from __future__ import annotations

from pathlib import Path
import sys
import copy
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explanation_evaluation import (
    build_messages,
    estimate_cost_usd,
    expected_rejections,
    feasible_runner_up,
    generate_template_structured,
    governance_metrics,
    numeric_grounding,
    pairwise_jaccard,
    relational_consistency,
    flesch_reading_ease,
    sentence_count,
    relational_claim_audit,
    score_output,
    validate_structure,
)

from claim_grounding import numeric_claim_audit

RESULTS = ROOT / "results"


def load_first_payload():
    line = (RESULTS / "evidence_payloads.jsonl").read_text().splitlines()[0]
    return json.loads(line)["payload"]


def run_tests() -> pd.DataFrame:
    payload = load_first_payload()
    tests = []

    def check(name, fn):
        try:
            fn()
            tests.append({"test": name, "passed": True, "detail": ""})
        except Exception as exc:
            tests.append({"test": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    def template_valid():
        output = generate_template_structured(payload)
        valid, errors = validate_structure(output, payload)
        assert valid, errors
        score = score_output(output, payload, payload["scenario"]["scenario_key"], "template", 0)
        assert score.factual_reliability_score == 100.0

    def mismatch_detected():
        output = generate_template_structured(payload)
        output["selected_action"] = next(a for a in ("repair_wait", "bypass", "degraded_mode", "reschedule_only") if a != output["selected_action"])
        valid, errors = validate_structure(output, payload)
        assert not valid and "selected_action_mismatch" in errors

    def unsupported_number_detected():
        output = generate_template_structured(payload)
        output["summary"] += " The measured temperature was 9876.54 degrees."
        ratio, unsupported = numeric_grounding(output, payload)
        assert unsupported >= 1 and ratio < 1.0

    def unsupported_rejection_penalized():
        output = generate_template_structured(payload)
        output["governance_rejections"].append({"action": output["selected_action"], "reasons": ["safety_threshold_exceeded"]})
        precision, recall, f1 = governance_metrics(output, payload)
        assert precision < 1.0 and f1 < 1.0

    def runner_up_grounded():
        output = generate_template_structured(payload)
        expected = feasible_runner_up(payload)
        assert output["closest_feasible_alternative"]["action"] == expected["action"]

    def messages_include_schema():
        messages = build_messages(payload)
        assert len(messages) == 2 and "output_schema" in messages[1]["content"]

    def cost_nonnegative():
        assert estimate_cost_usd(1000, 250, 0.4, 1.6) > 0

    def consistency_bounds():
        score = pairwise_jaccard(["repair wait is selected", "repair wait was selected"])
        assert 0.0 <= score <= 1.0

    def frozen_selection_complete():
        df = pd.read_csv(RESULTS / "selected_scenarios.csv")
        assert len(df) == 12
        assert set(df["dataset"]) == {"synthetic", "benchmark_derived"}
        assert df["dataset"].value_counts().to_dict() == {
            "synthetic": 6,
            "benchmark_derived": 6,
        }

        # Under the corrected common-state recovery model, degraded mode is
        # not selected in any base scenario. The stratified explanation set
        # therefore covers the three actions actually selected by the corrected
        # model, with four cases for each action.
        assert df["selected_action"].value_counts().to_dict() == {
            "repair_wait": 4,
            "bypass": 4,
            "reschedule_only": 4,
        }
        assert "degraded_mode" not in set(df["selected_action"])
        assert df["payload_hash"].nunique() == 12

    def exact_rejections_available():
        expected = expected_rejections(payload)
        assert isinstance(expected, dict)

    def false_threshold_contrast_detected():
        output = generate_template_structured(payload)
        selected = output["selected_action"]
        feasible_other = next(
            row["action"] for row in payload["candidate_actions"]
            if row["feasible"] and row["action"] != selected
        )
        safety_item = next(item for item in output["tradeoffs"] if item["criterion"] == "safety")
        safety_item["statement"] += f" It complies with the safety threshold, unlike {feasible_other}."
        ratio, errors = relational_consistency(output, payload)
        assert ratio < 1.0
        assert any("false_threshold_contrast" in error for error in errors)

    def decimal_points_not_counted_as_sentences():
        assert sentence_count("The value is 1.23. This is the next sentence.") == 2
        assert sentence_count("The score is 0.08. Another value is 628.497.") == 2
        assert sentence_count("One sentence contains 1.2 and 3.4 and 0.005.") == 1

    def real_payload():
        return next(r["payload"] for r in map(json.loads,(RESULTS/"evidence_payloads.jsonl").read_text().splitlines()) if r["scenario_key"]=="synthetic:28")

    def claims(statement, criterion="delay", field="tradeoff"):
        p=real_payload(); o=generate_template_structured(p)
        o["summary"]="The selected action is explained."
        o["tradeoffs"]=[]
        o["closest_feasible_alternative"]=None
        if field=="tradeoff": o["tradeoffs"]=[{"criterion":criterion,"statement":statement}]
        elif field=="summary": o["summary"]=statement
        elif field=="closest": o["closest_feasible_alternative"]={"action":"reschedule_only","comparison":statement}
        return numeric_claim_audit(o,p)

    def action_swap_detected():
        c=claims("Bypass has tardiness 331.828.")
        assert len(c)==1 and c[0]["action"]=="bypass" and c[0]["metric"]=="tardiness" and c[0]["status"]=="contradicted",c
        assert claims("Reschedule-only has tardiness 277.828.")[0]["status"]=="contradicted"

    def metric_swap_detected():
        assert claims("Bypass has tardiness 2336.4658.")[0]["status"]=="contradicted"
        assert claims("Bypass has a max quality risk of 0.4664.","quality")[0]["status"]=="contradicted"

    def correctly_bound_multi_action_claims():
        c=claims("Bypass has tardiness 277.828, while reschedule_only has tardiness 331.828.")
        assert [x["status"] for x in c]==["supported","supported"],c
        assert [x["action"] for x in c]==["bypass","reschedule_only"],c
        c=claims("Bypass has tardiness 277.828, while reschedule_only has tardiness 277.828.")
        assert [x["status"] for x in c]==["supported","contradicted"],c

    def threshold_not_action_value():
        assert claims("Bypass has a max safety risk of 0.08.","safety")[0]["status"]=="contradicted"
        c=claims("Bypass has safety risk (0.0213) below the threshold (0.08).","safety")
        assert [x["status"] for x in c]==["supported","supported"],c
        assert [x["metric"] for x in c]==["max_safety_risk","safety_threshold"],c

    def closest_alternative_binding():
        c=claims("Reschedule_only has higher delay (331.828 vs 277.828).",field="closest")
        assert [x["status"] for x in c]==["supported","supported"],c
        c=claims("Reschedule_only has higher delay (277.828 vs 331.828).",field="closest")
        assert [x["status"] for x in c]==["contradicted","contradicted"],c

    def unknown_quantity_not_credited():
        c=claims("Bypass has tardiness 277.828 and measured temperature 277.828.")
        assert [x["status"] for x in c]==["supported","unresolved"],c
        assert claims("Bypass has a temperature of 277.828.")[0]["status"]=="unresolved"

    def zero_not_nonzero():
        assert claims("Bypass has zero safety risk.","safety")[0]["status"]=="contradicted"

    def original_review_example_detected():
        archive=RESULTS/"original_llm_study_r1"
        p=next(r["payload"] for r in map(json.loads,(archive/"evidence_payloads.jsonl").read_text().splitlines()) if r["scenario_key"]=="benchmark_derived:50")
        o=next(r["parsed_output"] for r in map(json.loads,(archive/"llm_call_records.jsonl").read_text().splitlines()) if r["scenario_key"]=="benchmark_derived:50" and r["repeat"]==1)
        r=relational_claim_audit(o,p)
        assert any(c["code"]=="safety:false_threshold_contrast:bypass" and c["status"]=="contradicted" for c in r),r
        assert score_output(o,p,"benchmark_derived:50","llm",1).factual_reliability_score<100

    for name, fn in [
        ("template_strict_validation_and_full_score", template_valid),
        ("selected_action_mismatch_detected", mismatch_detected),
        ("unsupported_numeric_claim_detected", unsupported_number_detected),
        ("unsupported_governance_rejection_penalized", unsupported_rejection_penalized),
        ("runner_up_is_evidence_grounded", runner_up_grounded),
        ("messages_embed_strict_schema", messages_include_schema),
        ("cost_calculation_positive", cost_nonnegative),
        ("consistency_metric_bounded", consistency_bounds),
        ("stratified_selection_complete", frozen_selection_complete),
        ("rejection_evidence_extractable", exact_rejections_available),
        ("false_threshold_contrast_detected", false_threshold_contrast_detected),
        ("decimal_points_not_sentence_boundaries", decimal_points_not_counted_as_sentences),
        ("action_value_swap_detected", action_swap_detected),
        ("metric_value_swap_detected", metric_swap_detected),
        ("multi_action_binding_positive_and_negative", correctly_bound_multi_action_claims),
        ("threshold_and_action_value_distinguished", threshold_not_action_value),
        ("closest_alternative_values_bound_to_correct_actions", closest_alternative_binding),
        ("unknown_quantities_not_credited", unknown_quantity_not_credited),
        ("zero_does_not_match_nonzero_risk", zero_not_nonzero),
        ("original_reviewer_example_detected", original_review_example_detected),
    ]:
        check(name, fn)

    result = pd.DataFrame(tests)
    result.to_csv(RESULTS / "explanation_test_report.csv", index=False)
    if not result["passed"].all():
        raise AssertionError(result.loc[~result["passed"]].to_dict("records"))
    return result


def test_regression_suite():
    result = run_tests()
    assert bool(result["passed"].all())


if __name__ == "__main__":
    print(run_tests().to_string(index=False))
