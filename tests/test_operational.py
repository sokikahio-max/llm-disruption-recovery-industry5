"""Automated simulator, comparator, and explanation-ablation regression tests."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_instances import create_benchmark_scenario, load_orlibrary_instance
from explanation_ablation import (
    ablation_records,
    build_evidence_payload,
    generate_template_explanation,
    validate_llm_explanation,
)
from recovery_simulation import (
    DISPATCH_RULES,
    ACTION_RESCHEDULE,
    create_scenario,
    evaluate_actions,
    run_unit_tests,
    simulate_action,
    validate_schedule,
)


def run_wp3_tests(jobshop_path: str | Path) -> pd.DataFrame:
    base = run_unit_tests().copy()
    base["suite"] = "simulation core"
    rows: List[Tuple[str, bool, str, str]] = []

    def record(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            rows.append((name, True, "", "integration"))
        except Exception as exc:  # pragma: no cover
            rows.append((name, False, f"{type(exc).__name__}: {exc}", "integration"))

    def test_benchmark_parser() -> None:
        ft06 = load_orlibrary_instance(jobshop_path, "ft06")
        la01 = load_orlibrary_instance(jobshop_path, "la01")
        assert (ft06.n_jobs, ft06.n_machines, ft06.operation_count) == (6, 6, 36)
        assert (la01.n_jobs, la01.n_machines, la01.operation_count) == (10, 5, 50)

    def test_benchmark_scenario_valid() -> None:
        instance = load_orlibrary_instance(jobshop_path, "ft06")
        scenario = create_benchmark_scenario(instance, 60001, 1)
        for rule in DISPATCH_RULES:
            result = simulate_action(scenario, ACTION_RESCHEDULE, rule)
            assert result.completed
            assert not validate_schedule(scenario, result), validate_schedule(scenario, result)

    def test_dispatch_rules_are_deterministic() -> None:
        scenario = create_scenario(99, scenario_id=99, n_jobs=12)
        for rule in DISPATCH_RULES:
            a = simulate_action(scenario, ACTION_RESCHEDULE, rule)
            b = simulate_action(scenario, ACTION_RESCHEDULE, rule)
            assert a.to_record() == b.to_record()

    def test_ablation_operational_identity() -> None:
        scenario = create_scenario(101, scenario_id=101, n_jobs=12)
        decision = evaluate_actions(
            scenario,
            weights={"delay": 0.4, "energy": 0.2, "quality": 0.2, "safety": 0.2},
        )
        records = ablation_records(scenario, decision)
        keys = ("selected_action", "tardiness", "energy_proxy", "quality_exposure_proxy", "safety_exposure_proxy")
        assert all(tuple(record[key] for key in keys) == tuple(records[0][key] for key in keys) for record in records)

    def test_template_grounding() -> None:
        scenario = create_scenario(102, scenario_id=102, n_jobs=12)
        decision = evaluate_actions(
            scenario,
            weights={"delay": 0.4, "energy": 0.2, "quality": 0.2, "safety": 0.2},
        )
        payload = build_evidence_payload(scenario, decision)
        text = generate_template_explanation(payload)
        assert decision.selected_action in text
        assert "normalized experimental proxies" in text

    def test_llm_validator() -> None:
        scenario = create_scenario(103, scenario_id=103, n_jobs=12)
        decision = evaluate_actions(
            scenario,
            weights={"delay": 0.4, "energy": 0.2, "quality": 0.2, "safety": 0.2},
        )
        payload = build_evidence_payload(scenario, decision)
        valid_output = {
            "selected_action": decision.selected_action,
            "summary": "The deterministic governance module selected the stated action.",
            "tradeoffs": [],
            "governance_rejections": [],
            "uncertainty_and_limits": "The evidence comes from simulation and normalized proxies.",
        }
        valid, errors = validate_llm_explanation(valid_output, payload)
        assert valid, errors
        invalid_output = dict(valid_output)
        invalid_output["selected_action"] = "not_the_selected_action"
        valid, errors = validate_llm_explanation(invalid_output, payload)
        assert not valid and "selected_action_mismatch" in errors

    def test_all_incomplete_withholds_recommendation() -> None:
        # Inject incompletion at the simulator/selector interface. This checks
        # the exceptional control path even when normal scenarios complete.
        from dataclasses import replace
        from unittest.mock import patch
        from recovery_simulation import CANDIDATE_ACTIONS
        scenario = create_scenario(104, scenario_id=104, n_jobs=10)
        valid = simulate_action(scenario, ACTION_RESCHEDULE)
        assert valid.completed
        def incomplete(scenario, action, dispatch_rule):
            return replace(valid, policy=action, completed=False)
        with patch("recovery_simulation.simulate_action", side_effect=incomplete) as mocked:
            decision = evaluate_actions(scenario, {"delay": .4, "energy": .2, "quality": .2, "safety": .2})
        assert mocked.call_count == len(CANDIDATE_ACTIONS)
        assert len(decision.action_results) == len(CANDIDATE_ACTIONS)
        assert not decision.action_table["completed"].any()
        assert not decision.action_table["feasible"].any()
        assert not decision.action_table["selected"].any()
        assert decision.selected_action is None
        assert decision.selected_result is None
        assert decision.escalation_required

    for name, fn in (
        ("OR-Library parser dimensions", test_benchmark_parser),
        ("benchmark dispatch schedules valid", test_benchmark_scenario_valid),
        ("dispatch rules deterministic", test_dispatch_rules_are_deterministic),
        ("ablation operational identity", test_ablation_operational_identity),
        ("template explanation grounding", test_template_grounding),
        ("LLM output validator", test_llm_validator),
        ("all incomplete simulations withhold recommendation", test_all_incomplete_withholds_recommendation),
    ):
        record(name, fn)

    integration = pd.DataFrame(rows, columns=["test", "passed", "details", "suite"])
    return pd.concat([base[["test", "passed", "details", "suite"]], integration], ignore_index=True)


def test_regression_suite():
    result = run_wp3_tests(ROOT / "data" / "jobshop1.txt")
    result.to_csv(ROOT / "results" / "operational_test_report.csv", index=False)
    assert bool(result["passed"].all()), result.loc[~result["passed"]].to_dict("records")


if __name__ == "__main__":
    result = run_wp3_tests(ROOT / "data" / "jobshop1.txt")
    print(result.to_string(index=False))
    raise SystemExit(0 if bool(result["passed"].all()) else 1)
