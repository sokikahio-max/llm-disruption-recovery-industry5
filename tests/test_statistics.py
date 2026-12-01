"""Automated validation tests for the statistical and sensitivity analyses."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, List, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from statistical_analysis import (
    ACTION_ORDER,
    BASE_QUALITY_THRESHOLD,
    BASE_SAFETY_THRESHOLD,
    BASE_WEIGHTS,
    PROXY_FACTORS,
    RESULTS_DIR,
    WEIGHT_PROFILES,
    load_action_cube,
    paired_statistical_analysis,
    proxy_coefficient_sensitivity,
    select_actions,
    threshold_sensitivity,
    weight_profile_sensitivity,
)


def _pairing_complete() -> None:
    df = pd.read_csv(RESULTS_DIR / "combined_policy_results.csv")
    counts = df.groupby(["dataset", "scenario_id"])["policy"].nunique()
    assert bool((counts == 7).all()), "Every scenario must contain all seven policies."


def _base_selection_reproduces_wp3() -> None:
    cube = load_action_cube()
    selected, escalation, _ = select_actions(cube)
    assert np.all(selected >= 0), "Base configuration should release a feasible action for every scenario."
    names = np.array(ACTION_ORDER, dtype=object)[selected]
    assert np.array_equal(names, cube.original_selected), "Base selector must reproduce the operational selection exactly."
    assert not bool(escalation.any()), "Base configuration should not require escalation."


def _weight_profiles_valid() -> None:
    for name, weights in WEIGHT_PROFILES.items():
        assert all(value >= 0 for value in weights.values()), name
        assert abs(sum(weights.values()) - 1.0) < 1e-12, name


def _base_threshold_grid_reproduces_selection() -> None:
    cube = load_action_cube()
    base, _, _ = select_actions(cube)
    long_df, _ = threshold_sensitivity(cube)
    subset = long_df[
        np.isclose(long_df["quality_threshold"], BASE_QUALITY_THRESHOLD)
        & np.isclose(long_df["safety_threshold"], BASE_SAFETY_THRESHOLD)
    ].sort_values(["dataset", "scenario_id"])
    expected = np.array(ACTION_ORDER, dtype=object)[base]
    assert np.array_equal(subset["selected_action"].to_numpy(), expected)


def _proxy_perturbation_is_action_specific_and_reproducible() -> None:
    cube = load_action_cube()
    long_a, summary_a = proxy_coefficient_sensitivity(cube, n_samples=4, seed=123)
    long_b, summary_b = proxy_coefficient_sensitivity(cube, n_samples=4, seed=123)
    pd.testing.assert_frame_equal(long_a, long_b)
    pd.testing.assert_frame_equal(summary_a, summary_b)
    required = {
        "bypass_energy_factor", "bypass_quality_factor", "bypass_safety_factor",
        "degraded_energy_factor", "degraded_quality_factor", "degraded_safety_factor",
        "reschedule_energy_factor", "reschedule_quality_factor", "reschedule_safety_factor",
    }
    assert required.issubset(long_a.columns)
    first = long_a[long_a["proxy_sample"] == 0].iloc[0]
    values = [float(first[col]) for col in sorted(required)]
    assert len(set(round(v, 8) for v in values)) > 3, "Action-specific factors should vary independently."


def _selected_actions_respect_base_governance() -> None:
    cube = load_action_cube()
    selected, escalation, _ = select_actions(cube)
    assert not bool(escalation.any())
    index = np.arange(cube.n_scenarios)
    assert np.all(cube.max_quality_risk[index, selected] <= BASE_QUALITY_THRESHOLD + 1e-12)
    assert np.all(cube.max_safety_risk[index, selected] <= BASE_SAFETY_THRESHOLD + 1e-12)


def _paired_statistics_have_expected_pairs() -> None:
    df = pd.read_csv(RESULTS_DIR / "combined_policy_results.csv")
    stats_df = paired_statistical_analysis(df, seed=12345)
    expected = {"synthetic": 100, "benchmark_derived": 60}
    for dataset, n in expected.items():
        subset = stats_df[stats_df["dataset"] == dataset]
        assert bool((subset["n_pairs"] == n).all())
        assert bool(subset["wilcoxon_p_fdr_bh"].between(0, 1).all())


def run_tests() -> pd.DataFrame:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("paired policy rows are complete", _pairing_complete),
        ("base selector reproduces archived selection", _base_selection_reproduces_wp3),
        ("weight profiles are valid", _weight_profiles_valid),
        ("base threshold grid reproduces selection", _base_threshold_grid_reproduces_selection),
        ("proxy perturbations are action-specific and reproducible", _proxy_perturbation_is_action_specific_and_reproducible),
        ("base selections respect governance", _selected_actions_respect_base_governance),
        ("paired statistics use all paired scenarios", _paired_statistics_have_expected_pairs),
    ]
    rows = []
    for name, test in tests:
        try:
            test()
            rows.append({"test": name, "passed": True, "detail": "ok"})
        except Exception as exc:
            rows.append({"test": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def test_regression_suite():
    result = run_tests()
    assert bool(result["passed"].all())


if __name__ == "__main__":
    result = run_tests()
    result.to_csv(RESULTS_DIR / "statistical_test_report.csv", index=False)
    print(result.to_string(index=False))
    if not bool(result["passed"].all()):
        raise SystemExit(1)
