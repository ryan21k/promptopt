"""Regression checks for the offline adaptive benchmark."""

import json

import pytest

from benchmarks.adaptive_benchmark import STRATEGIES, run_benchmark
from benchmarks.adaptive_dataset import build_dataset


@pytest.fixture(scope="module")
def report():
    return run_benchmark()


def test_dataset_integrity():
    cases = build_dataset()
    assert len(cases) == 40
    assert len({case.case_id for case in cases}) == len(cases)
    assert any(not case.candidate_is_safe for case in cases)
    assert any(case.config.expected_uses == 1 for case in cases)
    assert any(case.config.min_llm_prompt_tokens == 128 for case in cases)


def test_expected_decisions(report):
    assert report["route_matches"] == report["scenario_count"]
    assert report["selection_matches"] == report["scenario_count"]
    assert all(row["route_matches_expectation"] for row in report["cases"])
    assert all(row["selection_matches_expectation"] for row in report["cases"])


def test_no_known_unsafe_scripted_candidate_selected(report):
    assert report["summary"]["adaptive"]["unsafe_scripted_candidates_selected"] == 0


def test_call_accounting(report):
    expected = (
        report["summary"]["always_llm_mock"]["mock_calls"]
        - report["summary"]["adaptive"]["mock_calls"]
    )
    assert expected == report["mock_calls_avoided_vs_always_llm"] > 0
    for row in report["cases"]:
        values = row["strategies"]["adaptive"]
        assert values["mock_calls"] <= 1
        assert values["mock_calls"] == int(row["adaptive_explanation"]["llm_attempted"])
        assert row["strategies"]["deterministic"]["mock_calls"] == 0


def test_paired_net_totals(report):
    paired = [
        row
        for row in report["cases"]
        if all(
            row["strategies"][name]["projected_net_tokens_saved"] is not None
            for name in STRATEGIES
        )
    ]
    assert 0 < len(paired) < report["scenario_count"]
    assert len(paired) == report["paired_known_net"]["scenario_count"]
    for name in STRATEGIES:
        assert report["paired_known_net"]["projected_net_tokens_saved"][name] == sum(
            row["strategies"][name]["projected_net_tokens_saved"] for row in paired
        )


def test_net_formula_and_unknown_usage(report):
    for row in report["cases"]:
        for values in row["strategies"].values():
            overhead = values["optimization_overhead_tokens"]
            expected = (
                None
                if overhead is None
                else values["gross_tokens_saved_per_use"] * values["expected_uses"]
                - overhead
            )
            assert values["projected_net_tokens_saved"] == expected
            assert values["selected_tokens"] <= values["original_tokens"]


def test_serialization_and_offline_mode(report):
    assert report["mode"] == "offline_scripted_mock"
    json.dumps(report, allow_nan=False)
    assert report["summary"]["adaptive"]["unknown_net_scenarios"] > 0


def test_invalid_dataset():
    with pytest.raises(ValueError):
        run_benchmark([])
    case = build_dataset()[0]
    with pytest.raises(ValueError):
        run_benchmark([case, case])
