"""Tests for adaptive optimization strategy selection."""

import pytest

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    OptimizationEstimate,
    PromptAnalysis,
    PromptComplexity,
    RoutingAction,
    RoutingReason,
)
from promptopt.analyzer import PromptAnalyzer
from promptopt.benefit_estimator import (
    OptimizationBenefitEstimator,
)
from promptopt.strategy_selector import StrategySelector


@pytest.fixture
def analysis():
    return PromptAnalysis(
        token_count=1000,
        character_count=4000,
        word_count=750,
        line_count=1,
        constraint_count=2,
        has_sensitive_structure=False,
        complexity=PromptComplexity.HIGH,
    )


@pytest.fixture
def estimate():
    return OptimizationEstimate(
        baseline_tokens=1000,
        estimated_candidate_tokens=700,
        estimated_overhead_tokens=2000,
        expected_uses=10,
        estimated_cost_usd=0.002,
    )


def make_selector(**kwargs):
    settings = {
        "allow_llm": True,
        "expected_uses": 10,
        **kwargs,
    }

    return StrategySelector(config=AdaptiveConfig(**settings))


def test_llm_disabled(analysis, estimate):
    selector = StrategySelector()

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.action == RoutingAction.KEEP_LOCAL
    assert result.reason == RoutingReason.LLM_DISABLED
    assert not result.should_call_llm


def test_provider_unavailable(analysis, estimate):
    selector = make_selector()

    result = selector.select(
        analysis,
        estimate,
    )

    assert result.reason == RoutingReason.PROVIDER_UNAVAILABLE


def test_prompt_too_short(analysis, estimate):
    selector = make_selector(
        min_llm_prompt_tokens=2000,
    )

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.reason == RoutingReason.PROMPT_TOO_SHORT


def test_sensitive_structure(analysis, estimate):
    selector = make_selector()

    structured_analysis = analysis.model_copy(update={"has_sensitive_structure": True})

    result = selector.select(
        structured_analysis,
        estimate,
        provider_available=True,
    )

    assert result.reason == RoutingReason.SENSITIVE_STRUCTURE


def test_missing_estimate(analysis):
    selector = make_selector()

    result = selector.select(
        analysis,
        provider_available=True,
    )

    assert result.reason == RoutingReason.ESTIMATE_UNAVAILABLE


@pytest.mark.parametrize(
    "update",
    [
        {"baseline_tokens": 2000},
        {"expected_uses": 5},
    ],
)
def test_estimate_mismatch(
    analysis,
    estimate,
    update,
):
    selector = make_selector()

    invalid_estimate = estimate.model_copy(update=update)

    result = selector.select(
        analysis,
        invalid_estimate,
        provider_available=True,
    )

    assert result.reason == RoutingReason.ESTIMATE_MISMATCH


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        (
            1999,
            RoutingReason.TOKEN_BUDGET_EXCEEDED,
        ),
        (
            2000,
            RoutingReason.EXPECTED_BENEFIT,
        ),
        (
            0,
            RoutingReason.TOKEN_BUDGET_EXCEEDED,
        ),
    ],
)
def test_token_budget(
    analysis,
    estimate,
    budget,
    expected,
):
    selector = make_selector(
        max_estimated_overhead_tokens=budget,
    )

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.reason == expected


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        (
            0.001,
            RoutingReason.COST_BUDGET_EXCEEDED,
        ),
        (
            0.002,
            RoutingReason.EXPECTED_BENEFIT,
        ),
        (
            0.0,
            RoutingReason.COST_BUDGET_EXCEEDED,
        ),
    ],
)
def test_cost_budget(
    analysis,
    estimate,
    budget,
    expected,
):
    selector = make_selector(
        max_estimated_cost_usd=budget,
    )

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.reason == expected


def test_unknown_cost_with_budget(
    analysis,
    estimate,
):
    selector = make_selector(
        max_estimated_cost_usd=0.01,
    )

    unknown_cost_estimate = estimate.model_copy(update={"estimated_cost_usd": None})

    result = selector.select(
        analysis,
        unknown_cost_estimate,
        provider_available=True,
    )

    assert result.reason == RoutingReason.UNKNOWN_COST
    assert not result.should_call_llm


def test_unknown_cost_without_budget(
    analysis,
    estimate,
):
    selector = make_selector()

    unknown_cost_estimate = estimate.model_copy(update={"estimated_cost_usd": None})

    result = selector.select(
        analysis,
        unknown_cost_estimate,
        provider_available=True,
    )

    assert result.should_call_llm


@pytest.mark.parametrize(
    "overhead",
    [3000, 3001],
)
def test_insufficient_net_savings(
    analysis,
    estimate,
    overhead,
):
    selector = make_selector()

    updated_estimate = estimate.model_copy(
        update={"estimated_overhead_tokens": overhead}
    )

    result = selector.select(
        analysis,
        updated_estimate,
        provider_available=True,
    )

    assert result.reason == RoutingReason.NO_EXPECTED_BENEFIT


@pytest.mark.parametrize(
    ("minimum", "expected"),
    [
        (
            1000,
            RoutingReason.EXPECTED_BENEFIT,
        ),
        (
            1001,
            RoutingReason.NO_EXPECTED_BENEFIT,
        ),
    ],
)
def test_minimum_net_savings(
    analysis,
    estimate,
    minimum,
    expected,
):
    selector = make_selector(
        min_expected_net_tokens_saved=minimum,
    )

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.reason == expected


def test_beneficial_candidate(analysis, estimate):
    selector = make_selector()

    result = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert result.action == RoutingAction.TRY_LLM
    assert result.reason == RoutingReason.EXPECTED_BENEFIT
    assert result.should_call_llm
    assert result.estimate == estimate


@pytest.mark.parametrize(
    ("expected_uses", "expected_reason"),
    [
        (
            1,
            RoutingReason.NO_EXPECTED_BENEFIT,
        ),
        (
            100,
            RoutingReason.EXPECTED_BENEFIT,
        ),
    ],
)
def test_analyzer_estimator_integration(
    expected_uses,
    expected_reason,
):
    config = AdaptiveConfig(
        allow_llm=True,
        expected_uses=expected_uses,
    )

    analyzer = PromptAnalyzer()

    estimator = OptimizationBenefitEstimator(
        config=config,
        tokenizer=analyzer.tokenizer,
    )

    selector = StrategySelector(config=config)

    prompt = "Explain binary search. " * 500

    analysis = analyzer.analyze(prompt)
    estimate = estimator.estimate(prompt)

    decision = selector.select(
        analysis,
        estimate,
        provider_available=True,
    )

    assert decision.reason == expected_reason
