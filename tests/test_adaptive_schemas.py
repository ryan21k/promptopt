"""Tests for adaptive optimization data models."""

import pytest
from pydantic import ValidationError

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    OptimizationEstimate,
    PromptAnalysis,
    PromptComplexity,
    RoutingAction,
    RoutingDecision,
    RoutingReason,
)


def test_default_configuration():
    config = AdaptiveConfig()

    assert config.allow_llm is False
    assert config.min_llm_prompt_tokens == 128
    assert config.expected_uses == 1
    assert config.expected_compression_ratio == 0.30
    assert config.min_expected_net_tokens_saved == 1


def test_custom_configuration():
    config = AdaptiveConfig(
        allow_llm=True,
        min_llm_prompt_tokens=256,
        expected_uses=10,
        expected_compression_ratio=0.40,
        max_estimated_overhead_tokens=1000,
        max_estimated_cost_usd=0.01,
    )

    assert config.allow_llm is True
    assert config.expected_uses == 10
    assert config.max_estimated_overhead_tokens == 1000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_llm_prompt_tokens": 0},
        {"expected_uses": 0},
        {"expected_uses": -1},
        {"expected_compression_ratio": 0},
        {"expected_compression_ratio": 1},
        {"expected_compression_ratio": 1.5},
        {"expected_compression_ratio": float("nan")},
        {"min_expected_net_tokens_saved": 0},
        {"max_estimated_overhead_tokens": -1},
        {"max_estimated_cost_usd": -0.01},
        {"allow_llm": "true"},
        {"unknown_parameter": True},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValidationError):
        AdaptiveConfig(**kwargs)


def test_configuration_is_immutable():
    config = AdaptiveConfig()

    with pytest.raises(ValidationError):
        config.allow_llm = True


def test_prompt_analysis():
    analysis = PromptAnalysis(
        token_count=100,
        character_count=400,
        word_count=80,
        line_count=3,
        constraint_count=4,
        has_sensitive_structure=True,
        complexity=PromptComplexity.MEDIUM,
    )

    assert analysis.token_count == 100
    assert analysis.constraint_count == 4
    assert analysis.complexity == PromptComplexity.MEDIUM


def test_invalid_prompt_analysis():
    with pytest.raises(ValidationError):
        PromptAnalysis(
            token_count=-1,
            character_count=10,
            word_count=5,
            line_count=1,
            constraint_count=0,
            has_sensitive_structure=False,
            complexity=PromptComplexity.LOW,
        )


def test_positive_net_savings():
    estimate = OptimizationEstimate(
        baseline_tokens=1000,
        estimated_candidate_tokens=600,
        estimated_overhead_tokens=200,
    )

    assert estimate.gross_tokens_saved_per_use == 400
    assert estimate.expected_gross_tokens_saved == 400
    assert estimate.expected_net_tokens_saved == 200


def test_negative_net_savings():
    estimate = OptimizationEstimate(
        baseline_tokens=82,
        estimated_candidate_tokens=43,
        estimated_overhead_tokens=603,
    )

    assert estimate.gross_tokens_saved_per_use == 39
    assert estimate.expected_net_tokens_saved == -564


def test_amortized_net_savings():
    estimate = OptimizationEstimate(
        baseline_tokens=82,
        estimated_candidate_tokens=43,
        estimated_overhead_tokens=603,
        expected_uses=16,
    )

    assert estimate.expected_gross_tokens_saved == 624
    assert estimate.expected_net_tokens_saved == 21


def test_zero_net_savings():
    estimate = OptimizationEstimate(
        baseline_tokens=100,
        estimated_candidate_tokens=80,
        estimated_overhead_tokens=20,
    )

    assert estimate.expected_net_tokens_saved == 0


def test_unknown_cost():
    estimate = OptimizationEstimate(
        baseline_tokens=100,
        estimated_candidate_tokens=50,
        estimated_overhead_tokens=25,
    )

    assert estimate.estimated_cost_usd is None


def test_invalid_candidate_size():
    with pytest.raises(ValidationError):
        OptimizationEstimate(
            baseline_tokens=100,
            estimated_candidate_tokens=120,
            estimated_overhead_tokens=20,
        )


def test_keep_local_decision():
    decision = RoutingDecision(
        action=RoutingAction.KEEP_LOCAL,
        reason=RoutingReason.LLM_DISABLED,
    )

    assert decision.should_call_llm is False
    assert decision.estimate is None


def test_try_llm_decision():
    estimate = OptimizationEstimate(
        baseline_tokens=1000,
        estimated_candidate_tokens=500,
        estimated_overhead_tokens=200,
    )

    decision = RoutingDecision(
        action=RoutingAction.TRY_LLM,
        reason=RoutingReason.EXPECTED_BENEFIT,
        estimate=estimate,
    )

    assert decision.should_call_llm is True
    assert decision.estimate.expected_net_tokens_saved == 300


def test_configuration_serialization():
    config = AdaptiveConfig()

    restored = AdaptiveConfig.model_validate_json(config.model_dump_json())

    assert restored == config
