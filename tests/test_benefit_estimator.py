"""Tests for adaptive optimization benefit estimation."""

import json

import pytest
from pydantic import ValidationError

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    TokenPricing,
)
from promptopt.benefit_estimator import (
    OptimizationBenefitEstimator,
)
from promptopt.prompts import OPTIMIZATION_SYSTEM_PROMPT
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)


class WordCountTokenizer(BaseTokenizer):
    """Controlled tokenizer for deterministic estimation tests."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def make_prompt(token_count: int) -> str:
    return " ".join(["word"] * token_count)


@pytest.fixture
def estimator():
    return OptimizationBenefitEstimator(tokenizer=WordCountTokenizer())


def test_default_dependencies():
    estimator = OptimizationBenefitEstimator()

    assert isinstance(
        estimator.tokenizer,
        TiktokenTokenizer,
    )

    assert isinstance(
        estimator.config,
        AdaptiveConfig,
    )

    assert estimator.pricing is None


@pytest.mark.parametrize(
    ("baseline", "candidate"),
    [
        (0, 0),
        (1, 1),
        (2, 2),
        (10, 7),
        (101, 71),
        (1000, 700),
    ],
)
def test_estimated_candidate_tokens(
    estimator,
    baseline,
    candidate,
):
    estimate = estimator.estimate(make_prompt(baseline))

    assert estimate.baseline_tokens == baseline
    assert estimate.estimated_candidate_tokens == candidate


def test_estimated_overhead(estimator):
    estimate = estimator.estimate(make_prompt(1000))

    system_tokens = len(OPTIMIZATION_SYSTEM_PROMPT.split())

    envelope_tokens = len(json.dumps({"optimized_prompt": ""}).split())

    expected_overhead = 1000 + system_tokens + 64 + 700 + envelope_tokens + 16

    assert estimate.estimated_overhead_tokens == expected_overhead


def test_unknown_cost(estimator):
    estimate = estimator.estimate(make_prompt(1000))

    assert estimate.estimated_cost_usd is None


def test_cost_estimation():
    pricing = TokenPricing(
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )

    estimator = OptimizationBenefitEstimator(
        tokenizer=WordCountTokenizer(),
        pricing=pricing,
    )

    estimate = estimator.estimate(make_prompt(1000))

    input_tokens = 1000 + len(OPTIMIZATION_SYSTEM_PROMPT.split()) + 64

    output_tokens = 700 + len(json.dumps({"optimized_prompt": ""}).split()) + 16

    expected_cost = (input_tokens * 1.0 + output_tokens * 2.0) / 1_000_000

    assert estimate.estimated_cost_usd == pytest.approx(expected_cost)


def test_zero_pricing():
    estimator = OptimizationBenefitEstimator(
        tokenizer=WordCountTokenizer(),
        pricing=TokenPricing(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
        ),
    )

    estimate = estimator.estimate(make_prompt(1000))

    assert estimate.estimated_cost_usd == 0.0
    assert estimate.estimated_overhead_tokens > 0


@pytest.mark.parametrize(
    ("input_price", "output_price"),
    [
        (-1.0, 0.0),
        (0.0, -1.0),
        (float("nan"), 1.0),
        (1.0, float("inf")),
    ],
)
def test_invalid_pricing(
    input_price,
    output_price,
):
    with pytest.raises(ValidationError):
        TokenPricing(
            input_cost_per_million=input_price,
            output_cost_per_million=output_price,
        )


def test_custom_compression_ratio():
    estimator = OptimizationBenefitEstimator(
        tokenizer=WordCountTokenizer(),
        config=AdaptiveConfig(
            expected_compression_ratio=0.50,
        ),
    )

    estimate = estimator.estimate(make_prompt(1000))

    assert estimate.estimated_candidate_tokens == 500


def test_single_use_cannot_break_even(estimator):
    estimate = estimator.estimate(make_prompt(1000))

    assert estimate.expected_uses == 1
    assert estimate.expected_net_tokens_saved < 0


def test_multiple_uses_can_break_even():
    estimator = OptimizationBenefitEstimator(
        tokenizer=WordCountTokenizer(),
        config=AdaptiveConfig(
            expected_uses=100,
        ),
    )

    estimate = estimator.estimate(make_prompt(1000))

    assert estimate.expected_uses == 100
    assert estimate.expected_gross_tokens_saved == 30000
    assert estimate.expected_net_tokens_saved > 0


def test_deterministic_and_non_mutating(estimator):
    prompt = "Explain binary search."

    first = estimator.estimate(prompt)
    second = estimator.estimate(prompt)

    assert first == second
    assert prompt == "Explain binary search."
