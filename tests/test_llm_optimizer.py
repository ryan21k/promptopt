"""Tests for the LLM-powered optimization engine."""

import pytest
from pydantic import ValidationError

from promptopt import (
    BaseOptimizer,
    DeterministicOptimizer,
    LLMOptimizationOutput,
    LLMOptimizer,
    LLMUsage,
)
from promptopt.prompts import OPTIMIZATION_SYSTEM_PROMPT
from promptopt.providers import (
    MockLLMProvider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)

ORIGINAL_PROMPT = "Could you please explain binary search."
OPTIMIZED_PROMPT = "Explain binary search."

VALID_RESPONSE = '{"optimized_prompt": "Explain binary search."}'


@pytest.fixture
def usage():
    return LLMUsage(
        input_tokens=450,
        output_tokens=12,
        cost_usd=0.0001,
    )


@pytest.fixture
def provider(usage):
    return MockLLMProvider(
        response_content=VALID_RESPONSE,
        usage=usage,
    )


@pytest.fixture
def optimizer(provider):
    return LLMOptimizer(provider=provider)


# Successful optimization tests


def test_successful_optimization(optimizer):
    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.original_prompt == ORIGINAL_PROMPT
    assert result.optimized_prompt == OPTIMIZED_PROMPT
    assert result.was_optimized
    assert result.strategy == "llm"
    assert result.fallback_reason is None
    assert result.transformations == ["llm_rewrite"]
    assert result.latency_ms >= 0


def test_optimizer_inheritance(optimizer):
    assert isinstance(optimizer, BaseOptimizer)


def test_provider_metadata(optimizer):
    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.provider == "mock"
    assert result.model == "mock-model"


def test_system_prompt(optimizer, provider):
    optimizer.optimize(ORIGINAL_PROMPT)

    assert provider.last_system_prompt == (OPTIMIZATION_SYSTEM_PROMPT)
    assert provider.last_user_prompt == ORIGINAL_PROMPT
    assert provider.call_count == 1


def test_custom_system_prompt(provider):
    optimizer = LLMOptimizer(
        provider=provider,
        system_prompt="Custom optimization instructions.",
    )

    optimizer.optimize(ORIGINAL_PROMPT)

    assert provider.last_system_prompt == ("Custom optimization instructions.")


# Usage accounting tests


def test_gross_token_savings(optimizer):
    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.metrics.original_tokens == 7
    assert result.metrics.optimized_tokens == 4
    assert result.gross_tokens_saved == 3
    assert result.metrics.reduction_percentage == 42.86


def test_net_token_savings(optimizer):
    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.optimization_overhead_tokens == 462
    assert result.net_tokens_saved == -459
    assert result.net_reduction_percentage == -6557.14


def test_optimization_cost(optimizer):
    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.optimization_cost_usd == pytest.approx(0.0001)


def test_deterministic_accounting():
    optimizer = DeterministicOptimizer()

    result = optimizer.optimize(ORIGINAL_PROMPT)

    assert result.gross_tokens_saved == 3
    assert result.optimization_overhead_tokens == 0
    assert result.net_tokens_saved == 3
    assert result.net_reduction_percentage == 42.86
    assert result.optimization_cost_usd == 0.0


def test_unknown_usage():
    provider = MockLLMProvider(response_content=VALID_RESPONSE)

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.was_optimized
    assert result.optimization_overhead_tokens is None
    assert result.net_tokens_saved is None
    assert result.net_reduction_percentage is None
    assert result.optimization_cost_usd is None


# Empty prompt tests


@pytest.mark.parametrize("prompt", ["", " ", "\n\t"])
def test_empty_prompt(optimizer, provider, prompt):
    result = optimizer.optimize(prompt)

    assert result.optimized_prompt == prompt
    assert result.fallback_reason == "empty_prompt"
    assert provider.call_count == 0
    assert result.optimization_overhead_tokens == 0
    assert result.net_tokens_saved == 0
    assert result.optimization_cost_usd == 0.0
    assert not result.was_optimized


# Structured output validation


@pytest.mark.parametrize(
    "content",
    [
        "Invalid JSON",
        '{"answer": "Explain binary search."}',
        '{"optimized_prompt": 123}',
        '{"optimized_prompt": "Test", "extra": true}',
        "[]",
    ],
)
def test_invalid_structured_output(content):
    with pytest.raises(ValidationError):
        LLMOptimizationOutput.model_validate_json(content)


@pytest.mark.parametrize(
    "content",
    [
        "Invalid JSON",
        '{"answer": "Test"}',
        '{"optimized_prompt": 123}',
    ],
)
def test_invalid_response(content, usage):
    provider = MockLLMProvider(
        response_content=content,
        usage=usage,
    )

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.optimized_prompt == ORIGINAL_PROMPT
    assert result.fallback_reason == "invalid_response"
    assert result.optimization_overhead_tokens == 462
    assert result.net_tokens_saved == -462
    assert not result.was_optimized


# Candidate rejection tests


@pytest.mark.parametrize(
    "content",
    [
        '{"optimized_prompt": ""}',
        '{"optimized_prompt": "   "}',
    ],
)
def test_empty_candidate(content):
    provider = MockLLMProvider(response_content=content)

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.fallback_reason == "empty_candidate"
    assert result.optimized_prompt == ORIGINAL_PROMPT


@pytest.mark.parametrize(
    "content",
    [
        '{"optimized_prompt": "Explain recursion."}',
        (
            '{"optimized_prompt": "Please provide a '
            'comprehensive explanation of recursion."}'
        ),
    ],
)
def test_no_token_savings(content):
    provider = MockLLMProvider(response_content=content)

    result = LLMOptimizer(provider=provider).optimize("Explain recursion.")

    assert result.fallback_reason == "no_token_savings"
    assert result.metrics.tokens_saved == 0
    assert not result.was_optimized


# Completion status tests


@pytest.mark.parametrize(
    "finish_reason",
    ["length", "content_filter", "tool_calls"],
)
def test_incomplete_response(finish_reason, usage):
    provider = MockLLMProvider(
        response_content=VALID_RESPONSE,
        finish_reason=finish_reason,
        usage=usage,
    )

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.fallback_reason == "incomplete_response"
    assert result.optimized_prompt == ORIGINAL_PROMPT
    assert result.optimization_overhead_tokens == 462
    assert result.net_tokens_saved == -462
    assert not result.was_optimized


def test_unknown_finish_reason():
    provider = MockLLMProvider(
        response_content=VALID_RESPONSE,
        finish_reason=None,
    )

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.was_optimized


# Provider failure tests


@pytest.mark.parametrize(
    "error_class",
    [
        ProviderError,
        ProviderAuthenticationError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        ProviderResponseError,
    ],
)
def test_provider_failure(error_class):
    provider = MockLLMProvider(error=error_class("Simulated provider failure"))

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.optimized_prompt == ORIGINAL_PROMPT
    assert result.fallback_reason == (f"provider_error:{error_class.__name__}")
    assert result.optimization_overhead_tokens is None
    assert result.net_tokens_saved is None
    assert result.optimization_cost_usd is None
    assert provider.call_count == 1
    assert not result.was_optimized


def test_fallback_has_no_transformations():
    provider = MockLLMProvider(response_content="Invalid response")

    result = LLMOptimizer(provider=provider).optimize(ORIGINAL_PROMPT)

    assert result.transformations == []
    assert result.metrics.tokens_saved == 0
