"""Resource policy, fallback, and decision explanation regression tests."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from promptopt import (
    AdaptiveConfig,
    AdaptiveOptimizer,
    LLMRequestLimits,
    LLMUsage,
    OptimizationEstimate,
    RoutingReason,
    SelectionReason,
    TokenPricing,
)
from promptopt.providers import (
    BaseLLMProvider,
    LiteLLMProvider,
    MockLLMProvider,
    ProviderAuthenticationError,
    ProviderLimitUnsupportedError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)

ORIGINAL = "Could you please implement breadth-first search."
LOCAL = "Implement breadth-first search."
CANDIDATE = "Implement BFS."
FREE_PRICING = TokenPricing(input_cost_per_million=0, output_cost_per_million=0)


def config(**updates):
    return AdaptiveConfig(
        **{
            "allow_llm": True,
            "expected_uses": 1000,
            "min_llm_prompt_tokens": 1,
            **updates,
        }
    )


def mock(**updates):
    return MockLLMProvider(
        **{
            "response_content": json.dumps({"optimized_prompt": CANDIDATE}),
            "usage": LLMUsage(input_tokens=500, output_tokens=20, cost_usd=0),
            **updates,
        }
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"max_llm_output_tokens": 0},
        {"max_llm_output_tokens": -1},
        {"max_llm_output_tokens": True},
        {"max_llm_output_tokens": 2.5},
        {"llm_timeout_seconds": 0},
        {"llm_timeout_seconds": -1},
        {"llm_timeout_seconds": float("inf")},
        {"llm_timeout_seconds": float("nan")},
    ],
)
def test_invalid_request_limits(settings):
    with pytest.raises(ValidationError):
        config(**settings)


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"allow_llm": False}, RoutingReason.LLM_DISABLED),
        ({"expected_uses": 1}, RoutingReason.NO_EXPECTED_BENEFIT),
        ({"min_llm_prompt_tokens": 512}, RoutingReason.PROMPT_TOO_SHORT),
        ({"max_estimated_overhead_tokens": 0}, RoutingReason.TOKEN_BUDGET_EXCEEDED),
        ({"max_estimated_cost_usd": 0}, RoutingReason.UNKNOWN_COST),
        ({"max_llm_output_tokens": 1}, RoutingReason.OUTPUT_BUDGET_EXCEEDED),
    ],
)
def test_preflight_reasons_never_call_provider(settings, reason):
    provider = mock()
    result = AdaptiveOptimizer(config=config(**settings), provider=provider).optimize(
        ORIGINAL
    )
    assert result.routing_decision.reason == reason
    assert result.optimized_prompt == LOCAL
    assert provider.call_count == 0
    assert result.optimization_overhead_tokens == 0


@pytest.mark.parametrize("prompt", ["", "  ", "\n\t"])
def test_empty_prompt_no_call(prompt):
    provider = mock()
    result = AdaptiveOptimizer(config=config(), provider=provider).optimize(prompt)
    assert result.routing_decision.reason == RoutingReason.EMPTY_PROMPT
    assert provider.call_count == 0


def test_protected_literal_no_call():
    provider = mock()
    result = AdaptiveOptimizer(config=config(), provider=provider).optimize(
        'Please explain "breadth-first search".'
    )
    assert result.routing_decision.reason == RoutingReason.SENSITIVE_STRUCTURE
    assert provider.call_count == 0


class LegacyProvider(BaseLLMProvider):
    """Existing adapters need not implement the new optional API."""

    provider_name = "legacy"
    model_name = "test"

    def generate(self, system_prompt, user_prompt):
        raise AssertionError("Must not send an uncontrolled request")


def test_unsupported_provider_limits_fail_closed():
    result = AdaptiveOptimizer(
        config=config(llm_timeout_seconds=3), provider=LegacyProvider()
    ).optimize(ORIGINAL)
    assert result.routing_decision.reason == RoutingReason.REQUEST_LIMIT_UNSUPPORTED
    assert not result.llm_attempted
    with pytest.raises(ProviderLimitUnsupportedError):
        LegacyProvider().generate_with_limits("sys", "user", LLMRequestLimits())


def test_estimate_breakdown():
    estimate = AdaptiveOptimizer(config=config()).estimator.estimate(LOCAL)
    assert (
        estimate.estimated_input_tokens + estimate.estimated_output_tokens
        == estimate.estimated_overhead_tokens
    )
    invalid = estimate.model_dump()
    invalid["estimated_overhead_tokens"] += 1
    with pytest.raises(ValidationError):
        OptimizationEstimate(**invalid)


def test_request_limits_forwarded():
    provider = mock()
    result = AdaptiveOptimizer(
        config=config(max_llm_output_tokens=100, llm_timeout_seconds=5),
        provider=provider,
    ).optimize(ORIGINAL)
    assert result.selected_strategy == "llm"
    assert provider.call_count == 1
    assert provider.last_request_limits == LLMRequestLimits(
        max_output_tokens=100, timeout_seconds=5
    )


def test_litellm_request_limits_without_mutating_defaults():
    provider = LiteLLMProvider("gemini/test-model", max_tokens=200, timeout=10)
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=1),
        model="gemini/test-model",
    )
    with (
        patch("litellm.completion", return_value=response) as completion,
        patch("litellm.completion_cost", return_value=0),
    ):
        provider.generate_with_limits(
            "s", "u", LLMRequestLimits(max_output_tokens=30, timeout_seconds=2)
        )
        first = completion.call_args.kwargs
        provider.generate_with_limits(
            "s", "u", LLMRequestLimits(max_output_tokens=300, timeout_seconds=30)
        )
        second = completion.call_args.kwargs
        provider.generate("s", "u")
        third = completion.call_args.kwargs
    assert (first["max_tokens"], first["timeout"], first["num_retries"]) == (30, 2, 0)
    assert (second["max_tokens"], second["timeout"]) == (200, 10)
    assert (third["max_tokens"], third["timeout"]) == (200, 10)


@pytest.mark.parametrize(
    ("settings", "usage", "expected"),
    [
        (
            {"max_estimated_overhead_tokens": 700},
            LLMUsage(input_tokens=700, output_tokens=1, cost_usd=0),
            SelectionReason.LLM_TOKEN_BUDGET_EXCEEDED,
        ),
        (
            {"max_llm_output_tokens": 100},
            LLMUsage(input_tokens=500, output_tokens=101, cost_usd=0),
            SelectionReason.LLM_OUTPUT_BUDGET_EXCEEDED,
        ),
        (
            {"max_estimated_cost_usd": 0},
            LLMUsage(input_tokens=500, output_tokens=20, cost_usd=None),
            SelectionReason.LLM_COST_UNKNOWN,
        ),
        (
            {"max_estimated_cost_usd": 0},
            LLMUsage(input_tokens=500, output_tokens=20, cost_usd=0.01),
            SelectionReason.LLM_COST_BUDGET_EXCEEDED,
        ),
    ],
)
def test_reported_budget_violation_preserves_usage(settings, usage, expected):
    provider = mock(usage=usage)
    result = AdaptiveOptimizer(
        config=config(**settings), provider=provider, pricing=FREE_PRICING
    ).optimize(ORIGINAL)
    assert result.optimized_prompt == LOCAL
    assert provider.call_count == 1
    assert result.selection_reason == expected
    assert result.optimization_overhead_tokens == usage.total_tokens
    assert result.optimization_cost_usd == usage.cost_usd
    assert result.projected_incremental_net_tokens_saved == -usage.total_tokens


def test_actual_token_budget_inclusive_at_boundary():
    provider = mock(usage=LLMUsage(input_tokens=680, output_tokens=20, cost_usd=0))
    result = AdaptiveOptimizer(
        config=config(max_estimated_overhead_tokens=700, max_estimated_cost_usd=0),
        provider=provider,
        pricing=FREE_PRICING,
    ).optimize(ORIGINAL)
    assert result.selected_strategy == "llm"
    assert result.optimization_overhead_tokens == 700


def test_invalid_response_still_accounts_for_budget_violation():
    provider = mock(
        response_content="invalid",
        usage=LLMUsage(input_tokens=700, output_tokens=10, cost_usd=0),
    )
    result = AdaptiveOptimizer(
        config=config(max_estimated_overhead_tokens=700), provider=provider
    ).optimize(ORIGINAL)
    assert result.selection_reason == SelectionReason.LLM_TOKEN_BUDGET_EXCEEDED
    assert result.llm_result.fallback_reason == "invalid_response"
    assert result.optimization_overhead_tokens == 710


@pytest.mark.parametrize(
    "error", [ProviderTimeoutError, ProviderRateLimitError, ProviderAuthenticationError]
)
def test_provider_failure_spend_unknown(error):
    provider = mock(error=error("secret not for explanation"))
    result = AdaptiveOptimizer(
        config=config(llm_timeout_seconds=5), provider=provider
    ).optimize(ORIGINAL)
    assert provider.call_count == 1
    assert provider.last_request_limits.timeout_seconds == 5
    assert result.optimized_prompt == LOCAL
    assert result.optimization_overhead_tokens is None
    assert result.projected_net_tokens_saved is None
    assert result.optimization_cost_usd is None
    report = result.explain()
    assert report["llm_fallback_reason"] == f"provider_error:{error.__name__}"
    assert "secret not for explanation" not in json.dumps(report)


@pytest.mark.parametrize("reason", ["length", "content_filter", "error"])
def test_incomplete_response_preserves_usage(reason):
    provider = mock(finish_reason=reason)
    result = AdaptiveOptimizer(config=config(), provider=provider).optimize(ORIGINAL)
    assert result.optimized_prompt == LOCAL
    assert result.llm_result.fallback_reason == "incomplete_response"
    assert result.net_tokens_saved == result.gross_tokens_saved - 520


@pytest.mark.parametrize(
    ("component", "reason"),
    [
        ("analyzer.analyze", RoutingReason.ANALYSIS_FAILED),
        ("estimator.estimate", RoutingReason.ESTIMATION_FAILED),
    ],
)
def test_preflight_exception_falls_back(component, reason):
    provider = mock()
    optimizer = AdaptiveOptimizer(config=config(), provider=provider)
    obj, method = component.split(".")
    with patch.object(
        getattr(optimizer, obj), method, side_effect=RuntimeError("secret")
    ):
        result = optimizer.optimize(ORIGINAL)
    assert result.optimized_prompt == LOCAL
    assert result.routing_decision.reason == reason
    assert provider.call_count == 0
    assert result.explain()["routing_error_type"] == "RuntimeError"
    assert "secret" not in json.dumps(result.explain())


def test_unexpected_provider_exception_falls_back():
    provider = mock()
    with patch.object(provider, "generate", side_effect=RuntimeError("secret")) as call:
        result = AdaptiveOptimizer(config=config(), provider=provider).optimize(
            ORIGINAL
        )
    assert call.call_count == 1
    assert result.optimized_prompt == LOCAL
    assert result.selection_reason == SelectionReason.LLM_ERROR
    assert result.optimization_overhead_tokens is None
    assert result.explain()["llm_error_type"] == "RuntimeError"


def test_explanation_serializable_and_consistent():
    result = AdaptiveOptimizer(config=config(), provider=mock()).optimize(ORIGINAL)
    report = result.explain()
    encoded = json.dumps(report, allow_nan=False)
    assert ORIGINAL not in encoded and CANDIDATE not in encoded and LOCAL not in encoded
    assert report["selected_strategy"] == "llm"
    assert report["validation"]["revalidation_decision"] == "accept"
    assert (
        report["projected_net_tokens_saved"] == result.gross_tokens_saved * 1000 - 520
    )
    assert (
        report["projected_incremental_net_tokens_saved"]
        == (report["local_tokens"] - report["selected_tokens"]) * 1000 - 520
    )
    assert report["net_tokens_saved_single_use"] == result.gross_tokens_saved - 520
    assert result.model_validate_json(result.model_dump_json()).explain() == report


def test_local_explanation_zero_overhead():
    result = AdaptiveOptimizer().optimize(ORIGINAL)
    report = result.explain()
    assert report["estimate"] is None
    assert report["optimization_overhead_tokens"] == 0
    assert report["estimated_optimization_cost_usd"] == 0
    assert report["projected_incremental_net_tokens_saved"] == 0


def test_unknown_usage_not_zero_in_explanation():
    result = AdaptiveOptimizer(
        config=config(), provider=mock(usage=LLMUsage(input_tokens=500))
    ).optimize(ORIGINAL)
    report = result.explain()
    assert report["optimization_input_tokens"] == 500
    assert report["optimization_output_tokens"] is None
    assert report["optimization_overhead_tokens"] is None
    assert report["projected_net_tokens_saved"] is None
