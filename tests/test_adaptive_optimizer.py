"""Integration tests for adaptive prompt optimization."""

import json

from promptopt.adaptive_optimizer import AdaptiveOptimizer
from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    RoutingReason,
    SelectionReason,
    TokenPricing,
)
from promptopt.providers import MockLLMProvider
from promptopt.schemas import (
    LLMUsage,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators import BaseValidator

ORIGINAL = "Could you please implement breadth-first search."

LOCAL = "Implement breadth-first search."

CANDIDATE = "Implement BFS."


def make_provider(
    candidate=CANDIDATE,
    usage=None,
):
    return MockLLMProvider(
        response_content=json.dumps({"optimized_prompt": candidate}),
        usage=(
            usage
            if usage is not None
            else LLMUsage(
                input_tokens=100,
                output_tokens=10,
                cost_usd=0.0,
            )
        ),
    )


def make_config(**kwargs):
    settings = {
        "allow_llm": True,
        "min_llm_prompt_tokens": 1,
        "expected_uses": 1000,
        **kwargs,
    }

    return AdaptiveConfig(**settings)


def test_default_local_optimization():
    provider = make_provider()

    optimizer = AdaptiveOptimizer(
        provider=provider,
    )

    result = optimizer.optimize("Could you please explain binary search.")

    assert result.optimized_prompt == ("Explain binary search.")

    assert result.selected_strategy == "deterministic"
    assert result.gross_tokens_saved == 3
    assert result.net_tokens_saved == 3
    assert result.optimization_overhead_tokens == 0
    assert result.optimization_cost_usd == 0.0
    assert not result.llm_attempted
    assert provider.call_count == 0


def test_missing_provider():
    optimizer = AdaptiveOptimizer(
        config=make_config(),
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.optimized_prompt == LOCAL
    assert not result.llm_attempted
    assert result.routing_decision.reason == RoutingReason.PROVIDER_UNAVAILABLE


def test_already_efficient_prompt():
    optimizer = AdaptiveOptimizer()

    result = optimizer.optimize("Explain binary search.")

    assert result.optimized_prompt == ("Explain binary search.")

    assert result.net_tokens_saved == 0
    assert not result.was_optimized


def test_select_valid_llm_candidate():
    provider = make_provider()

    optimizer = AdaptiveOptimizer(
        config=make_config(),
        provider=provider,
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.original_prompt == ORIGINAL
    assert result.local_result.optimized_prompt == LOCAL
    assert result.optimized_prompt == CANDIDATE
    assert result.selected_strategy == "llm"
    assert result.selection_reason == (SelectionReason.LLM_SELECTED)

    assert result.final_validation.is_valid
    assert result.llm_attempted
    assert provider.call_count == 1
    assert provider.last_user_prompt == LOCAL
    assert result.optimization_overhead_tokens == 110
    assert result.projected_net_tokens_saved > 0


def test_invalid_llm_response_preserves_local():
    provider = MockLLMProvider(
        response_content="Invalid JSON",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=10,
        ),
    )

    optimizer = AdaptiveOptimizer(
        config=make_config(),
        provider=provider,
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.optimized_prompt == LOCAL
    assert result.selected_strategy == "deterministic"
    assert result.llm_attempted
    assert result.optimization_overhead_tokens == 110

    assert result.selection_reason == SelectionReason.LLM_NOT_OPTIMIZED


def test_unknown_usage_preserves_local():
    provider = make_provider(usage=LLMUsage())

    optimizer = AdaptiveOptimizer(
        config=make_config(),
        provider=provider,
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.optimized_prompt == LOCAL
    assert result.llm_attempted
    assert result.optimization_overhead_tokens is None
    assert result.net_tokens_saved is None

    assert result.selection_reason == SelectionReason.LLM_USAGE_UNKNOWN


def test_actual_net_loss_preserves_local():
    provider = make_provider(
        usage=LLMUsage(
            input_tokens=10000,
            output_tokens=100,
            cost_usd=0.0,
        ),
    )

    optimizer = AdaptiveOptimizer(
        config=make_config(),
        provider=provider,
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.optimized_prompt == LOCAL
    assert result.llm_attempted
    assert result.optimization_overhead_tokens == 10100

    assert result.selection_reason == SelectionReason.LLM_NO_NET_BENEFIT


class RejectCombinedRewrite(BaseValidator):
    """Simulate rejection of the complete transformation."""

    @property
    def name(self) -> str:
        return "combined_rewrite"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        issues = []

        if original_prompt == ORIGINAL and candidate_prompt == CANDIDATE:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="combined_rewrite_rejected",
                    message="Combined rewrite rejected.",
                    severity=ValidationSeverity.ERROR,
                )
            )

        return ValidationResult(
            issues=issues,
            validators_run=[self.name],
        )


def test_revalidation_against_original():
    provider = make_provider()

    optimizer = AdaptiveOptimizer(
        config=make_config(),
        provider=provider,
        validator=RejectCombinedRewrite(),
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.llm_result.was_optimized
    assert result.optimized_prompt == LOCAL
    assert result.final_validation is not None
    assert not result.final_validation.is_valid

    assert result.selection_reason == SelectionReason.LLM_REVALIDATION_FAILED


def test_actual_cost_exceeds_budget():
    provider = make_provider(
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=10,
            cost_usd=0.01,
        ),
    )

    optimizer = AdaptiveOptimizer(
        config=make_config(
            max_estimated_cost_usd=0.0,
        ),
        provider=provider,
        pricing=TokenPricing(
            input_cost_per_million=0.0,
            output_cost_per_million=0.0,
        ),
    )

    result = optimizer.optimize(ORIGINAL)

    assert result.optimized_prompt == LOCAL
    assert result.optimization_cost_usd == 0.01

    assert result.selection_reason == SelectionReason.LLM_COST_BUDGET_EXCEEDED
