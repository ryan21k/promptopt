"""Integration tests for optimization and intent validation."""

import json

import pytest

from promptopt import (
    DeterministicOptimizer,
    LLMOptimizer,
    LLMUsage,
    ValidationDecision,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.providers import MockLLMProvider
from promptopt.validators import (
    BaseValidator,
    CompositeValidator,
)

SAFE_ORIGINAL = "Could you please explain binary search."
SAFE_CANDIDATE = "Explain binary search."

EXPECTED_VALIDATORS = [
    "literal",
    "numerical",
    "constraint",
    "technical",
    "similarity",
    "sequence",
    "modifier",
    "constraint_scope",
]


class FixedValidator(BaseValidator):
    """Return a predetermined validation decision."""

    def __init__(self, severity=None):
        self.severity = severity
        self.call_count = 0

    @property
    def name(self):
        return "fixed"

    def validate(self, original_prompt, candidate_prompt):
        self.call_count += 1

        issues = []

        if self.severity is not None:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="test_issue",
                    message="Simulated validation issue.",
                    severity=self.severity,
                )
            )

        return ValidationResult(
            issues=issues,
            validators_run=[self.name],
        )


class FailingValidator(BaseValidator):
    """Simulate a validator execution failure."""

    @property
    def name(self):
        return "failing"

    def validate(self, original_prompt, candidate_prompt):
        raise RuntimeError("Simulated validator failure.")


class InvalidResultValidator(BaseValidator):
    """Simulate an invalid validator return value."""

    @property
    def name(self):
        return "invalid"

    def validate(self, original_prompt, candidate_prompt):
        return None


def make_llm_optimizer(candidate, validator=None, usage=None):
    """Create an optimizer without making a live API request."""

    provider = MockLLMProvider(
        response_content=json.dumps({"optimized_prompt": candidate}),
        usage=usage,
    )

    return LLMOptimizer(
        provider=provider,
        validator=validator,
    )


def make_optimizer(strategy, validator=None):
    """Create either optimization strategy."""

    if strategy == "deterministic":
        return DeterministicOptimizer(validator=validator)

    return make_llm_optimizer(
        SAFE_CANDIDATE,
        validator=validator,
    )


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
def test_default_validation_accepts_safe_candidate(strategy):
    optimizer = make_optimizer(strategy)
    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.optimized_prompt == SAFE_CANDIDATE
    assert result.was_optimized
    assert result.validation_passed is True
    assert result.validation.decision == ValidationDecision.ACCEPT
    assert result.validation.validators_run == EXPECTED_VALIDATORS
    assert result.metrics.tokens_saved > 0
    assert result.fallback_reason is None


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
@pytest.mark.parametrize(
    "severity,decision",
    [
        (ValidationSeverity.ERROR, ValidationDecision.REJECT),
        (ValidationSeverity.WARNING, ValidationDecision.UNCERTAIN),
    ],
)
def test_validation_blocks_candidate(strategy, severity, decision):
    validator = FixedValidator(severity)
    optimizer = make_optimizer(strategy, validator)

    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.optimized_prompt == SAFE_ORIGINAL
    assert not result.was_optimized
    assert result.validation_passed is False
    assert result.validation.decision == decision
    assert result.fallback_reason == f"validation_{decision.value}"
    assert result.metrics.tokens_saved == 0
    assert result.transformations == []
    assert validator.call_count == 1


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
def test_custom_validator_acceptance(strategy):
    validator = FixedValidator()
    optimizer = make_optimizer(strategy, validator)

    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.was_optimized
    assert result.validation_passed is True
    assert result.validation.validators_run == ["fixed"]
    assert validator.call_count == 1


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
def test_skip_validation_without_token_savings(strategy):
    validator = FixedValidator()
    optimizer = make_optimizer(strategy, validator)

    result = optimizer.optimize(SAFE_CANDIDATE)

    assert not result.was_optimized
    assert result.validation is None
    assert result.validation_passed is None
    assert result.validation_latency_ms is None
    assert result.fallback_reason == "no_token_savings"
    assert validator.call_count == 0


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
@pytest.mark.parametrize(
    "validator_class",
    [FailingValidator, InvalidResultValidator],
)
def test_optimizer_fails_closed(strategy, validator_class):
    optimizer = make_optimizer(
        strategy,
        validator_class(),
    )

    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.optimized_prompt == SAFE_ORIGINAL
    assert not result.was_optimized
    assert result.validation_passed is False
    assert result.validation.decision == ValidationDecision.UNCERTAIN
    assert result.fallback_reason == "validation_uncertain"
    assert result.validation.issues[0].code == ("validation_execution_failed")


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
def test_empty_composite_configuration(strategy):
    optimizer = make_optimizer(
        strategy,
        CompositeValidator(validators=[]),
    )

    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.optimized_prompt == SAFE_ORIGINAL
    assert result.validation.decision == ValidationDecision.UNCERTAIN
    assert result.validation.validators_run == []
    assert result.fallback_reason == "validation_uncertain"


@pytest.mark.parametrize(
    "original,candidate,validator_name",
    [
        (
            "Could you please read config.json?",
            "Read settings.json?",
            "literal",
        ),
        (
            "Could you please provide 5 examples?",
            "Provide 3 examples?",
            "numerical",
        ),
        (
            "Could you please write a Python function without recursion?",
            "Write a Python function using recursion?",
            "constraint",
        ),
        (
            "Could you please write a Python function?",
            "Write a Java function?",
            "technical",
        ),
        (
            "Could you please explain photosynthesis?",
            "Describe basketball?",
            "similarity",
        ),
    ],
)
def test_individual_validator_blocks_llm_candidate(
    original,
    candidate,
    validator_name,
):
    optimizer = make_llm_optimizer(candidate)
    result = optimizer.optimize(original)

    assert result.optimized_prompt == original
    assert result.validation.decision == ValidationDecision.REJECT
    assert result.fallback_reason == "validation_reject"

    assert any(
        issue.validator == validator_name and issue.severity == ValidationSeverity.ERROR
        for issue in result.validation.issues
    )


def test_llm_uncertain_similarity_fallback():
    optimizer = make_llm_optimizer("Explain recursion.")

    original = "Explain recursion clearly."
    result = optimizer.optimize(original)

    assert result.optimized_prompt == original
    assert result.validation.decision == ValidationDecision.UNCERTAIN
    assert result.fallback_reason == "validation_uncertain"


def test_rejected_candidate_preserves_llm_usage():
    optimizer = make_llm_optimizer(
        "Provide 3 examples.",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=20,
            cost_usd=0.0001,
        ),
    )

    original = "Could you please provide 5 examples."
    result = optimizer.optimize(original)

    assert result.optimized_prompt == original
    assert result.gross_tokens_saved == 0
    assert result.optimization_overhead_tokens == 120
    assert result.net_tokens_saved == -120
    assert result.optimization_cost_usd == pytest.approx(0.0001)
    assert result.fallback_reason == "validation_reject"


def test_deterministic_rejection_has_no_llm_overhead():
    optimizer = DeterministicOptimizer(
        validator=FixedValidator(ValidationSeverity.ERROR)
    )

    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.gross_tokens_saved == 0
    assert result.optimization_overhead_tokens == 0
    assert result.net_tokens_saved == 0
    assert result.optimization_cost_usd == 0.0


@pytest.mark.parametrize(
    "strategy",
    ["deterministic", "llm"],
)
def test_validation_latency_included(strategy):
    optimizer = make_optimizer(strategy)
    result = optimizer.optimize(SAFE_ORIGINAL)

    assert result.validation_latency_ms is not None
    assert result.validation_latency_ms >= 0
    assert result.latency_ms >= result.validation_latency_ms


def test_validation_result_serialization():
    optimizer = DeterministicOptimizer()
    result = optimizer.optimize(SAFE_ORIGINAL)

    serialized = result.model_dump()

    assert serialized["validation"] is not None
    assert serialized["validation"]["validators_run"] == (EXPECTED_VALIDATORS)

    restored = type(result).model_validate(serialized)

    assert restored.validation_passed is True
    assert restored.optimized_prompt == SAFE_CANDIDATE
