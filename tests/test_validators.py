from time import perf_counter

import pytest
from pydantic import ValidationError

from promptopt.schemas import (
    ValidationDecision,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators import BaseValidator


def make_issue(
    severity: ValidationSeverity,
) -> ValidationIssue:
    return ValidationIssue(
        validator="test_validator",
        code="test_issue",
        message="Test validation issue.",
        severity=severity,
    )


def test_validation_issue():
    issue = ValidationIssue(
        validator="numerical",
        code="missing_number",
        message="A numerical requirement was removed.",
        severity=ValidationSeverity.ERROR,
        original_value="5",
        candidate_value=None,
    )

    assert issue.validator == "numerical"
    assert issue.code == "missing_number"
    assert issue.severity == ValidationSeverity.ERROR
    assert issue.original_value == "5"
    assert issue.candidate_value is None


def test_validation_accept():
    result = ValidationResult(
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid is True


def test_validation_reject():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.ERROR)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.is_valid is False


def test_validation_uncertain():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.WARNING)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.is_valid is False


def test_info_does_not_block_validation():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.INFO)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid is True


def test_error_takes_priority():
    result = ValidationResult(
        issues=[
            make_issue(ValidationSeverity.INFO),
            make_issue(ValidationSeverity.WARNING),
            make_issue(ValidationSeverity.ERROR),
        ],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.REJECT


def test_issue_counts():
    result = ValidationResult(
        issues=[
            make_issue(ValidationSeverity.ERROR),
            make_issue(ValidationSeverity.ERROR),
            make_issue(ValidationSeverity.WARNING),
            make_issue(ValidationSeverity.INFO),
        ],
        validators_run=["test_validator"],
    )

    assert result.error_count == 2
    assert result.warning_count == 1
    assert result.info_count == 1


def test_default_validation_result():
    result = ValidationResult()

    assert result.issues == []
    assert result.validators_run == []
    assert result.similarity_score is None
    assert result.latency_ms == 0.0
    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.is_valid is False


def test_validation_result_isolation():
    first = ValidationResult()
    second = ValidationResult()

    first.issues.append(make_issue(ValidationSeverity.ERROR))
    first.validators_run.append("test_validator")

    assert second.issues == []
    assert second.validators_run == []


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_valid_similarity_score(score):
    result = ValidationResult(
        similarity_score=score,
    )

    assert result.similarity_score == score


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_invalid_similarity_score(score):
    with pytest.raises(ValidationError):
        ValidationResult(similarity_score=score)


def test_invalid_validation_latency():
    with pytest.raises(ValidationError):
        ValidationResult(latency_ms=-1.0)


def test_invalid_severity():
    with pytest.raises(ValidationError):
        ValidationIssue(
            validator="test_validator",
            code="test_issue",
            message="Test issue.",
            severity="invalid",
        )


def test_dynamic_validation_decision():
    result = ValidationResult(
        validators_run=["test_validator"],
    )

    assert result.is_valid is True

    result.issues.append(make_issue(ValidationSeverity.ERROR))

    assert result.decision == ValidationDecision.REJECT
    assert result.is_valid is False


class DummyValidator(BaseValidator):
    """Concrete validator used for interface testing."""

    @property
    def name(self) -> str:
        return "dummy"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        start_time = perf_counter()
        issues = []

        if original_prompt != candidate_prompt:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="prompt_changed",
                    message="The prompt was changed.",
                    severity=ValidationSeverity.WARNING,
                    original_value=original_prompt,
                    candidate_value=candidate_prompt,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )


def test_abstract_validator():
    with pytest.raises(TypeError):
        BaseValidator()


def test_validator_inheritance():
    validator = DummyValidator()

    assert isinstance(validator, BaseValidator)


def test_validator_name():
    validator = DummyValidator()

    assert validator.name == "dummy"


def test_validator_accept():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert isinstance(result, ValidationResult)
    assert result.is_valid is True
    assert result.decision == ValidationDecision.ACCEPT
    assert result.issues == []


def test_validator_uncertain():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain iteration.",
    )

    assert result.is_valid is False
    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1


def test_validator_metadata():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.validators_run == ["dummy"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_validator_issue_details():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain iteration.",
    )

    issue = result.issues[0]

    assert issue.validator == "dummy"
    assert issue.code == "prompt_changed"
    assert issue.severity == ValidationSeverity.WARNING
    assert issue.original_value == "Explain recursion."
    assert issue.candidate_value == "Explain iteration."


def test_build_result_defaults():
    validator = DummyValidator()

    result = validator._build_result(
        start_time=perf_counter(),
    )

    assert result.issues == []
    assert result.similarity_score is None
    assert result.validators_run == ["dummy"]
    assert result.is_valid is True


def test_build_result_similarity():
    validator = DummyValidator()

    result = validator._build_result(
        start_time=perf_counter(),
        similarity_score=0.85,
    )

    assert result.similarity_score == 0.85


def test_build_result_issue_isolation():
    validator = DummyValidator()

    issues = [
        make_issue(ValidationSeverity.ERROR),
    ]

    result = validator._build_result(
        start_time=perf_counter(),
        issues=issues,
    )

    issues.clear()

    assert result.error_count == 1
    assert result.decision == ValidationDecision.REJECT
