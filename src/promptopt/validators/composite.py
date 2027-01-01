"""Composite validation engine for optimized prompts."""

from collections.abc import Sequence
from time import perf_counter

from promptopt.schemas import (
    ValidationDecision,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator
from promptopt.validators.constraints import ConstraintValidator
from promptopt.validators.literals import LiteralValidator
from promptopt.validators.modifiers import ModifierValidator
from promptopt.validators.numerical import NumericalValidator
from promptopt.validators.scope import ConstraintScopeValidator
from promptopt.validators.sequence import SequenceValidator
from promptopt.validators.similarity import SimilarityValidator
from promptopt.validators.technical import TechnicalValidator


class CompositeValidator(BaseValidator):
    """Combine independent prompt intent validators."""

    def __init__(
        self,
        validators: Sequence[BaseValidator] | None = None,
    ) -> None:
        if validators is None:
            validators = [
                LiteralValidator(),
                NumericalValidator(),
                ConstraintValidator(),
                TechnicalValidator(),
                SimilarityValidator(),
                SequenceValidator(),
                ModifierValidator(),
                ConstraintScopeValidator(),
            ]

        self._validators = tuple(validators)

        for validator in self._validators:
            if not isinstance(validator, BaseValidator):
                raise TypeError("All validators must inherit BaseValidator.")

        names = [validator.name for validator in self._validators]

        if len(names) != len(set(names)):
            raise ValueError("Validator names must be unique.")

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "composite"

    @property
    def validators(self) -> tuple[BaseValidator, ...]:
        """Return the configured validators."""
        return self._validators

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Run validators and aggregate their findings."""
        start_time = perf_counter()

        issues: list[ValidationIssue] = []
        validators_run: list[str] = []
        similarity_scores: list[float] = []

        for validator in self._validators:
            try:
                result = validator.validate(
                    original_prompt,
                    candidate_prompt,
                )

                if not isinstance(result, ValidationResult):
                    raise TypeError("Validator returned an invalid result.")

            except Exception as error:  # noqa: BLE001
                issues.append(
                    ValidationIssue(
                        validator=validator.name,
                        code="validator_execution_failed",
                        message=(
                            f"Validator execution failed: {type(error).__name__}."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )
                continue

            issues.extend(result.issues)
            validators_run.extend(result.validators_run)

            if result.similarity_score is not None:
                similarity_scores.append(result.similarity_score)

            if (
                result.decision == ValidationDecision.UNCERTAIN
                and result.warning_count == 0
            ):
                issues.append(
                    ValidationIssue(
                        validator=validator.name,
                        code="incomplete_validation",
                        message=(
                            "Validator did not provide sufficient validation evidence."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )

        if not self._validators:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="no_validators_configured",
                    message="No validators were configured.",
                    severity=ValidationSeverity.WARNING,
                )
            )

        latency_ms = (perf_counter() - start_time) * 1000

        return ValidationResult(
            issues=issues,
            similarity_score=(min(similarity_scores) if similarity_scores else None),
            validators_run=list(dict.fromkeys(validators_run)),
            latency_ms=round(latency_ms, 4),
        )
