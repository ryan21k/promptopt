"""Base and deterministic prompt optimization engines."""

from abc import ABC, abstractmethod
from time import perf_counter

from promptopt.rules import (
    normalize_whitespace,
    remove_filler_phrases,
)
from promptopt.schemas import (
    OptimizationResult,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)
from promptopt.validators import (
    BaseValidator,
    CompositeValidator,
)


class BaseOptimizer(ABC):
    """Base interface for prompt optimizers."""

    def __init__(
        self,
        tokenizer: BaseTokenizer | None = None,
        validator: BaseValidator | None = None,
    ) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else TiktokenTokenizer()

        self.validator = validator if validator is not None else CompositeValidator()

    @abstractmethod
    def optimize(
        self,
        prompt: str,
    ) -> OptimizationResult:
        """Optimize a prompt."""
        raise NotImplementedError

    def _validate_candidate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Validate a candidate and fail closed on errors."""
        start_time = perf_counter()

        try:
            result = self.validator.validate(
                original_prompt,
                candidate_prompt,
            )

            if not isinstance(result, ValidationResult):
                raise TypeError("Validator returned an invalid result.")

            return result

        except Exception as error:  # noqa: BLE001
            return ValidationResult(
                issues=[
                    ValidationIssue(
                        validator="optimizer",
                        code="validation_execution_failed",
                        message=(
                            f"Validation execution failed: {type(error).__name__}."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                ],
                latency_ms=round(
                    (perf_counter() - start_time) * 1000,
                    4,
                ),
            )


class DeterministicOptimizer(BaseOptimizer):
    """Optimize prompts using deterministic rules."""

    def optimize(
        self,
        prompt: str,
    ) -> OptimizationResult:
        start_time = perf_counter()

        candidate = prompt
        transformations: list[str] = []
        validation = None
        fallback_reason = None

        normalized = normalize_whitespace(candidate)

        if normalized != candidate:
            candidate = normalized
            transformations.append("normalize_whitespace")

        compressed = remove_filler_phrases(candidate)

        if compressed != candidate:
            candidate = compressed
            transformations.append("remove_filler_phrases")

        metrics = self.tokenizer.compare(
            prompt,
            candidate,
        )

        if metrics.tokens_saved <= 0:
            candidate = prompt
            transformations = []

            metrics = self.tokenizer.compare(
                prompt,
                prompt,
            )

            fallback_reason = "no_token_savings"

        else:
            validation = self._validate_candidate(
                prompt,
                candidate,
            )

            if not validation.is_valid:
                fallback_reason = f"validation_{validation.decision.value}"

                candidate = prompt
                transformations = []

                metrics = self.tokenizer.compare(
                    prompt,
                    prompt,
                )

        latency_ms = (perf_counter() - start_time) * 1000

        return OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=candidate,
            metrics=metrics,
            strategy="deterministic",
            transformations=transformations,
            latency_ms=round(latency_ms, 4),
            fallback_reason=fallback_reason,
            validation=validation,
        )
