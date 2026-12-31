"""Abstract interface for prompt intent validators."""

from abc import ABC, abstractmethod
from time import perf_counter

from promptopt.schemas import ValidationIssue, ValidationResult


class BaseValidator(ABC):
    """Base interface for all prompt intent validators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique name of the validator."""
        raise NotImplementedError

    @abstractmethod
    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Validate whether a candidate preserves original intent."""
        raise NotImplementedError

    def _build_result(
        self,
        start_time: float,
        issues: list[ValidationIssue] | None = None,
        similarity_score: float | None = None,
    ) -> ValidationResult:
        """Construct a standardized validation result."""
        latency_ms = (perf_counter() - start_time) * 1000

        return ValidationResult(
            issues=list(issues) if issues is not None else [],
            similarity_score=similarity_score,
            validators_run=[self.name],
            latency_ms=round(latency_ms, 4),
        )
