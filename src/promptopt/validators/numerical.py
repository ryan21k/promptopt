"""Validation of numerical requirements."""

import re
from collections import Counter
from time import perf_counter

from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator


class NumericalValidator(BaseValidator):
    """Detect changes to recognized numerical requirements."""

    _NUMBER = (
        r"[+-]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
        r"(?:[eE][+-]?\d+)?"
    )

    _UNIT = (
        r"milliseconds?|seconds?|minutes?|hours?|days?|"
        r"weeks?|months?|years?|"
        r"kilobytes?|megabytes?|gigabytes?|terabytes?|"
        r"bytes?|"
        r"ms|ns|us|s|min|hr|"
        r"KB|MB|GB|TB|"
        r"kg|mg|g|km|cm|mm|m|"
        r"GHz|MHz|kHz|Hz|"
        r"tokens?|words?|characters?|"
        r"percent"
    )

    _NUMERICAL_PATTERN = re.compile(
        rf"(?<![\w.])(?:"
        rf"v?\d+(?:\.\d+){{2,}}"
        rf"|v\d+\.\d+"
        rf"|[$€£]\s*{_NUMBER}"
        rf"|{_NUMBER}\s*/\s*{_NUMBER}"
        rf"|{_NUMBER}\s*[-–—]\s*{_NUMBER}"
        rf"|{_NUMBER}\s*%"
        rf"|{_NUMBER}(?:[ \t]*(?:{_UNIT})\b)?"
        rf")(?!\w)"
    )

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "numerical"

    def extract_numbers(
        self,
        prompt: str,
    ) -> list[str]:
        """Extract recognized numerical expressions."""
        return [
            self._normalize_number(match.group())
            for match in self._NUMERICAL_PATTERN.finditer(prompt)
        ]

    def _normalize_number(self, value: str) -> str:
        """Normalize harmless numerical formatting differences."""
        value = re.sub(r"(?<=\d),(?=\d)", "", value)
        value = re.sub(r"\s+", "", value)

        return value

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Detect missing or modified numerical requirements."""
        start_time = perf_counter()
        issues = []

        original_numbers = self.extract_numbers(original_prompt)

        candidate_numbers = self.extract_numbers(candidate_prompt)

        original_counts = Counter(original_numbers)
        candidate_counts = Counter(candidate_numbers)

        missing_numbers = original_counts - candidate_counts

        added_numbers = candidate_counts - original_counts

        for number, count in missing_numbers.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="missing_number",
                    message=(
                        f"Numerical requirement missing or "
                        f"modified ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    original_value=number,
                )
            )

        for number, count in added_numbers.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="added_number",
                    message=(
                        f"New or duplicated numerical "
                        f"requirement ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    candidate_value=number,
                )
            )

        if (
            original_counts == candidate_counts
            and original_numbers != candidate_numbers
        ):
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="number_order_changed",
                    message=(
                        "The relative order of numerical requirements has changed."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
