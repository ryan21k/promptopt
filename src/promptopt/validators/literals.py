"""Validation of protected literal content."""

import re
from collections import Counter
from time import perf_counter

from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator


class LiteralValidator(BaseValidator):
    """Detect changes to recognized protected literals."""

    _LITERAL_PATTERN = re.compile(
        r"(?P<code_block>```[\s\S]*?```)"
        r"|(?P<inline_code>`[^`\r\n]+`)"
        r'|(?P<double_quote>"(?:\\.|[^"\\\r\n])*")'
        r"|(?P<single_quote>(?<!\w)'"
        r"(?:\\.|[^'\\\r\n])*'(?!\w))"
        r"|(?P<curly_quote>“[^”\r\n]*”)"
        r"|(?P<url>https?://[^\s<>\"'`]+)"
        r"|(?P<windows_path>\b[A-Za-z]:\\"
        r"[^\s<>\"'`]+)"
        r"|(?P<unix_path>(?<![\w/])"
        r"/(?:[\w.-]+/)*[\w.-]+)"
        r"|(?P<structured_object>\{[^{}\r\n]*\})"
        r"|(?P<structured_array>\[[^\[\]\r\n]*\])"
        r"|(?P<filename>\b[\w.-]+\."
        r"(?:py|js|ts|jsx|tsx|java|cpp|c|h|hpp|"
        r"json|yaml|yml|xml|html|css|sql|csv|"
        r"txt|md|pdf|docx|xlsx|toml|ini|"
        r"sh|bat|exe|log|zip)\b)",
        flags=re.IGNORECASE,
    )

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "literal"

    def extract_literals(
        self,
        prompt: str,
    ) -> list[str]:
        """Extract recognized literals in occurrence order."""
        literals = []

        for match in self._LITERAL_PATTERN.finditer(prompt):
            value = match.group()

            if match.lastgroup in {
                "url",
                "windows_path",
                "unix_path",
            }:
                value = value.rstrip(".,;!?")

            literals.append(value)

        return literals

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Detect missing or introduced protected literals."""
        start_time = perf_counter()
        issues = []

        original_literals = self.extract_literals(original_prompt)

        candidate_literals = self.extract_literals(candidate_prompt)

        original_counts = Counter(original_literals)
        candidate_counts = Counter(candidate_literals)

        missing_literals = original_counts - candidate_counts

        added_literals = candidate_counts - original_counts

        for literal, count in missing_literals.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="missing_literal",
                    message=(
                        f"Protected literal missing or "
                        f"modified ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    original_value=literal,
                )
            )

        for literal, count in added_literals.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="added_literal",
                    message=(
                        f"New or duplicated protected literal "
                        f"detected ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    candidate_value=literal,
                )
            )

        if (
            original_counts == candidate_counts
            and original_literals != candidate_literals
        ):
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="literal_order_changed",
                    message=("The relative order of protected literals has changed."),
                    severity=ValidationSeverity.WARNING,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
