"""Validation of negations, restrictions, and obligations."""

import re
from collections import Counter
from time import perf_counter
from typing import ClassVar

from promptopt.rules import remove_filler_phrases
from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator


class ConstraintValidator(BaseValidator):
    """Detect changes to recognized linguistic constraints."""

    _CONSTRAINT_GROUPS: ClassVar[dict[str, tuple[str, ...]]] = {
        "prohibition": (
            "do not",
            "don't",
            "must not",
            "mustn't",
        ),
        "negation": ("not",),
        "absolute_prohibition": ("never",),
        "inability": (
            "cannot",
            "can not",
            "can't",
        ),
        "negative_recommendation": (
            "should not",
            "shouldn't",
        ),
        "negative_quantity": ("no",),
        "exclusivity": (
            "only",
            "exclusively",
            "solely",
        ),
        "obligation": (
            "must",
            "have to",
            "has to",
            "required to",
        ),
        "permission": (
            "may",
            "allowed to",
            "permitted to",
        ),
        "optionality": ("optional",),
        "recommendation": (
            "should",
            "recommended",
        ),
        "lower_bound": (
            "at least",
            "no fewer than",
            "no less than",
        ),
        "upper_bound": (
            "at most",
            "no more than",
            "not more than",
        ),
        "strict_lower_bound": (
            "greater than",
            "more than",
        ),
        "strict_upper_bound": (
            "less than",
            "fewer than",
        ),
        "exactness": ("exactly",),
        "exclusion": ("without",),
        "exclude": ("exclude",),
        "exception": ("except",),
        "conditional": ("if",),
        "negative_conditional": ("unless",),
        "alternative": ("otherwise",),
        "inclusion": ("include",),
        "universal_requirement": ("always",),
        "preference": (
            "prefer",
            "preferably",
        ),
    }

    _PHRASE_TO_CONSTRAINT: ClassVar[dict[str, str]] = {
        phrase: category
        for category, phrases in _CONSTRAINT_GROUPS.items()
        for phrase in phrases
    }

    _CONSTRAINT_PATTERN = re.compile(
        r"\b(?:"
        + "|".join(
            re.escape(phrase).replace(r"\ ", r"\s+")
            for phrase in sorted(
                _PHRASE_TO_CONSTRAINT,
                key=len,
                reverse=True,
            )
        )
        + r")\b",
        flags=re.IGNORECASE,
    )

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "constraint"

    def extract_constraints(
        self,
        prompt: str,
    ) -> list[str]:
        """Extract normalized constraint categories."""
        normalized_prompt = remove_filler_phrases(prompt.strip()).replace("’", "'")

        constraints = []

        for match in self._CONSTRAINT_PATTERN.finditer(normalized_prompt):
            phrase = " ".join(match.group().lower().split())

            category = self._PHRASE_TO_CONSTRAINT[phrase]

            constraints.append(category)

        return constraints

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Detect missing or introduced constraints."""
        start_time = perf_counter()
        issues = []

        original_constraints = self.extract_constraints(original_prompt)

        candidate_constraints = self.extract_constraints(candidate_prompt)

        original_counts = Counter(original_constraints)
        candidate_counts = Counter(candidate_constraints)

        missing_constraints = original_counts - candidate_counts

        added_constraints = candidate_counts - original_counts

        for constraint, count in missing_constraints.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="missing_constraint",
                    message=(
                        f"Constraint removed or modified ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    original_value=constraint,
                )
            )

        for constraint, count in added_constraints.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="added_constraint",
                    message=(
                        f"New or duplicated constraint "
                        f"detected ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    candidate_value=constraint,
                )
            )

        if (
            original_counts == candidate_counts
            and original_constraints != candidate_constraints
        ):
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="constraint_order_changed",
                    message=(
                        "The relative order of recognized constraints has changed."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
