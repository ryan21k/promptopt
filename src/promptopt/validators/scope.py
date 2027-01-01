"""Constraint scope preservation for prompt rewrites."""

import re
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from typing import ClassVar

from promptopt.rules import remove_filler_phrases
from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator
from promptopt.validators.normalization import TextNormalizer


@dataclass(frozen=True, slots=True)
class ConstraintScope:
    """A constraint and its surrounding scope evidence."""

    constraint: str
    left_context: tuple[str, ...]
    right_context: tuple[str, ...]


class ConstraintScopeValidator(BaseValidator):
    """Detect potentially changed constraint associations."""

    _CONSTRAINT_GROUPS: ClassVar[dict[str, tuple[str, ...]]] = {
        "prohibition": (
            "do not",
            "must not",
        ),
        "absolute_prohibition": ("never",),
        "inability": ("cannot",),
        "negative_recommendation": ("should not",),
        "negation": ("not",),
        "negative_quantity": ("no",),
        "exclusivity": ("only",),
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
        "recommendation": ("should",),
        "lower_bound": ("at least",),
        "upper_bound": ("at most",),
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
        "exception": ("except",),
        "conditional": ("if",),
        "negative_conditional": ("unless",),
        "universal_requirement": ("always",),
    }

    _PHRASE_TO_CONSTRAINT: ClassVar[dict[str, str]] = {
        phrase: constraint
        for constraint, phrases in _CONSTRAINT_GROUPS.items()
        for phrase in phrases
    }

    _CONSTRAINT_PATTERN = re.compile(
        r"(?<!\w)(?:"
        + "|".join(
            re.escape(phrase)
            for phrase in sorted(
                _PHRASE_TO_CONSTRAINT,
                key=len,
                reverse=True,
            )
        )
        + r")(?!\w)"
    )

    # Avoid splitting decimal numbers and version numbers.
    _CLAUSE_PATTERN = re.compile(
        r"(?<!\d)\.(?!\d)"
        r"|\.(?=\s|$)"
        r"|[!?;]"
        r"|[\r\n]+"
    )

    _TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)*|\w+")

    _STOP_WORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "a",
            "an",
            "the",
            "please",
            "kindly",
            "you",
            "your",
            "we",
            "our",
            "i",
            "my",
            "to",
            "of",
            "be",
            "is",
            "are",
        }
    )

    # These constraints depend strongly on their position.
    _POSITION_SENSITIVE: ClassVar[frozenset[str]] = frozenset(
        {
            "exclusivity",
            "exclusion",
            "exception",
            "conditional",
            "negative_conditional",
        }
    )

    def __init__(
        self,
        context_window: int = 5,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        if context_window < 1:
            raise ValueError("Context window must be positive.")

        self.context_window = context_window

        self.normalizer = normalizer if normalizer is not None else TextNormalizer()

    @property
    def name(self) -> str:
        return "constraint_scope"

    def _tokenize_context(
        self,
        text: str,
    ) -> list[str]:
        """Extract relevant context words."""

        return [
            token
            for token in self._TOKEN_PATTERN.findall(text)
            if token not in self._STOP_WORDS
        ]

    def extract_scopes(
        self,
        text: str,
    ) -> list[ConstraintScope]:
        """Extract constraints and local scope evidence."""

        scopes: list[ConstraintScope] = []

        # Split before normalization so newlines are retained
        # as potential clause boundaries.
        for raw_clause in self._CLAUSE_PATTERN.split(
            remove_filler_phrases(text.strip())
        ):
            clause = self.normalizer.normalize(raw_clause)

            if not clause:
                continue

            matches = list(self._CONSTRAINT_PATTERN.finditer(clause))

            for index, match in enumerate(matches):
                constraint = self._PHRASE_TO_CONSTRAINT[match.group()]

                previous_end = matches[index - 1].end() if index > 0 else 0

                next_start = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(clause)
                )

                left_tokens = self._tokenize_context(
                    clause[previous_end : match.start()]
                )

                right_tokens = self._tokenize_context(clause[match.end() : next_start])

                left_context = tuple(left_tokens[-self.context_window :])

                right_context = tuple(right_tokens[: self.context_window])

                # Most constraints primarily modify the
                # following action, quantity, or object.
                if constraint not in self._POSITION_SENSITIVE and right_context:
                    left_context = ()

                scopes.append(
                    ConstraintScope(
                        constraint=constraint,
                        left_context=left_context,
                        right_context=right_context,
                    )
                )

        return scopes

    @staticmethod
    def _describe_scope(
        scope: ConstraintScope,
    ) -> str:
        left = " ".join(scope.left_context)
        right = " ".join(scope.right_context)

        return (f"{left} [{scope.constraint}] {right}").strip()

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Check whether constraint associations changed."""

        start_time = perf_counter()
        issues: list[ValidationIssue] = []

        original_scopes = Counter(self.extract_scopes(original_prompt))

        candidate_scopes = Counter(self.extract_scopes(candidate_prompt))

        removed = original_scopes - candidate_scopes
        added = candidate_scopes - original_scopes

        removed_groups: dict[str, list[ConstraintScope]] = {}

        added_groups: dict[str, list[ConstraintScope]] = {}

        for scope, count in removed.items():
            removed_groups.setdefault(
                scope.constraint,
                [],
            ).extend([scope] * count)

        for scope, count in added.items():
            added_groups.setdefault(
                scope.constraint,
                [],
            ).extend([scope] * count)

        # Compare changed associations for constraints
        # present in both prompts. Missing or added
        # constraints remain the responsibility of the
        # original ConstraintValidator.
        shared_constraints = removed_groups.keys() & added_groups.keys()

        for constraint in sorted(shared_constraints):
            original_values = removed_groups[constraint]
            candidate_values = added_groups[constraint]

            original_description = "; ".join(
                self._describe_scope(scope) for scope in original_values
            )

            candidate_description = "; ".join(
                self._describe_scope(scope) for scope in candidate_values
            )

            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="constraint_scope_changed",
                    message=(
                        f"The context associated with "
                        f"'{constraint}' changed. "
                        "Constraint scope may not "
                        "have been preserved."
                    ),
                    severity=ValidationSeverity.WARNING,
                    original_value=original_description,
                    candidate_value=candidate_description,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
