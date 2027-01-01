"""Modifier and requirement preservation validation."""

import re
from collections import Counter
from time import perf_counter
from typing import ClassVar

from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator
from promptopt.validators.normalization import TextNormalizer


class ModifierValidator(BaseValidator):
    """Detect missing or introduced task requirements."""

    _MODIFIER_GROUPS: ClassVar[dict[str, tuple[str, ...]]] = {
        # Uniqueness
        "distinct": (
            "distinct",
            "unique",
            "duplicate-free",
            "without duplicates",
        ),
        # Ordering
        "sorted": ("sorted",),
        "unsorted": ("unsorted",),
        "ascending": ("ascending",),
        "descending": ("descending",),
        "chronological": (
            "chronological",
            "chronologically",
        ),
        "reverse_chronological": (
            "reverse chronological",
            "reverse-chronological",
        ),
        # Tone
        "professional": ("professional",),
        "formal": ("formal",),
        "informal": ("informal",),
        "casual": ("casual",),
        "friendly": ("friendly",),
        "persuasive": ("persuasive",),
        "neutral": ("neutral",),
        "objective": ("objective",),
        # Audience
        "beginner_friendly": (
            "beginner-friendly",
            "beginner friendly",
            "for beginners",
        ),
        "advanced": ("advanced",),
        "intermediate": ("intermediate",),
        "technical": ("technical",),
        "nontechnical": (
            "nontechnical",
            "non-technical",
        ),
        # Performance
        "efficient": ("efficient",),
        "optimized": ("optimized",),
        "real_time": ("real-time", "real time"),
        "low_latency": (
            "low-latency",
            "low latency",
        ),
        "memory_efficient": (
            "memory-efficient",
            "memory efficient",
        ),
        "scalable": ("scalable",),
        # Security
        "secure": ("secure",),
        "encrypted": ("encrypted",),
        "authenticated": ("authenticated",),
        "authorized": ("authorized",),
        "read_only": ("read-only", "read only"),
        "write_only": ("write-only", "write only"),
        "immutable": ("immutable",),
        "mutable": ("mutable",),
        # Completeness and presentation
        "comprehensive": ("comprehensive",),
        "detailed": ("detailed",),
        "concise": ("concise", "brief"),
        "step_by_step": (
            "step-by-step",
            "step by step",
        ),
        "complete": ("complete",),
        "partial": ("partial",),
        "verbatim": ("verbatim",),
        "reproducible": ("reproducible",),
        # Complexity
        "worst_case": ("worst-case", "worst case"),
        "best_case": ("best-case", "best case"),
        "average_case": (
            "average-case",
            "average case",
        ),
        "amortized": ("amortized",),
        # Data properties
        "positive": ("positive",),
        "negative": ("negative",),
        "nonnegative": (
            "nonnegative",
            "non-negative",
        ),
        "nonzero": ("nonzero", "non-zero"),
        "empty": ("empty",),
        "nonempty": ("nonempty", "non-empty"),
        "valid": ("valid",),
        "invalid": ("invalid",),
        "random": ("random", "randomized"),
        "deterministic": ("deterministic",),
        "case_sensitive": (
            "case-sensitive",
            "case sensitive",
        ),
        "case_insensitive": (
            "case-insensitive",
            "case insensitive",
        ),
        # Computational requirements
        "time_complexity": ("time complexity",),
        "space_complexity": ("space complexity",),
        "time_and_space_complexity": (
            "time and space complexity",
            "space and time complexity",
        ),
        "memory_usage": ("memory usage",),
        "execution_time": ("execution time",),
        # Privacy
        "anonymous": ("anonymous",),
        "confidential": ("confidential",),
        "private": ("private",),
        "public": ("public",),
        # Cost
        "affordable": (
            "affordable",
            "inexpensive",
            "low-cost",
            "low cost",
        ),
        "free": (
            "free",
            "no-cost",
            "no cost",
        ),
        # Evidence quality
        "peer_reviewed": (
            "peer-reviewed",
            "peer reviewed",
        ),
        "verified": ("verified",),
        "unverified": ("unverified",),
        "current": ("current", "up-to-date"),
        "historical": ("historical",),
        # Compatibility and deployment
        "cross_platform": (
            "cross-platform",
            "cross platform",
        ),
        "offline": ("offline",),
        "online": ("online",),
        "local": ("local",),
        "remote": ("remote",),
        "open_source": (
            "open-source",
            "open source",
        ),
        "proprietary": ("proprietary",),
        # Dietary requirements
        "vegetarian": ("vegetarian",),
        "vegan": ("vegan",),
        "gluten_free": (
            "gluten-free",
            "gluten free",
        ),
        "dairy_free": (
            "dairy-free",
            "dairy free",
        ),
    }

    _PHRASE_TO_MODIFIER: ClassVar[dict[str, str]] = {
        phrase: modifier
        for modifier, phrases in _MODIFIER_GROUPS.items()
        for phrase in phrases
    }

    _MODIFIER_PATTERN = re.compile(
        r"(?<!\w)(?:"
        + "|".join(
            re.escape(phrase)
            for phrase in sorted(
                _PHRASE_TO_MODIFIER,
                key=len,
                reverse=True,
            )
        )
        + r")(?!\w)"
    )

    def __init__(
        self,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        self.normalizer = normalizer if normalizer is not None else TextNormalizer()

    @property
    def name(self) -> str:
        return "modifier"

    def extract_modifiers(
        self,
        text: str,
    ) -> list[str]:
        """Extract canonical modifiers from prompt text."""

        normalized = self.normalizer.normalize(text)

        modifiers = []

        for match in self._MODIFIER_PATTERN.finditer(normalized):
            modifier = self._PHRASE_TO_MODIFIER[match.group()]

            # Expand compound complexity requirements.
            if modifier == "time_and_space_complexity":
                modifiers.extend(
                    [
                        "time_complexity",
                        "space_complexity",
                    ]
                )
            else:
                modifiers.append(modifier)

        return modifiers

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Check whether task modifiers were preserved."""

        start_time = perf_counter()
        issues: list[ValidationIssue] = []

        original_modifiers = Counter(self.extract_modifiers(original_prompt))

        candidate_modifiers = Counter(self.extract_modifiers(candidate_prompt))

        missing = original_modifiers - candidate_modifiers

        added = candidate_modifiers - original_modifiers

        for modifier, count in missing.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="missing_modifier",
                    message=(
                        f"Potential requirement '{modifier}' "
                        f"was removed or changed "
                        f"({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    original_value=modifier,
                )
            )

        for modifier, count in added.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="added_modifier",
                    message=(
                        f"Potential requirement '{modifier}' "
                        f"was introduced "
                        f"({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.WARNING,
                    candidate_value=modifier,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
