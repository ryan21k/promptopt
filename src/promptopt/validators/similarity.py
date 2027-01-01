"""Lexical similarity validation for optimized prompts."""

import re
from collections import Counter
from math import sqrt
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


class SimilarityValidator(BaseValidator):
    """Measure lexical information preservation."""

    _WORD_PATTERN = re.compile(r"\w+")

    _STOP_WORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "a",
            "an",
            "the",
            "please",
            "could",
            "would",
            "can",
            "you",
            "me",
            "i",
            "my",
            "we",
            "our",
            "to",
            "of",
            "in",
            "on",
            "for",
            "and",
            "is",
            "are",
            "was",
            "were",
            "be",
            "it",
            "that",
            "this",
            "with",
        }
    )

    def __init__(
        self,
        accept_threshold: float = 0.80,
        reject_threshold: float = 0.50,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        """Initialize lexical similarity validation."""

        if not 0 <= reject_threshold < accept_threshold <= 1:
            raise ValueError(
                "Thresholds must satisfy 0 <= reject_threshold < accept_threshold <= 1."
            )

        self.accept_threshold = accept_threshold
        self.reject_threshold = reject_threshold

        self.normalizer = normalizer if normalizer is not None else TextNormalizer()

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "similarity"

    def tokenize(self, prompt: str) -> list[str]:
        """Extract normalized meaningful words."""
        words = self._WORD_PATTERN.findall(prompt.lower())

        return [word for word in words if word not in self._STOP_WORDS]

    @staticmethod
    def jaccard_similarity(
        original: list[str],
        candidate: list[str],
    ) -> float:
        """Calculate word-set overlap."""
        original_set = set(original)
        candidate_set = set(candidate)

        union = original_set | candidate_set

        if not union:
            return 1.0

        intersection = original_set & candidate_set

        return len(intersection) / len(union)

    @staticmethod
    def cosine_similarity(
        original: list[str],
        candidate: list[str],
    ) -> float:
        """Calculate word-frequency vector similarity."""
        if not original and not candidate:
            return 1.0

        if not original or not candidate:
            return 0.0

        original_counts = Counter(original)
        candidate_counts = Counter(candidate)

        dot_product = sum(
            count * candidate_counts[word] for word, count in original_counts.items()
        )

        original_norm = sqrt(sum(count**2 for count in original_counts.values()))

        candidate_norm = sqrt(sum(count**2 for count in candidate_counts.values()))

        return min(
            1.0,
            dot_product / (original_norm * candidate_norm),
        )

    @staticmethod
    def word_coverage(
        original: list[str],
        candidate: list[str],
    ) -> float:
        """Measure original word occurrence preservation."""
        if not original:
            return 1.0 if not candidate else 0.0

        original_counts = Counter(original)
        candidate_counts = Counter(candidate)

        preserved_counts = original_counts & candidate_counts

        return sum(preserved_counts.values()) / len(original)

    def calculate_similarity(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> float:
        """Calculate the combined lexical similarity score."""
        normalized_original = self.normalizer.normalize(
            remove_filler_phrases(original_prompt.strip())
        )

        normalized_candidate = self.normalizer.normalize(
            remove_filler_phrases(candidate_prompt.strip())
        )

        original = self.tokenize(normalized_original)
        candidate = self.tokenize(normalized_candidate)

        jaccard = self.jaccard_similarity(original, candidate)
        cosine = self.cosine_similarity(original, candidate)
        coverage = self.word_coverage(original, candidate)

        score = 0.20 * jaccard + 0.30 * cosine + 0.50 * coverage

        return min(1.0, max(0.0, score))

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Detect substantial lexical information loss."""
        start_time = perf_counter()
        issues = []

        score = self.calculate_similarity(
            original_prompt,
            candidate_prompt,
        )

        if original_prompt.strip() and not candidate_prompt.strip():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="empty_similarity_candidate",
                    message="A nonempty prompt became empty.",
                    severity=ValidationSeverity.ERROR,
                )
            )

        elif (
            original_prompt != candidate_prompt
            and not self.tokenize(original_prompt)
            and not self.tokenize(candidate_prompt)
        ):
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="insufficient_lexical_evidence",
                    message=(
                        "No meaningful words remain for reliable lexical comparison."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

        elif score < self.reject_threshold:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="low_lexical_similarity",
                    message=(
                        f"Lexical similarity {score:.4f} "
                        f"is below the rejection threshold "
                        f"{self.reject_threshold:.2f}."
                    ),
                    severity=ValidationSeverity.ERROR,
                )
            )

        elif score < self.accept_threshold:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="uncertain_lexical_similarity",
                    message=(
                        f"Lexical similarity {score:.4f} "
                        f"is below the acceptance threshold "
                        f"{self.accept_threshold:.2f}."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
            similarity_score=score,
        )
