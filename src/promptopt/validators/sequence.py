"""Sequence-aware validation for prompt rewrites."""

import re
from collections import Counter
from difflib import SequenceMatcher
from time import perf_counter

from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator
from promptopt.validators.normalization import TextNormalizer


class SequenceValidator(BaseValidator):
    """Detect potentially unsafe changes in word order."""

    _WORD_PATTERN = re.compile(r"\w+")

    _DIRECTION_PATTERN = re.compile(
        r"\b(translate|convert|transfer|move|copy|send|"
        r"migrate|export|import)\s+"
        r"([^.!?;]+?)\s+to\s+([^.!?;]+)"
    )

    _FROM_TO_PATTERN = re.compile(r"\bfrom\s+([^.!?;]+?)\s+to\s+([^.!?;]+)")

    _REPLACE_PATTERN = re.compile(
        r"\breplace\s+([^.!?;]+?)"
        r"\s+with\s+([^.!?;]+)"
    )

    _ALGORITHM_NAME_PATTERN = re.compile(r"\b(?:breadth|depth)[ -]first\s+search\b")

    _ORDER_PATTERN = re.compile(
        r"\b(first|then|before|after|"
        r"followed by|subsequently|finally)\b"
    )

    _UNORDERED_LIST_PATTERN = re.compile(
        r"^(include|list|mention|cover)\s+"
        r"([\w-]+)\s+and\s+([\w-]+)[.!?]?$"
    )

    def __init__(
        self,
        reorder_threshold: float = 0.85,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        if not 0.0 < reorder_threshold <= 1.0:
            raise ValueError("Reorder threshold must be in (0, 1].")

        self.reorder_threshold = reorder_threshold

        self.normalizer = normalizer if normalizer is not None else TextNormalizer()

    @property
    def name(self) -> str:
        return "sequence"

    def tokenize(self, text: str) -> list[str]:
        """Return normalized tokens while retaining order."""

        normalized = self.normalizer.normalize(text)

        return self._WORD_PATTERN.findall(normalized)

    @staticmethod
    def sequence_similarity(
        original_tokens: list[str],
        candidate_tokens: list[str],
    ) -> float:
        """Calculate ordered token similarity."""

        return SequenceMatcher(
            None,
            original_tokens,
            candidate_tokens,
            autojunk=False,
        ).ratio()

    @staticmethod
    def _normalize_endpoint(text: str) -> str:
        """Normalize whitespace around relationship endpoints."""

        return re.sub(r"\s+", " ", text).strip()

    def extract_relationships(
        self,
        text: str,
    ) -> list[tuple[str, str, str]]:
        """Extract simple directional relationships."""

        normalized = self.normalizer.normalize(text)
        relationships = []

        for match in self._FROM_TO_PATTERN.finditer(normalized):
            relationships.append(
                (
                    "from_to",
                    self._normalize_endpoint(match.group(1)),
                    self._normalize_endpoint(match.group(2)),
                )
            )

        for match in self._DIRECTION_PATTERN.finditer(normalized):
            action, source, destination = match.groups()

            # Explicit from/to relationships are handled above.
            if re.search(r"\bfrom\b", source):
                continue

            relationships.append(
                (
                    action,
                    self._normalize_endpoint(source),
                    self._normalize_endpoint(destination),
                )
            )

        for match in self._REPLACE_PATTERN.finditer(normalized):
            relationships.append(
                (
                    "replace",
                    self._normalize_endpoint(match.group(1)),
                    self._normalize_endpoint(match.group(2)),
                )
            )

        return relationships

    def _is_unordered_list_reordering(
        self,
        original: str,
        candidate: str,
    ) -> bool:
        """Recognize simple two-item unordered lists."""

        original_match = self._UNORDERED_LIST_PATTERN.fullmatch(
            self.normalizer.normalize(original)
        )

        candidate_match = self._UNORDERED_LIST_PATTERN.fullmatch(
            self.normalizer.normalize(candidate)
        )

        if original_match is None or candidate_match is None:
            return False

        original_action, *original_items = original_match.groups()
        candidate_action, *candidate_items = candidate_match.groups()

        return original_action == candidate_action and Counter(
            original_items
        ) == Counter(candidate_items)

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Validate directional relationships and token order."""

        start_time = perf_counter()
        issues: list[ValidationIssue] = []

        original_tokens = self.tokenize(original_prompt)
        candidate_tokens = self.tokenize(candidate_prompt)

        if original_tokens == candidate_tokens:
            return self._build_result(
                start_time=start_time,
                issues=issues,
            )

        original_relationships = Counter(self.extract_relationships(original_prompt))

        candidate_relationships = Counter(self.extract_relationships(candidate_prompt))

        # Compare removed relationships with newly added ones.
        removed = original_relationships - candidate_relationships
        added = candidate_relationships - original_relationships

        for action, source, destination in removed:
            reversed_relationship = (
                action,
                destination,
                source,
            )

            if source != destination and reversed_relationship in added:
                issues.append(
                    ValidationIssue(
                        validator=self.name,
                        code="direction_reversed",
                        message=(
                            "A directional relationship appears to have been reversed."
                        ),
                        severity=ValidationSeverity.ERROR,
                        original_value=(f"{action}: {source} -> {destination}"),
                        candidate_value=(f"{action}: {destination} -> {source}"),
                    )
                )

        # Check explicit ordering markers.
        normalized_original = self.normalizer.normalize(original_prompt)
        normalized_candidate = self.normalizer.normalize(candidate_prompt)

        # Algorithm names are not ordering instructions; exclude them only
        # from marker extraction, not from full token comparison.
        original_markers = self._ORDER_PATTERN.findall(
            self._ALGORITHM_NAME_PATTERN.sub(" ", normalized_original)
        )
        candidate_markers = self._ORDER_PATTERN.findall(
            self._ALGORITHM_NAME_PATTERN.sub(" ", normalized_candidate)
        )

        same_vocabulary = Counter(original_tokens) == Counter(candidate_tokens)

        if original_markers:
            if Counter(original_markers) != Counter(candidate_markers):
                issues.append(
                    ValidationIssue(
                        validator=self.name,
                        code="ordering_markers_changed",
                        message=("Explicit ordering markers changed."),
                        severity=ValidationSeverity.WARNING,
                    )
                )

            else:
                order_score = self.sequence_similarity(
                    original_tokens,
                    candidate_tokens,
                )

                if same_vocabulary or order_score < self.reorder_threshold:
                    issues.append(
                        ValidationIssue(
                            validator=self.name,
                            code="explicit_order_changed",
                            message=(
                                "Token sequence changed in a prompt "
                                "containing explicit ordering instructions."
                            ),
                            severity=ValidationSeverity.WARNING,
                            original_value=normalized_original,
                            candidate_value=normalized_candidate,
                        )
                    )

        # Detect suspicious reorderings with identical vocabulary.
        if (
            same_vocabulary
            and not self._is_unordered_list_reordering(
                original_prompt,
                candidate_prompt,
            )
            and not issues
        ):
            score = self.sequence_similarity(
                original_tokens,
                candidate_tokens,
            )

            if score < self.reorder_threshold:
                issues.append(
                    ValidationIssue(
                        validator=self.name,
                        code="suspicious_token_reordering",
                        message=(
                            "Identical vocabulary was substantially "
                            "reordered, potentially changing intent."
                        ),
                        severity=ValidationSeverity.WARNING,
                    )
                )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
