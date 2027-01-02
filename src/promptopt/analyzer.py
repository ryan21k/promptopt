"""Deterministic prompt analysis for adaptive optimization."""

from promptopt.adaptive_schemas import (
    PromptAnalysis,
    PromptComplexity,
)
from promptopt.rules import contains_sensitive_structure
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)
from promptopt.validators import ConstraintValidator


class PromptAnalyzer:
    """Extract prompt characteristics without external API calls."""

    MEDIUM_TOKEN_THRESHOLD = 128
    HIGH_TOKEN_THRESHOLD = 512

    MEDIUM_CONSTRAINT_THRESHOLD = 2
    HIGH_CONSTRAINT_THRESHOLD = 5

    HIGH_LINE_THRESHOLD = 8

    def __init__(
        self,
        tokenizer: BaseTokenizer | None = None,
    ) -> None:
        """Initialize the analyzer with a configurable tokenizer."""

        self.tokenizer = tokenizer if tokenizer is not None else TiktokenTokenizer()

        self._constraint_validator = ConstraintValidator()

    def classify_complexity(
        self,
        token_count: int,
        constraint_count: int,
        line_count: int,
        has_sensitive_structure: bool,
    ) -> PromptComplexity:
        """Estimate prompt complexity using deterministic rules."""

        if (
            token_count >= self.HIGH_TOKEN_THRESHOLD
            or constraint_count >= self.HIGH_CONSTRAINT_THRESHOLD
            or line_count >= self.HIGH_LINE_THRESHOLD
        ):
            return PromptComplexity.HIGH

        if (
            token_count >= self.MEDIUM_TOKEN_THRESHOLD
            or constraint_count >= self.MEDIUM_CONSTRAINT_THRESHOLD
            or has_sensitive_structure
        ):
            return PromptComplexity.MEDIUM

        return PromptComplexity.LOW

    def analyze(
        self,
        prompt: str,
    ) -> PromptAnalysis:
        """Analyze a prompt without modifying its contents."""

        token_count = self.tokenizer.count_tokens(prompt)

        character_count = len(prompt)

        word_count = len(prompt.split())

        line_count = len(prompt.splitlines())

        constraints = self._constraint_validator.extract_constraints(prompt)

        constraint_count = len(constraints)

        sensitive_structure = contains_sensitive_structure(prompt)

        complexity = self.classify_complexity(
            token_count=token_count,
            constraint_count=constraint_count,
            line_count=line_count,
            has_sensitive_structure=sensitive_structure,
        )

        return PromptAnalysis(
            token_count=token_count,
            character_count=character_count,
            word_count=word_count,
            line_count=line_count,
            constraint_count=constraint_count,
            has_sensitive_structure=sensitive_structure,
            complexity=complexity,
        )
