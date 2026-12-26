from abc import ABC, abstractmethod
from time import perf_counter

from promptopt.rules import normalize_whitespace, remove_filler_phrases
from promptopt.schemas import OptimizationResult
from promptopt.tokenizer import BaseTokenizer, TiktokenTokenizer


class BaseOptimizer(ABC):
    """Abstract interface for optimization strategies."""

    def __init__(self, tokenizer: BaseTokenizer | None = None) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else TiktokenTokenizer()

    @abstractmethod
    def optimize(self, prompt: str) -> OptimizationResult:
        """Optimize a user prompt."""
        raise NotImplementedError


class DeterministicOptimizer(BaseOptimizer):
    """Optimize prompts using deterministic rules."""

    def optimize(self, prompt: str) -> OptimizationResult:
        """Apply conservative token-reduction rules."""

        start_time = perf_counter()
        candidate = prompt
        transformations: list[str] = []

        rules = (
            ("normalize_whitespace", normalize_whitespace),
            ("remove_filler_phrases", remove_filler_phrases),
        )

        for rule_name, rule_function in rules:
            updated = rule_function(candidate)

            if updated != candidate:
                candidate = updated
                transformations.append(rule_name)

        metrics = self.tokenizer.compare(prompt, candidate)

        # Reject transformations without token savings.
        if metrics.tokens_saved <= 0:
            candidate = prompt
            transformations = []

            metrics = self.tokenizer.compare(prompt, prompt)

        latency_ms = (perf_counter() - start_time) * 1000

        return OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=candidate,
            metrics=metrics,
            strategy="deterministic",
            transformations=transformations,
            latency_ms=round(latency_ms, 4),
        )
