"""Resource estimation for adaptive prompt optimization."""

import json

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    OptimizationEstimate,
    TokenPricing,
)
from promptopt.prompts import OPTIMIZATION_SYSTEM_PROMPT
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)


class OptimizationBenefitEstimator:
    """Estimate the incremental benefit of LLM optimization."""

    INPUT_BUFFER_TOKENS = 64
    OUTPUT_BUFFER_TOKENS = 16

    def __init__(
        self,
        config: AdaptiveConfig | None = None,
        tokenizer: BaseTokenizer | None = None,
        pricing: TokenPricing | None = None,
    ) -> None:
        """Initialize the benefit estimator."""

        self.config = config if config is not None else AdaptiveConfig()

        self.tokenizer = tokenizer if tokenizer is not None else TiktokenTokenizer()

        self.pricing = pricing

        self._system_prompt_tokens = self.tokenizer.count_tokens(
            OPTIMIZATION_SYSTEM_PROMPT
        )

        self._response_envelope_tokens = self.tokenizer.count_tokens(
            json.dumps({"optimized_prompt": ""})
        )

    def estimate(
        self,
        baseline_prompt: str,
    ) -> OptimizationEstimate:
        """Estimate additional LLM optimization savings."""

        baseline_tokens = self.tokenizer.count_tokens(baseline_prompt)

        estimated_reduction = int(
            baseline_tokens * self.config.expected_compression_ratio
        )

        estimated_candidate_tokens = baseline_tokens - estimated_reduction

        if baseline_tokens > 0:
            estimated_candidate_tokens = max(
                1,
                estimated_candidate_tokens,
            )

        estimated_input_tokens = (
            baseline_tokens + self._system_prompt_tokens + self.INPUT_BUFFER_TOKENS
        )

        estimated_output_tokens = (
            estimated_candidate_tokens
            + self._response_envelope_tokens
            + self.OUTPUT_BUFFER_TOKENS
        )

        estimated_overhead_tokens = estimated_input_tokens + estimated_output_tokens

        estimated_cost_usd = self._estimate_cost(
            input_tokens=estimated_input_tokens,
            output_tokens=estimated_output_tokens,
        )

        return OptimizationEstimate(
            baseline_tokens=baseline_tokens,
            estimated_candidate_tokens=(estimated_candidate_tokens),
            estimated_overhead_tokens=(estimated_overhead_tokens),
            expected_uses=self.config.expected_uses,
            estimated_cost_usd=estimated_cost_usd,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
        )

    def _estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
    ) -> float | None:
        """Estimate the monetary cost of one optimization call."""

        if self.pricing is None:
            return None

        input_cost = input_tokens * self.pricing.input_cost_per_million

        output_cost = output_tokens * self.pricing.output_cost_per_million

        return (input_cost + output_cost) / 1_000_000
