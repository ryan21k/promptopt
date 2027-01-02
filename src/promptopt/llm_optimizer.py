"""LLM-powered prompt optimization engine."""

from time import perf_counter

from pydantic import ValidationError

from promptopt.optimizer import BaseOptimizer
from promptopt.prompts import OPTIMIZATION_SYSTEM_PROMPT
from promptopt.providers import BaseLLMProvider, ProviderError
from promptopt.schemas import (
    LLMOptimizationOutput,
    LLMRequestLimits,
    LLMResponse,
    OptimizationResult,
    ValidationResult,
)
from promptopt.tokenizer import BaseTokenizer
from promptopt.validators import BaseValidator


class LLMOptimizer(BaseOptimizer):
    """Optimize prompts using an interchangeable LLM provider."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        tokenizer: BaseTokenizer | None = None,
        system_prompt: str = OPTIMIZATION_SYSTEM_PROMPT,
        validator: BaseValidator | None = None,
        request_limits: LLMRequestLimits | None = None,
    ) -> None:
        super().__init__(
            tokenizer=tokenizer,
            validator=validator,
        )

        self.provider = provider
        self.system_prompt = system_prompt
        self.request_limits = request_limits

    def _fallback(
        self,
        prompt: str,
        start_time: float,
        reason: str,
        response: LLMResponse | None = None,
        validation: ValidationResult | None = None,
    ) -> OptimizationResult:
        metrics = self.tokenizer.compare(
            prompt,
            prompt,
        )

        latency_ms = (perf_counter() - start_time) * 1000

        return OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=prompt,
            metrics=metrics,
            strategy="llm",
            transformations=[],
            latency_ms=round(latency_ms, 4),
            llm_usage=(response.usage if response is not None else None),
            model=(
                response.model if response is not None else self.provider.model_name
            ),
            provider=(
                response.provider
                if response is not None
                else self.provider.provider_name
            ),
            fallback_reason=reason,
            validation=validation,
        )

    def optimize(self, prompt: str) -> OptimizationResult:
        """Optimize a prompt using the configured LLM provider."""

        start_time = perf_counter()

        # Avoid unnecessary provider calls.
        if not prompt.strip():
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason="empty_prompt",
            )

        # Generate an optimization candidate.
        try:
            if self.request_limits is None:
                response = self.provider.generate(
                    system_prompt=self.system_prompt,
                    user_prompt=prompt,
                )
            else:
                response = self.provider.generate_with_limits(
                    system_prompt=self.system_prompt,
                    user_prompt=prompt,
                    limits=self.request_limits,
                )

        except ProviderError as error:
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason=f"provider_error:{type(error).__name__}",
            )

        # Reject incomplete or interrupted generations.
        if response.finish_reason not in (None, "stop"):
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason="incomplete_response",
                response=response,
            )

        # Validate the structured response.
        try:
            parsed = LLMOptimizationOutput.model_validate_json(response.content)

        except ValidationError:
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason="invalid_response",
                response=response,
            )

        candidate = parsed.optimized_prompt

        # Reject empty optimization candidates.
        if not candidate.strip():
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason="empty_candidate",
                response=response,
            )

        # Compare original and optimized token consumption.
        metrics = self.tokenizer.compare(prompt, candidate)

        # Reject candidates that provide no token savings.
        if metrics.tokens_saved <= 0:
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason="no_token_savings",
                response=response,
            )

        validation = self._validate_candidate(
            prompt,
            candidate,
        )

        if not validation.is_valid:
            return self._fallback(
                prompt=prompt,
                start_time=start_time,
                reason=(f"validation_{validation.decision.value}"),
                response=response,
                validation=validation,
            )

        latency_ms = (perf_counter() - start_time) * 1000

        return OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=candidate,
            metrics=metrics,
            strategy="llm",
            transformations=["llm_rewrite"],
            latency_ms=round(latency_ms, 4),
            llm_usage=response.usage,
            model=response.model,
            provider=response.provider,
            fallback_reason=None,
            validation=validation,
        )
