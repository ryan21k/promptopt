"""Adaptive orchestration of prompt optimization strategies."""

from time import perf_counter

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    AdaptiveOptimizationResult,
    RoutingAction,
    RoutingDecision,
    RoutingReason,
    SelectionReason,
    TokenPricing,
)
from promptopt.analyzer import PromptAnalyzer
from promptopt.benefit_estimator import (
    OptimizationBenefitEstimator,
)
from promptopt.llm_optimizer import LLMOptimizer
from promptopt.optimizer import DeterministicOptimizer
from promptopt.providers import BaseLLMProvider
from promptopt.schemas import (
    OptimizationResult,
    ValidationResult,
)
from promptopt.strategy_selector import StrategySelector
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)
from promptopt.validators import (
    BaseValidator,
    CompositeValidator,
)


class AdaptiveOptimizer:
    """Select and execute resource-aware optimization strategies."""

    def __init__(
        self,
        config: AdaptiveConfig | None = None,
        tokenizer: BaseTokenizer | None = None,
        validator: BaseValidator | None = None,
        provider: BaseLLMProvider | None = None,
        pricing: TokenPricing | None = None,
    ) -> None:
        """Initialize the adaptive optimization pipeline."""

        self.config = config if config is not None else AdaptiveConfig()

        self.tokenizer = tokenizer if tokenizer is not None else TiktokenTokenizer()

        self.validator = validator if validator is not None else CompositeValidator()

        self.provider = provider

        self.local_optimizer = DeterministicOptimizer(
            tokenizer=self.tokenizer,
            validator=self.validator,
        )

        self.analyzer = PromptAnalyzer(
            tokenizer=self.tokenizer,
        )

        self.estimator = OptimizationBenefitEstimator(
            config=self.config,
            tokenizer=self.tokenizer,
            pricing=pricing,
        )

        self.selector = StrategySelector(
            config=self.config,
        )

    def optimize(
        self,
        prompt: str,
    ) -> AdaptiveOptimizationResult:
        """Optimize a prompt using adaptive strategy selection."""

        start_time = perf_counter()

        # Step 1: Establish the best local baseline.
        local_result = self.local_optimizer.optimize(prompt)

        baseline_prompt = local_result.optimized_prompt

        # Preflight failures must never trigger a provider request.
        analysis = None
        routing_error_type = None
        request_limits = self.config.request_limits
        try:
            analysis = self.analyzer.analyze(baseline_prompt)
            if not baseline_prompt.strip():
                decision = RoutingDecision(
                    action=RoutingAction.KEEP_LOCAL,
                    reason=RoutingReason.EMPTY_PROMPT,
                )
            else:
                capabilities = {
                    "provider_available": self.provider is not None,
                    "provider_supports_limits": (
                        self.provider is not None
                        and self.provider.supports_request_limits
                    ),
                }
                decision = self.selector.select(analysis, **capabilities)
                if decision.reason == RoutingReason.ESTIMATE_UNAVAILABLE:
                    estimate = self.estimator.estimate(baseline_prompt)
                    decision = self.selector.select(analysis, estimate, **capabilities)
        except Exception as error:  # noqa: BLE001
            routing_error_type = type(error).__name__
            decision = RoutingDecision(
                action=RoutingAction.KEEP_LOCAL,
                reason=(
                    RoutingReason.ANALYSIS_FAILED
                    if analysis is None
                    else RoutingReason.ESTIMATION_FAILED
                ),
            )

        selection_reason = SelectionReason.LOCAL_ROUTE

        llm_attempted = False
        llm_result = None
        final_validation = None
        llm_error_type = None

        # Step 5: Execute the LLM only when justified.
        if decision.should_call_llm and self.provider is not None:
            llm_attempted = True

            try:
                llm_optimizer = LLMOptimizer(
                    provider=self.provider,
                    tokenizer=self.tokenizer,
                    validator=self.validator,
                    request_limits=request_limits,
                )

                llm_result = llm_optimizer.optimize(baseline_prompt)

                (
                    selection_reason,
                    final_validation,
                ) = self._evaluate_llm_result(
                    original_prompt=prompt,
                    local_result=local_result,
                    llm_result=llm_result,
                )

            except Exception as error:  # noqa: BLE001
                selection_reason = SelectionReason.LLM_ERROR
                llm_error_type = type(error).__name__

        # Step 6: Preserve the execution and resource history.
        return AdaptiveOptimizationResult(
            local_result=local_result,
            analysis=analysis,
            routing_decision=decision,
            selection_reason=selection_reason,
            expected_uses=self.config.expected_uses,
            llm_attempted=llm_attempted,
            llm_result=llm_result,
            final_validation=final_validation,
            llm_error_type=llm_error_type,
            routing_error_type=routing_error_type,
            policy=self.config,
            latency_ms=round(
                (perf_counter() - start_time) * 1000,
                4,
            ),
        )

    def _evaluate_llm_result(
        self,
        original_prompt: str,
        local_result: OptimizationResult,
        llm_result: OptimizationResult,
    ) -> tuple[
        SelectionReason,
        ValidationResult | None,
    ]:
        """Evaluate whether the LLM result should replace the baseline."""

        # Known budget violations take precedence, including rejected candidates.
        usage = llm_result.llm_usage
        actual_overhead = usage.total_tokens if usage is not None else None
        token_budget = self.config.max_estimated_overhead_tokens
        if (
            token_budget is not None
            and actual_overhead is not None
            and actual_overhead > token_budget
        ):
            return SelectionReason.LLM_TOKEN_BUDGET_EXCEEDED, None

        output_budget = self.config.max_llm_output_tokens
        if (
            output_budget is not None
            and usage is not None
            and usage.output_tokens is not None
            and usage.output_tokens > output_budget
        ):
            return SelectionReason.LLM_OUTPUT_BUDGET_EXCEEDED, None

        cost_budget = self.config.max_estimated_cost_usd
        if (
            cost_budget is not None
            and usage is not None
            and usage.cost_usd is not None
            and usage.cost_usd > cost_budget
        ):
            return SelectionReason.LLM_COST_BUDGET_EXCEEDED, None

        if not llm_result.was_optimized or llm_result.validation_passed is not True:
            return SelectionReason.LLM_NOT_OPTIMIZED, None
        if usage is None or actual_overhead is None:
            return SelectionReason.LLM_USAGE_UNKNOWN, None
        if cost_budget is not None and usage.cost_usd is None:
            return SelectionReason.LLM_COST_UNKNOWN, None

        incremental_savings = (
            local_result.metrics.optimized_tokens - llm_result.metrics.optimized_tokens
        )

        projected_incremental_net = (
            incremental_savings * self.config.expected_uses - actual_overhead
        )

        if (
            incremental_savings <= 0
            or projected_incremental_net < self.config.min_expected_net_tokens_saved
        ):
            return SelectionReason.LLM_NO_NET_BENEFIT, None

        # Validate the complete transformation against the
        # original prompt, not merely the intermediate result.
        validation = self.validator.validate(
            original_prompt,
            llm_result.optimized_prompt,
        )

        if not isinstance(validation, ValidationResult):
            return (
                SelectionReason.LLM_REVALIDATION_FAILED,
                None,
            )

        if not validation.is_valid:
            return (
                SelectionReason.LLM_REVALIDATION_FAILED,
                validation,
            )

        return SelectionReason.LLM_SELECTED, validation
