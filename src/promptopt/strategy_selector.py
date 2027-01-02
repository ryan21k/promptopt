"""Adaptive optimization strategy selection."""

from promptopt.adaptive_schemas import (
    AdaptiveConfig,
    OptimizationEstimate,
    PromptAnalysis,
    RoutingAction,
    RoutingDecision,
    RoutingReason,
)


class StrategySelector:
    """Select an optimization strategy using resource constraints."""

    def __init__(
        self,
        config: AdaptiveConfig | None = None,
    ) -> None:
        """Initialize the strategy selector."""

        self.config = config if config is not None else AdaptiveConfig()

    @staticmethod
    def _keep_local(
        reason: RoutingReason,
        estimate: OptimizationEstimate | None = None,
    ) -> RoutingDecision:
        """Construct a decision to retain the local result."""

        return RoutingDecision(
            action=RoutingAction.KEEP_LOCAL,
            reason=reason,
            estimate=estimate,
        )

    def select(
        self,
        analysis: PromptAnalysis,
        estimate: OptimizationEstimate | None = None,
        *,
        provider_available: bool = False,
        provider_supports_limits: bool = False,
    ) -> RoutingDecision:
        """Determine whether LLM optimization is worthwhile."""

        # Gate 1: Explicit LLM authorization.
        if not self.config.allow_llm:
            return self._keep_local(
                RoutingReason.LLM_DISABLED,
                estimate,
            )

        # Gate 2: Provider availability.
        if provider_available is not True:
            return self._keep_local(
                RoutingReason.PROVIDER_UNAVAILABLE,
                estimate,
            )

        if self.config.request_limits is not None and not provider_supports_limits:
            return self._keep_local(RoutingReason.REQUEST_LIMIT_UNSUPPORTED, estimate)

        # Gate 3: Minimum prompt length.
        if analysis.token_count < self.config.min_llm_prompt_tokens:
            return self._keep_local(
                RoutingReason.PROMPT_TOO_SHORT,
                estimate,
            )

        # Gate 4: Potentially fragile prompt structure.
        if analysis.has_sensitive_structure:
            return self._keep_local(
                RoutingReason.SENSITIVE_STRUCTURE,
                estimate,
            )

        # Gate 5: Estimate availability.
        if estimate is None:
            return self._keep_local(
                RoutingReason.ESTIMATE_UNAVAILABLE,
            )

        # Gate 6: Estimate consistency.
        if (
            estimate.baseline_tokens != analysis.token_count
            or estimate.expected_uses != self.config.expected_uses
        ):
            return self._keep_local(
                RoutingReason.ESTIMATE_MISMATCH,
                estimate,
            )

        # Gate 7: Optimization token budget.
        token_budget = self.config.max_estimated_overhead_tokens

        if (
            token_budget is not None
            and estimate.estimated_overhead_tokens > token_budget
        ):
            return self._keep_local(
                RoutingReason.TOKEN_BUDGET_EXCEEDED,
                estimate,
            )

        output_budget = self.config.max_llm_output_tokens
        if output_budget is not None and (
            estimate.estimated_output_tokens is None
            or estimate.estimated_output_tokens > output_budget
        ):
            return self._keep_local(RoutingReason.OUTPUT_BUDGET_EXCEEDED, estimate)

        # Gate 8: Estimated monetary budget.
        cost_budget = self.config.max_estimated_cost_usd

        if cost_budget is not None:
            if estimate.estimated_cost_usd is None:
                return self._keep_local(
                    RoutingReason.UNKNOWN_COST,
                    estimate,
                )

            if estimate.estimated_cost_usd > cost_budget:
                return self._keep_local(
                    RoutingReason.COST_BUDGET_EXCEEDED,
                    estimate,
                )

        # Gate 9: Expected net benefit.
        if (
            estimate.expected_net_tokens_saved
            < self.config.min_expected_net_tokens_saved
        ):
            return self._keep_local(
                RoutingReason.NO_EXPECTED_BENEFIT,
                estimate,
            )

        return RoutingDecision(
            action=RoutingAction.TRY_LLM,
            reason=RoutingReason.EXPECTED_BENEFIT,
            estimate=estimate,
        )
