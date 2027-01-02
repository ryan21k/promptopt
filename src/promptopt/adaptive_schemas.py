"""Data models for adaptive prompt optimization."""

from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)

from promptopt.schemas import (
    LLMRequestLimits,
    OptimizationResult,
    TokenMetrics,
    ValidationResult,
)


class PromptComplexity(str, Enum):
    """Estimated complexity of a user prompt."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RoutingAction(str, Enum):
    """Available adaptive routing actions."""

    KEEP_LOCAL = "keep_local"
    TRY_LLM = "try_llm"


class RoutingReason(str, Enum):
    """Reasons behind an adaptive routing decision."""

    LLM_DISABLED = "llm_disabled"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROMPT_TOO_SHORT = "prompt_too_short"
    SENSITIVE_STRUCTURE = "sensitive_structure"
    EMPTY_PROMPT = "empty_prompt"
    ANALYSIS_FAILED = "analysis_failed"
    ESTIMATION_FAILED = "estimation_failed"
    REQUEST_LIMIT_UNSUPPORTED = "request_limit_unsupported"
    OUTPUT_BUDGET_EXCEEDED = "output_budget_exceeded"
    ESTIMATE_UNAVAILABLE = "estimate_unavailable"
    ESTIMATE_MISMATCH = "estimate_mismatch"
    NO_EXPECTED_BENEFIT = "no_expected_benefit"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    COST_BUDGET_EXCEEDED = "cost_budget_exceeded"
    UNKNOWN_COST = "unknown_cost"
    EXPECTED_BENEFIT = "expected_benefit"


class AdaptiveConfig(BaseModel):
    """Configuration for adaptive optimization."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    allow_llm: StrictBool = False

    min_llm_prompt_tokens: int = Field(
        default=128,
        ge=1,
        strict=True,
    )

    expected_uses: int = Field(
        default=1,
        ge=1,
        strict=True,
    )

    expected_compression_ratio: float = Field(
        default=0.30,
        gt=0.0,
        lt=1.0,
    )

    min_expected_net_tokens_saved: int = Field(
        default=1,
        ge=1,
        strict=True,
    )

    max_estimated_overhead_tokens: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    max_estimated_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
    )

    max_llm_output_tokens: int | None = Field(default=None, gt=0, strict=True)
    llm_timeout_seconds: float | None = Field(default=None, gt=0)

    @property
    def request_limits(self) -> LLMRequestLimits | None:
        """Return explicit provider controls, if configured."""
        if self.max_llm_output_tokens is None and self.llm_timeout_seconds is None:
            return None
        return LLMRequestLimits(
            max_output_tokens=self.max_llm_output_tokens,
            timeout_seconds=self.llm_timeout_seconds,
        )


class PromptAnalysis(BaseModel):
    """Characteristics extracted from a user prompt."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    token_count: int = Field(ge=0)
    character_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    line_count: int = Field(ge=0)
    constraint_count: int = Field(ge=0)

    has_sensitive_structure: bool

    complexity: PromptComplexity


class OptimizationEstimate(BaseModel):
    """Estimated incremental benefit of LLM optimization."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    baseline_tokens: int = Field(ge=0)

    estimated_candidate_tokens: int = Field(ge=0)

    estimated_overhead_tokens: int = Field(ge=0)

    expected_uses: int = Field(
        default=1,
        ge=1,
    )

    estimated_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
    )

    estimated_input_tokens: int | None = Field(default=None, ge=0)
    estimated_output_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_candidate_size(self) -> "OptimizationEstimate":
        """Ensure the estimated candidate does not exceed the baseline."""

        if self.estimated_candidate_tokens > self.baseline_tokens:
            raise ValueError("Estimated candidate cannot exceed baseline tokens.")

        if (self.estimated_input_tokens is None) != (
            self.estimated_output_tokens is None
        ):
            raise ValueError("Estimated input and output must be provided together.")
        if (
            self.estimated_input_tokens is not None
            and self.estimated_output_tokens is not None
            and self.estimated_input_tokens + self.estimated_output_tokens
            != self.estimated_overhead_tokens
        ):
            raise ValueError("Estimated token breakdown must match total overhead.")
        return self

    @property
    def gross_tokens_saved_per_use(self) -> int:
        """Return estimated savings per downstream use."""

        return self.baseline_tokens - self.estimated_candidate_tokens

    @property
    def expected_gross_tokens_saved(self) -> int:
        """Return estimated savings across downstream uses."""

        return self.gross_tokens_saved_per_use * self.expected_uses

    @property
    def expected_net_tokens_saved(self) -> int:
        """Return expected savings after optimization overhead."""

        return self.expected_gross_tokens_saved - self.estimated_overhead_tokens


class RoutingDecision(BaseModel):
    """Decision produced by the adaptive routing engine."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    action: RoutingAction

    reason: RoutingReason

    estimate: OptimizationEstimate | None = None

    @property
    def should_call_llm(self) -> bool:
        """Return whether LLM optimization is recommended."""

        return self.action == RoutingAction.TRY_LLM


class TokenPricing(BaseModel):
    """Estimated provider pricing per million tokens."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    input_cost_per_million: float = Field(ge=0.0)

    output_cost_per_million: float = Field(ge=0.0)


class SelectionReason(str, Enum):
    """Reason for selecting the final optimization result."""

    LOCAL_ROUTE = "local_route"
    LLM_SELECTED = "llm_selected"
    LLM_NOT_OPTIMIZED = "llm_not_optimized"
    LLM_USAGE_UNKNOWN = "llm_usage_unknown"
    LLM_NO_NET_BENEFIT = "llm_no_net_benefit"
    LLM_REVALIDATION_FAILED = "llm_revalidation_failed"
    LLM_TOKEN_BUDGET_EXCEEDED = "llm_token_budget_exceeded"
    LLM_COST_BUDGET_EXCEEDED = "llm_cost_budget_exceeded"
    LLM_COST_UNKNOWN = "llm_cost_unknown"
    LLM_OUTPUT_BUDGET_EXCEEDED = "llm_output_budget_exceeded"
    LLM_ERROR = "llm_error"


class AdaptiveOptimizationResult(BaseModel):
    """Complete result of an adaptive optimization workflow."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    local_result: OptimizationResult

    analysis: PromptAnalysis | None

    routing_decision: RoutingDecision

    selection_reason: SelectionReason

    expected_uses: int = Field(ge=1)

    llm_attempted: bool = False

    llm_result: OptimizationResult | None = None

    final_validation: ValidationResult | None = None

    llm_error_type: str | None = None
    routing_error_type: str | None = None
    policy: AdaptiveConfig | None = None

    latency_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_selection(
        self,
    ) -> "AdaptiveOptimizationResult":
        """Ensure the selected result is internally consistent."""

        if self.llm_result is not None and not self.llm_attempted:
            raise ValueError("LLM result requires an LLM attempt.")

        if self.selection_reason == SelectionReason.LLM_SELECTED and (
            not self.llm_attempted
            or self.llm_result is None
            or not self.llm_result.was_optimized
            or self.final_validation is None
            or not self.final_validation.is_valid
        ):
            raise ValueError("Selected LLM result must be validated.")

        return self

    @property
    def selected_strategy(self) -> str:
        """Return the strategy selected for the final prompt."""

        if self.selection_reason == SelectionReason.LLM_SELECTED:
            return "llm"

        return "deterministic"

    @property
    def selected_result(self) -> OptimizationResult:
        """Return the selected underlying optimization result."""

        if self.selected_strategy == "llm" and self.llm_result is not None:
            return self.llm_result

        return self.local_result

    @property
    def original_prompt(self) -> str:
        """Return the original user prompt."""

        return self.local_result.original_prompt

    @property
    def optimized_prompt(self) -> str:
        """Return the final selected prompt."""

        return self.selected_result.optimized_prompt

    @property
    def metrics(self) -> TokenMetrics:
        """Measure savings relative to the original user prompt."""

        return TokenMetrics(
            original_tokens=(self.local_result.metrics.original_tokens),
            optimized_tokens=(self.selected_result.metrics.optimized_tokens),
        )

    @property
    def was_optimized(self) -> bool:
        """Return whether the final prompt saves tokens."""

        return self.metrics.tokens_saved > 0

    @property
    def optimization_overhead_tokens(self) -> int | None:
        """Return observed LLM optimization token consumption."""

        if not self.llm_attempted:
            return 0

        if self.llm_result is None or self.llm_result.llm_usage is None:
            return None

        return self.llm_result.llm_usage.total_tokens

    @property
    def optimization_cost_usd(self) -> float | None:
        """Return reported optimization API cost."""

        if not self.llm_attempted:
            return 0.0

        if self.llm_result is None or self.llm_result.llm_usage is None:
            return None

        return self.llm_result.llm_usage.cost_usd

    @property
    def gross_tokens_saved(self) -> int:
        """Return gross savings per downstream use."""

        return self.metrics.tokens_saved

    @property
    def net_tokens_saved(self) -> int | None:
        """Return net token savings for a single downstream use."""

        overhead = self.optimization_overhead_tokens

        if overhead is None:
            return None

        return self.gross_tokens_saved - overhead

    @property
    def projected_net_tokens_saved(self) -> int | None:
        """Project net savings across expected downstream uses."""

        overhead = self.optimization_overhead_tokens

        if overhead is None:
            return None

        return self.gross_tokens_saved * self.expected_uses - overhead

    @property
    def projected_incremental_net_tokens_saved(self) -> int | None:
        """Project additional savings relative to the local baseline, not the original."""
        overhead = self.optimization_overhead_tokens
        if overhead is None:
            return None
        incremental = (
            self.local_result.metrics.optimized_tokens - self.metrics.optimized_tokens
        )
        return incremental * self.expected_uses - overhead

    def explain(self) -> dict:
        """Return JSON-compatible decision and accounting metadata without prompt text.

        Net savings are projections under the declared reuse assumption. Unknown
        resource usage is represented as None, never inferred to be zero.
        """
        estimate = self.routing_decision.estimate
        usage = self.llm_result.llm_usage if self.llm_result is not None else None
        validation = (
            self.final_validation
            if self.selected_strategy == "llm"
            else self.local_result.validation
        )
        llm_validation = (
            self.llm_result.validation if self.llm_result is not None else None
        )
        return {
            "routing_action": self.routing_decision.action.value,
            "routing_reason": self.routing_decision.reason.value,
            "selection_reason": self.selection_reason.value,
            "selected_strategy": self.selected_strategy,
            "llm_attempted": self.llm_attempted,
            "routing_error_type": self.routing_error_type,
            "llm_error_type": self.llm_error_type,
            "local_fallback_reason": self.local_result.fallback_reason,
            "llm_fallback_reason": self.llm_result.fallback_reason
            if self.llm_result
            else None,
            "analysis": self.analysis.model_dump(mode="json")
            if self.analysis
            else None,
            "policy": self.policy.model_dump(mode="json") if self.policy else None,
            "estimate": (
                {
                    **estimate.model_dump(mode="json"),
                    "expected_gross_tokens_saved": estimate.expected_gross_tokens_saved,
                    "expected_net_tokens_saved": estimate.expected_net_tokens_saved,
                }
                if estimate
                else None
            ),
            "validation": {
                "local_candidate_decision": self.local_result.validation.decision.value
                if self.local_result.validation
                else None,
                "selected_candidate_decision": validation.decision.value
                if validation and self.was_optimized
                else None,
                "llm_candidate_decision": llm_validation.decision.value
                if llm_validation
                else None,
                "revalidation_decision": self.final_validation.decision.value
                if self.final_validation
                else None,
            },
            "original_tokens": self.metrics.original_tokens,
            "local_tokens": self.local_result.metrics.optimized_tokens,
            "selected_tokens": self.metrics.optimized_tokens,
            "gross_tokens_saved_per_use": self.gross_tokens_saved,
            "optimization_input_tokens": usage.input_tokens
            if usage
            else (None if self.llm_attempted else 0),
            "optimization_output_tokens": usage.output_tokens
            if usage
            else (None if self.llm_attempted else 0),
            "optimization_overhead_tokens": self.optimization_overhead_tokens,
            "estimated_optimization_cost_usd": self.optimization_cost_usd,
            "net_tokens_saved_single_use": self.net_tokens_saved,
            "expected_uses": self.expected_uses,
            "projected_net_tokens_saved": self.projected_net_tokens_saved,
            "projected_incremental_net_tokens_saved": self.projected_incremental_net_tokens_saved,
            "latency_ms": self.latency_ms,
        }
