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

    @model_validator(mode="after")
    def validate_candidate_size(self) -> "OptimizationEstimate":
        """Ensure the estimated candidate does not exceed the baseline."""

        if self.estimated_candidate_tokens > self.baseline_tokens:
            raise ValueError("Estimated candidate cannot exceed baseline tokens.")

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
    LLM_ERROR = "llm_error"


class AdaptiveOptimizationResult(BaseModel):
    """Complete result of an adaptive optimization workflow."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    local_result: OptimizationResult

    analysis: PromptAnalysis

    routing_decision: RoutingDecision

    selection_reason: SelectionReason

    expected_uses: int = Field(ge=1)

    llm_attempted: bool = False

    llm_result: OptimizationResult | None = None

    final_validation: ValidationResult | None = None

    llm_error_type: str | None = None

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
