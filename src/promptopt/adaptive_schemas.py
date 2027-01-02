"""Data models for adaptive prompt optimization."""

from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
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
