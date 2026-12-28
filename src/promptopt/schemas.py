from pydantic import BaseModel, Field


class TokenMetrics(BaseModel):
    """Metrics comparing original and optimized prompts."""

    original_tokens: int = Field(ge=0)
    optimized_tokens: int = Field(ge=0)

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.optimized_tokens

    @property
    def reduction_percentage(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return round(self.tokens_saved / self.original_tokens * 100, 2)

    @property
    def compression_ratio(self) -> float | None:
        if self.optimized_tokens == 0:
            return None
        return round(self.original_tokens / self.optimized_tokens, 4)


class LLMUsage(BaseModel):
    """Token usage and cost of an LLM optimization request."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    """Standardized response from an LLM provider."""

    content: str
    model: str
    provider: str
    usage: LLMUsage = Field(default_factory=LLMUsage)


class OptimizationResult(BaseModel):
    """Result of a prompt optimization operation."""

    original_prompt: str
    optimized_prompt: str
    metrics: TokenMetrics
    strategy: str

    transformations: list[str] = Field(default_factory=list)

    latency_ms: float = Field(ge=0)

    llm_usage: LLMUsage | None = None
    model: str | None = None
    provider: str | None = None
    fallback_reason: str | None = None

    @property
    def was_optimized(self) -> bool:
        return self.original_prompt != self.optimized_prompt
