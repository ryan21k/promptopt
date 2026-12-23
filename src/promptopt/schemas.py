from pydantic import BaseModel, Field


class TokenMetrics(BaseModel):
    """Metrics comparing original and optimized prompts"""

    original_tokens: int = Field(ge=0)
    optimized_tokens: int = Field(ge=0)

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.optimized_tokens

    @property
    def reduction_percentage(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return round((self.tokens_saved / self.original_tokens) * 100, 2)

    @property
    def compression_ratio(self) -> float | None:
        if self.optimized_tokens == 0:
            return None
        return round(self.original_tokens / self.optimized_tokens, 4)

class OptimizationResult(BaseModel):
    """Result of a prompt optimization operation."""
    
    original_prompt: str
    optimized_prompt: str
    strategy: str
    metrics: TokenMetrics
    
    transformations: list[str] = Field(default_factory = list)
    
    latency_ms: float = Field(ge=0)
    
    @property
    def was_optimized(self) -> bool:
        return self.original_prompt != self.optimized_prompt