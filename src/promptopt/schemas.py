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
