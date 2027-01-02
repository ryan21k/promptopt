"""Mock LLM provider for local development and testing."""

from promptopt.providers.base import BaseLLMProvider, ProviderError
from promptopt.schemas import LLMRequestLimits, LLMResponse, LLMUsage


class MockLLMProvider(BaseLLMProvider):
    """Configurable mock implementation of an LLM provider."""

    def __init__(
        self,
        response_content: str = "",
        model: str = "mock-model",
        usage: LLMUsage | None = None,
        error: ProviderError | None = None,
        finish_reason: str | None = "stop",
    ) -> None:
        self._response_content = response_content
        self._model = model
        self._usage = usage if usage is not None else LLMUsage()
        self._error = error
        self._finish_reason = finish_reason

        self.last_request_limits: LLMRequestLimits | None = None
        self.call_count = 0
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None

    @property
    def provider_name(self) -> str:
        """Return the mock provider name."""
        return "mock"

    @property
    def model_name(self) -> str:
        """Return the configured mock model name."""
        return self._model

    @property
    def supports_request_limits(self) -> bool:
        """Mock supports recording controls, not real network enforcement."""
        return True

    def generate_with_limits(
        self, system_prompt: str, user_prompt: str, limits: LLMRequestLimits
    ) -> LLMResponse:
        """Record requested limits and return the configured simulated response."""
        try:
            return self.generate(system_prompt, user_prompt)
        finally:
            self.last_request_limits = limits

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a configured response or simulate a failure."""

        self.last_request_limits = None
        self.call_count += 1

        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt

        if self._error is not None:
            raise self._error

        return LLMResponse(
            content=self._response_content,
            model=self.model_name,
            provider=self.provider_name,
            usage=self._usage.model_copy(deep=True),
            finish_reason=self._finish_reason,
        )
