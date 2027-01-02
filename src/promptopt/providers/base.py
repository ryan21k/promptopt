from abc import ABC, abstractmethod

from promptopt.schemas import LLMRequestLimits, LLMResponse


class ProviderError(Exception):
    """Base exception for LLM provider failures."""


class ProviderAuthenticationError(ProviderError):
    """Raised when provider authentication fails."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rate limit is exceeded."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an invalid response."""


class ProviderLimitUnsupportedError(ProviderError):
    """Raised before a request if the provider cannot honor request controls."""


class BaseLLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the name of the LLM provider."""
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model name."""
        raise NotImplementedError

    @property
    def supports_request_limits(self) -> bool:
        """Whether this provider implements per-request output and timeout controls."""
        return False

    def generate_with_limits(
        self, system_prompt: str, user_prompt: str, limits: LLMRequestLimits
    ) -> LLMResponse:
        """Fail closed rather than silently ignore requested controls."""
        raise ProviderLimitUnsupportedError("Provider does not support request limits.")

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a standardized LLM response."""
        raise NotImplementedError
