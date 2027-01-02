"""LiteLLM adapter for multi-provider prompt optimization."""

from math import isfinite

from promptopt.providers.base import (
    BaseLLMProvider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from promptopt.schemas import LLMRequestLimits, LLMResponse, LLMUsage


class LiteLLMProvider(BaseLLMProvider):
    """LLM provider implementation backed by LiteLLM."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 4096,
        timeout: float = 30.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Model name cannot be empty.")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")

        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive.")

        self._model = model
        self._api_key = api_key
        self._api_base = api_base
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    @property
    def provider_name(self) -> str:
        """Return the configured provider identifier."""
        if "/" in self._model:
            return self._model.split("/", 1)[0]

        return "litellm"

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""
        return self._model

    @property
    def supports_request_limits(self) -> bool:
        """Support bounded per-call settings without mutating defaults."""
        return True

    def _build_request(
        self,
        system_prompt: str,
        user_prompt: str,
        limits: LLMRequestLimits | None = None,
    ) -> dict:
        """Construct the LiteLLM completion request."""

        request = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "max_tokens": self._max_tokens,
            "timeout": self._timeout,
            "num_retries": 0,
        }

        if limits is not None:
            if limits.max_output_tokens is not None:
                request["max_tokens"] = min(self._max_tokens, limits.max_output_tokens)
            if limits.timeout_seconds is not None:
                request["timeout"] = min(self._timeout, limits.timeout_seconds)

        if self._temperature is not None:
            request["temperature"] = self._temperature

        if self._api_key is not None:
            request["api_key"] = self._api_key

        if self._api_base is not None:
            request["api_base"] = self._api_base

        return request

    def _parse_response(
        self,
        response,
    ) -> LLMResponse:
        """Convert a LiteLLM response into our internal schema."""

        choices = getattr(response, "choices", None)

        if not choices:
            raise ProviderResponseError("Provider returned no response choices.")

        message = getattr(choices[0], "message", None)

        content = getattr(message, "content", None)

        if not isinstance(content, str):
            raise ProviderResponseError("Provider returned invalid response content.")

        raw_usage = getattr(response, "usage", None)

        usage = LLMUsage(
            input_tokens=getattr(raw_usage, "prompt_tokens", None),
            output_tokens=getattr(raw_usage, "completion_tokens", None),
        )

        return LLMResponse(
            content=content,
            model=getattr(response, "model", None) or self.model_name,
            provider=self.provider_name,
            usage=usage,
            finish_reason=getattr(choices[0], "finish_reason", None),
        )

    def _calculate_cost(
        self,
        response,
    ) -> float | None:
        """Estimate the API cost of a completed request."""

        try:
            import litellm

            cost = litellm.completion_cost(
                completion_response=response,
            )

            if cost is None:
                return None

            cost = float(cost)

            if not isfinite(cost) or cost < 0:
                return None

            return cost

        except Exception:  # noqa: BLE001
            # Cost estimation is best-effort and must not
            # interrupt an otherwise successful optimization.
            return None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:
        """Generate a response using the configured LLM."""
        return self._generate(system_prompt, user_prompt)

    def generate_with_limits(
        self, system_prompt: str, user_prompt: str, limits: LLMRequestLimits
    ) -> LLMResponse:
        """Apply per-call caps in addition to the provider defaults."""
        return self._generate(system_prompt, user_prompt, limits)

    def _generate(
        self,
        system_prompt: str,
        user_prompt: str,
        limits: LLMRequestLimits | None = None,
    ) -> LLMResponse:
        """Execute a single provider request."""
        try:
            import litellm

        except ImportError as error:
            raise ProviderError(
                "LiteLLM is not installed. Install PromptOpt with the llm extra."
            ) from error

        request = self._build_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            limits=limits,
        )

        try:
            response = litellm.completion(**request)

        except litellm.AuthenticationError as error:
            raise ProviderAuthenticationError(
                "Provider authentication failed."
            ) from error

        except litellm.RateLimitError as error:
            raise ProviderRateLimitError("Provider rate limit exceeded.") from error

        except litellm.Timeout as error:
            raise ProviderTimeoutError("Provider request timed out.") from error

        except litellm.APIError as error:
            raise ProviderError("LLM provider request failed.") from error

        parsed_response = self._parse_response(response)
        parsed_response.usage.cost_usd = self._calculate_cost(response)

        return parsed_response
