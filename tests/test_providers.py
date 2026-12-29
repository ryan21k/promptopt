"""Tests for PromptOpt LLM providers."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from promptopt.providers import (
    BaseLLMProvider,
    LiteLLMProvider,
    MockLLMProvider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from promptopt.schemas import LLMUsage

# Abstract provider tests


def test_abstract_provider():
    with pytest.raises(TypeError):
        BaseLLMProvider()


@pytest.mark.parametrize(
    "error_class",
    [
        ProviderAuthenticationError,
        ProviderRateLimitError,
        ProviderTimeoutError,
        ProviderResponseError,
    ],
)
def test_provider_exception_hierarchy(error_class):
    assert issubclass(error_class, ProviderError)


# Mock provider tests


def test_mock_provider_response():
    provider = MockLLMProvider(
        response_content="Test response",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=20,
            cost_usd=0.001,
        ),
    )

    response = provider.generate(
        system_prompt="System instructions",
        user_prompt="User prompt",
    )

    assert response.content == "Test response"
    assert response.provider == "mock"
    assert response.model == "mock-model"
    assert response.usage.total_tokens == 120
    assert response.usage.cost_usd == 0.001
    assert response.finish_reason == "stop"


def test_mock_provider_call_tracking():
    provider = MockLLMProvider()

    provider.generate("System", "User")
    provider.generate("Updated system", "Updated user")

    assert provider.call_count == 2
    assert provider.last_system_prompt == "Updated system"
    assert provider.last_user_prompt == "Updated user"


def test_mock_provider_error():
    provider = MockLLMProvider(error=ProviderRateLimitError("Simulated failure"))

    with pytest.raises(ProviderRateLimitError):
        provider.generate("System", "User")

    assert provider.call_count == 1


def test_mock_provider_usage_isolation():
    provider = MockLLMProvider(usage=LLMUsage(input_tokens=100))

    first = provider.generate("System", "User")
    first.usage.input_tokens = 999

    second = provider.generate("System", "User")

    assert second.usage.input_tokens == 100


def test_mock_provider_finish_reason():
    provider = MockLLMProvider(finish_reason="length")

    response = provider.generate("System", "User")

    assert response.finish_reason == "length"


# LiteLLM provider fixtures


@pytest.fixture
def provider():
    return LiteLLMProvider(model="gemini/test-model")


@pytest.fixture
def fake_response():
    return SimpleNamespace(
        model="gemini/test-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"optimized_prompt": "Explain recursion."}'
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=450,
            completion_tokens=10,
        ),
    )


# LiteLLM configuration tests


def test_litellm_initialization(provider):
    assert isinstance(provider, BaseLLMProvider)
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini/test-model"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": ""},
        {"model": "test-model", "timeout": 0},
        {"model": "test-model", "max_tokens": 0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        LiteLLMProvider(**kwargs)


def test_request_builder(provider):
    request = provider._build_request(
        system_prompt="System",
        user_prompt="User",
    )

    assert request["model"] == "gemini/test-model"
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 4096
    assert request["timeout"] == 30.0
    assert request["num_retries"] == 0

    assert request["messages"] == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]

    assert "api_key" not in request
    assert "api_base" not in request


def test_custom_request_configuration():
    provider = LiteLLMProvider(
        model="test-model",
        api_key="fake-test-key",
        api_base="http://localhost:8000",
        temperature=0.2,
        max_tokens=1000,
        timeout=15.0,
    )

    request = provider._build_request("System", "User")

    assert request["api_key"] == "fake-test-key"
    assert request["api_base"] == "http://localhost:8000"
    assert request["temperature"] == 0.2
    assert request["max_tokens"] == 1000
    assert request["timeout"] == 15.0


# LiteLLM response parsing tests


def test_parse_response(provider, fake_response):
    response = provider._parse_response(fake_response)

    assert response.content == ('{"optimized_prompt": "Explain recursion."}')
    assert response.model == "gemini/test-model"
    assert response.provider == "gemini"
    assert response.usage.input_tokens == 450
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 460
    assert response.finish_reason == "stop"


def test_missing_usage(provider, fake_response):
    fake_response.usage = None

    response = provider._parse_response(fake_response)

    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None
    assert response.usage.total_tokens is None


def test_missing_choices(provider):
    response = SimpleNamespace(choices=[])

    with pytest.raises(ProviderResponseError):
        provider._parse_response(response)


@pytest.mark.parametrize("content", [None, 123, []])
def test_invalid_content(provider, fake_response, content):
    fake_response.choices[0].message.content = content

    with pytest.raises(ProviderResponseError):
        provider._parse_response(fake_response)


def test_missing_model(provider, fake_response):
    fake_response.model = None

    response = provider._parse_response(fake_response)

    assert response.model == provider.model_name


# LiteLLM cost estimation tests


def test_cost_estimation(provider, fake_response):
    pytest.importorskip("litellm")

    with patch(
        "litellm.completion_cost",
        return_value=0.00025,
    ):
        assert provider._calculate_cost(fake_response) == pytest.approx(0.00025)


def test_unavailable_pricing(provider, fake_response):
    pytest.importorskip("litellm")

    with patch(
        "litellm.completion_cost",
        side_effect=ValueError("Unknown pricing"),
    ):
        assert provider._calculate_cost(fake_response) is None


@pytest.mark.parametrize(
    "cost",
    [None, -1.0, float("nan"), float("inf")],
)
def test_invalid_cost(provider, fake_response, cost):
    pytest.importorskip("litellm")

    with patch(
        "litellm.completion_cost",
        return_value=cost,
    ):
        assert provider._calculate_cost(fake_response) is None


# Mocked LiteLLM integration


def test_litellm_generate(provider, fake_response):
    pytest.importorskip("litellm")

    with (
        patch(
            "litellm.completion",
            return_value=fake_response,
        ) as completion,
        patch(
            "litellm.completion_cost",
            return_value=0.00025,
        ),
    ):
        response = provider.generate("System", "User")

    completion.assert_called_once()

    assert response.usage.total_tokens == 460
    assert response.usage.cost_usd == pytest.approx(0.00025)
    assert response.finish_reason == "stop"


def test_litellm_unexpected_error(provider):
    pytest.importorskip("litellm")

    with (
        patch(
            "litellm.completion",
            side_effect=TypeError("Programming error"),
        ),
        pytest.raises(TypeError),
    ):
        provider.generate("System", "User")


def test_optional_temperature():
    provider = LiteLLMProvider(
        model="gemini/test-model",
        temperature=None,
    )

    request = provider._build_request(
        "System",
        "User",
    )

    assert "temperature" not in request
