import pytest
from pydantic import ValidationError

from promptopt import BaseTokenizer, TiktokenTokenizer, TokenMetrics


@pytest.fixture(scope="module")
def tokenizer():
    return TiktokenTokenizer()


def test_count_tokens(tokenizer):
    assert tokenizer.count_tokens("Hello") == 1


def test_empty_string(tokenizer):
    assert tokenizer.count_tokens("") == 0


def test_encode_decode(tokenizer):
    text = "PromptOpt is a prompt optimization engine."

    tokens = tokenizer.encode(text)

    assert tokenizer.decode(tokens) == text


def test_unicode_round_trip(tokenizer):
    text = "Hello, 世界! 🚀"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_token_text(tokenizer):
    text = "<|endoftext|>"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_prompt_comparison(tokenizer):
    original = "Could you please write a Python function?"
    optimized = "Write a Python function."

    metrics = tokenizer.compare(original, optimized)

    assert metrics.original_tokens > metrics.optimized_tokens
    assert metrics.tokens_saved > 0
    assert metrics.reduction_percentage > 0
    assert metrics.compression_ratio > 1


def test_identical_prompts(tokenizer):
    text = "Write a Python function."

    metrics = tokenizer.compare(text, text)

    assert metrics.tokens_saved == 0
    assert metrics.reduction_percentage == 0
    assert metrics.compression_ratio == 1


def test_empty_prompts(tokenizer):
    metrics = tokenizer.compare("", "")

    assert metrics.tokens_saved == 0
    assert metrics.reduction_percentage == 0
    assert metrics.compression_ratio is None


def test_negative_savings():
    metrics = TokenMetrics(
        original_tokens=10,
        optimized_tokens=20,
    )

    assert metrics.tokens_saved == -10
    assert metrics.reduction_percentage == -100
    assert metrics.compression_ratio == 0.5


def test_invalid_token_count():
    with pytest.raises(ValidationError):
        TokenMetrics(
            original_tokens=-1,
            optimized_tokens=10,
        )


def test_metrics_calculation():
    metrics = TokenMetrics(
        original_tokens=100,
        optimized_tokens=40,
    )

    assert metrics.tokens_saved == 60
    assert metrics.reduction_percentage == 60
    assert metrics.compression_ratio == 2.5


def test_abstract_tokenizer():
    with pytest.raises(TypeError):
        BaseTokenizer()
