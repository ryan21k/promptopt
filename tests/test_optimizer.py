import pytest

from promptopt import BaseOptimizer, BaseTokenizer, DeterministicOptimizer


@pytest.fixture(scope="module")
def optimizer():
    return DeterministicOptimizer()


def test_optimize_prompt(optimizer):
    original = "Could you please explain binary search?"
    result = optimizer.optimize(original)

    assert result.original_prompt == original
    assert result.optimized_prompt == "Explain binary search?"
    assert result.was_optimized
    assert result.metrics.tokens_saved > 0


def test_efficient_prompt(optimizer):
    prompt = "Explain binary search."
    result = optimizer.optimize(prompt)

    assert result.optimized_prompt == prompt
    assert not result.was_optimized
    assert result.metrics.tokens_saved == 0


def test_empty_prompt(optimizer):
    result = optimizer.optimize("")

    assert result.optimized_prompt == ""
    assert result.metrics.tokens_saved == 0


def test_preserve_code(optimizer):
    prompt = "Please explain:\n    print(10)"
    result = optimizer.optimize(prompt)

    assert result.optimized_prompt == prompt


def test_preserve_constraints(optimizer):
    prompt = (
        "Could you please write a Python function "
        "using recursion without external libraries."
    )
    result = optimizer.optimize(prompt)

    assert "Python" in result.optimized_prompt
    assert "recursion" in result.optimized_prompt
    assert "without external libraries" in result.optimized_prompt


def test_strategy(optimizer):
    result = optimizer.optimize("Explain recursion.")

    assert result.strategy == "deterministic"


def test_latency(optimizer):
    result = optimizer.optimize("Explain recursion.")

    assert result.latency_ms >= 0


def test_transformations(optimizer):
    result = optimizer.optimize("Could you please explain recursion?")

    assert "remove_filler_phrases" in result.transformations


def test_abstract_optimizer():
    with pytest.raises(TypeError):
        BaseOptimizer()


def test_reject_inefficient_candidate():
    class CustomTokenizer(BaseTokenizer):
        def count_tokens(self, text: str) -> int:
            if text.startswith("Could"):
                return 5
            return 10

    optimizer = DeterministicOptimizer(tokenizer=CustomTokenizer())
    prompt = "Could you please explain recursion?"
    result = optimizer.optimize(prompt)

    assert result.optimized_prompt == prompt
    assert result.metrics.tokens_saved == 0
    assert result.transformations == []
    assert not result.was_optimized


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "Hello",
        "Please explain recursion.",
        "Could you please write a Python function?",
        "Write a Python function.",
        "Please explain:\n    print(10)",
        "Hello, 世界! 🚀",
    ],
)
def test_never_increase_tokens(optimizer, prompt):
    result = optimizer.optimize(prompt)

    assert result.metrics.optimized_tokens <= (result.metrics.original_tokens)
