"""Tests for deterministic prompt analysis."""

import pytest

from promptopt.adaptive_schemas import (
    PromptAnalysis,
    PromptComplexity,
)
from promptopt.analyzer import PromptAnalyzer
from promptopt.tokenizer import (
    BaseTokenizer,
    TiktokenTokenizer,
)


class FixedTokenizer(BaseTokenizer):
    """Controlled tokenizer for testing complexity thresholds."""

    def __init__(self, token_count: int) -> None:
        self.token_count = token_count

    def count_tokens(self, text: str) -> int:
        return self.token_count


def test_default_tokenizer():
    analyzer = PromptAnalyzer()

    assert isinstance(
        analyzer.tokenizer,
        TiktokenTokenizer,
    )


def test_analysis_counts():
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(12))

    prompt = "Use Python.\nReturn only JSON."

    result = analyzer.analyze(prompt)

    assert result.token_count == 12
    assert result.character_count == len(prompt)
    assert result.word_count == 5
    assert result.line_count == 2
    assert result.constraint_count == 1
    assert result.has_sensitive_structure is True
    assert result.complexity == PromptComplexity.MEDIUM


def test_empty_prompt():
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(0))

    result = analyzer.analyze("")

    assert result.token_count == 0
    assert result.character_count == 0
    assert result.word_count == 0
    assert result.line_count == 0
    assert result.constraint_count == 0
    assert result.complexity == PromptComplexity.LOW


def test_whitespace_only_prompt():
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(1))

    result = analyzer.analyze("   ")

    assert result.character_count == 3
    assert result.word_count == 0
    assert result.constraint_count == 0
    assert result.complexity == PromptComplexity.LOW


@pytest.mark.parametrize(
    ("token_count", "expected"),
    [
        (0, PromptComplexity.LOW),
        (127, PromptComplexity.LOW),
        (128, PromptComplexity.MEDIUM),
        (511, PromptComplexity.MEDIUM),
        (512, PromptComplexity.HIGH),
        (1024, PromptComplexity.HIGH),
    ],
)
def test_token_complexity_thresholds(
    token_count,
    expected,
):
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(token_count))

    result = analyzer.analyze("Explain binary search.")

    assert result.complexity == expected


@pytest.mark.parametrize(
    ("prompt", "count", "expected"),
    [
        (
            "Return only JSON.",
            1,
            PromptComplexity.LOW,
        ),
        (
            "Return only JSON. Do not use XML.",
            2,
            PromptComplexity.MEDIUM,
        ),
        (
            (
                "Return only JSON. Do not use XML. "
                "Include citations. Always validate inputs."
            ),
            4,
            PromptComplexity.MEDIUM,
        ),
        (
            (
                "Return only JSON. Do not use XML. "
                "Include citations. Always validate inputs. "
                "Use at least 5 examples."
            ),
            5,
            PromptComplexity.HIGH,
        ),
    ],
)
def test_constraint_complexity(
    prompt,
    count,
    expected,
):
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(30))

    result = analyzer.analyze(prompt)

    assert result.constraint_count == count
    assert result.complexity == expected


@pytest.mark.parametrize(
    "prompt",
    [
        "Explain \u0060print(10)\u0060.",
        'Translate "Hello World" into Spanish.',
        'Process {"value": 10}.',
        "Process [1, 2, 3].",
        "Explain this code:\n    print(10)",
        r"Read C:\Users\example\data.txt.",
    ],
)
def test_sensitive_structure(prompt):
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(20))

    result = analyzer.analyze(prompt)

    assert result.has_sensitive_structure is True
    assert result.complexity == PromptComplexity.MEDIUM


def test_high_line_count():
    analyzer = PromptAnalyzer(tokenizer=FixedTokenizer(20))

    prompt = "\n".join(["Explain recursion."] * 8)

    result = analyzer.analyze(prompt)

    assert result.line_count == 8
    assert result.complexity == PromptComplexity.HIGH


def test_original_prompt_is_unchanged():
    analyzer = PromptAnalyzer()

    prompt = " Could you please explain recursion? "

    analyzer.analyze(prompt)

    assert prompt == (" Could you please explain recursion? ")


def test_analysis_is_deterministic():
    analyzer = PromptAnalyzer()

    prompt = "Explain binary search."

    first = analyzer.analyze(prompt)
    second = analyzer.analyze(prompt)

    assert first == second


def test_analysis_serialization():
    analyzer = PromptAnalyzer()

    result = analyzer.analyze("Explain binary search.")

    restored = PromptAnalysis.model_validate_json(result.model_dump_json())

    assert restored == result
