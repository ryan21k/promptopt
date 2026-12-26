import pytest

from promptopt.rules import (
    contains_sensitive_structure,
    normalize_whitespace,
    remove_filler_phrases,
)


def test_normalize_whitespace():
    assert normalize_whitespace("  Hello  ") == "Hello"


def test_remove_filler():
    original = "Could you please write a Python function?"
    expected = "Write a Python function?"
    assert remove_filler_phrases(original) == expected


def test_nested_filler():
    original = "I was wondering if you could please write a Python function."
    assert remove_filler_phrases(original) == ("Write a Python function.")


def test_case_insensitive():
    assert remove_filler_phrases("PLEASE explain recursion.") == "Explain recursion."


def test_preserve_internal_phrase():
    text = "Explain why people say could you please."
    assert remove_filler_phrases(text) == text


def test_already_efficient():
    text = "Explain binary search."
    assert remove_filler_phrases(text) == text


def test_empty_input():
    assert normalize_whitespace("") == ""
    assert remove_filler_phrases("") == ""


@pytest.mark.parametrize(
    "text",
    [
        'Please explain "Hello World".',
        "Please explain `print(10)`.",
        'Please process this JSON: {"value": 10}',
        "Please explain:\n    return 10",
        "Please preserve [1, 2, 3].",
    ],
)
def test_protected_structure(text):
    assert contains_sensitive_structure(text)
    assert normalize_whitespace(text) == text
    assert remove_filler_phrases(text) == text
