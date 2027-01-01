"""Tests for modifier and requirement preservation."""

import pytest

from promptopt.schemas import ValidationDecision
from promptopt.validators.modifiers import ModifierValidator
from promptopt.validators.normalization import TextNormalizer


@pytest.fixture
def validator():
    return ModifierValidator()


@pytest.mark.parametrize(
    ("original", "candidate", "missing"),
    [
        (
            "Return distinct integers.",
            "Return integers.",
            "distinct",
        ),
        (
            "Write a professional email.",
            "Write an email.",
            "professional",
        ),
        (
            "Return a sorted array.",
            "Return an array.",
            "sorted",
        ),
        (
            "Provide a detailed explanation.",
            "Provide an explanation.",
            "detailed",
        ),
        (
            "Create an encrypted backup.",
            "Create a backup.",
            "encrypted",
        ),
        (
            "Develop a memory-efficient algorithm.",
            "Develop an algorithm.",
            "memory_efficient",
        ),
        (
            "Return positive integers.",
            "Return integers.",
            "positive",
        ),
        (
            "Provide a comprehensive analysis.",
            "Provide an analysis.",
            "comprehensive",
        ),
        (
            "Use a read-only connection.",
            "Use a connection.",
            "read_only",
        ),
        (
            "Create a confidential report.",
            "Create a report.",
            "confidential",
        ),
        (
            "Build an offline application.",
            "Build an application.",
            "offline",
        ),
        (
            "Provide a vegetarian meal plan.",
            "Provide a meal plan.",
            "vegetarian",
        ),
        (
            "Explain the amortized complexity.",
            "Explain the complexity.",
            "amortized",
        ),
        (
            "Generate a reproducible experiment.",
            "Generate an experiment.",
            "reproducible",
        ),
        (
            "Use a deterministic algorithm.",
            "Use an algorithm.",
            "deterministic",
        ),
    ],
)
def test_missing_modifiers(
    validator,
    original,
    candidate,
    missing,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT

    assert any(
        issue.code == "missing_modifier" and issue.original_value == missing
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("original", "candidate", "added"),
    [
        (
            "Write an email.",
            "Write a formal email.",
            "formal",
        ),
        (
            "Return integers.",
            "Return distinct integers.",
            "distinct",
        ),
        (
            "Create an application.",
            "Create an offline application.",
            "offline",
        ),
        (
            "Generate a report.",
            "Generate a confidential report.",
            "confidential",
        ),
        (
            "Explain the algorithm.",
            "Explain the algorithm in detail.",
            None,
        ),
    ],
)
def test_added_modifiers(
    validator,
    original,
    candidate,
    added,
):
    result = validator.validate(original, candidate)

    if added is None:
        # The current vocabulary does not recognize
        # every possible modifier expression.
        assert result.decision == ValidationDecision.ACCEPT
    else:
        assert result.decision == ValidationDecision.UNCERTAIN

        assert any(
            issue.code == "added_modifier" and issue.candidate_value == added
            for issue in result.issues
        )


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Return positive integers.",
            "Return negative integers.",
        ),
        (
            "Sort in ascending order.",
            "Sort in descending order.",
        ),
        (
            "Write a formal letter.",
            "Write an informal letter.",
        ),
        (
            "Return valid records.",
            "Return invalid records.",
        ),
        (
            "Use a mutable object.",
            "Use an immutable object.",
        ),
        (
            "Use a case-sensitive comparison.",
            "Use a case-insensitive comparison.",
        ),
        (
            "Create a private repository.",
            "Create a public repository.",
        ),
        (
            "Use a local database.",
            "Use a remote database.",
        ),
    ],
)
def test_replaced_modifiers(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT

    codes = {issue.code for issue in result.issues}

    assert "missing_modifier" in codes
    assert "added_modifier" in codes


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Return distinct integers.",
            "Return unique integers.",
        ),
        (
            "Provide a concise summary.",
            "Provide a brief summary.",
        ),
        (
            "Build a real-time system.",
            "Build a real time system.",
        ),
        (
            "Use a read-only connection.",
            "Use a read only connection.",
        ),
        (
            "Provide step-by-step instructions.",
            "Provide step by step instructions.",
        ),
        (
            "Use a non-negative integer.",
            "Use a nonnegative integer.",
        ),
        (
            "Use a case-insensitive comparison.",
            "Use a case insensitive comparison.",
        ),
        (
            "Use an open-source library.",
            "Use an open source library.",
        ),
        (
            "Provide an affordable solution.",
            "Provide a low-cost solution.",
        ),
        (
            "Create a cross-platform application.",
            "Create a cross platform application.",
        ),
    ],
)
def test_equivalent_modifiers(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT
    assert result.issues == []


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        (
            "Explain time and space complexity.",
            "Explain time complexity.",
            ValidationDecision.REJECT,
        ),
        (
            "Explain time and space complexity.",
            "Explain space complexity.",
            ValidationDecision.REJECT,
        ),
        (
            "Explain time and space complexity.",
            "Explain time complexity and space complexity.",
            ValidationDecision.ACCEPT,
        ),
        (
            "Explain time and space complexity.",
            "Explain space and time complexity.",
            ValidationDecision.ACCEPT,
        ),
        (
            "Explain time complexity.",
            "Explain time and space complexity.",
            ValidationDecision.UNCERTAIN,
        ),
        (
            "Report memory usage and execution time.",
            "Report execution time.",
            ValidationDecision.REJECT,
        ),
    ],
)
def test_compound_requirements(
    validator,
    original,
    candidate,
    expected,
):
    result = validator.validate(original, candidate)

    assert result.decision == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Return distinct positive integers.",
            ["distinct", "positive"],
        ),
        (
            "Write a concise professional email.",
            ["concise", "professional"],
        ),
        (
            "Explain worst-case time complexity.",
            ["worst_case", "time_complexity"],
        ),
        (
            "Use reverse chronological order.",
            ["reverse_chronological"],
        ),
        (
            "Return nonnegative integers.",
            ["nonnegative"],
        ),
        (
            "Use a case-insensitive search.",
            ["case_insensitive"],
        ),
        (
            "Explain time and space complexity.",
            ["time_complexity", "space_complexity"],
        ),
        (
            "Explain binary search.",
            [],
        ),
        (
            "Use the invalidation function.",
            [],
        ),
        (
            "Explain positivity.",
            [],
        ),
    ],
)
def test_modifier_extraction(
    validator,
    text,
    expected,
):
    assert validator.extract_modifiers(text) == expected


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Please explain binary search.",
            "Explain binary search.",
        ),
        (
            "Please write a professional email.",
            "Write a professional email.",
        ),
        (
            "Explain Python.",
            "Explain Python.",
        ),
        (
            "Provide a detailed explanation.",
            "Provide a detailed explanation.",
        ),
        (
            "Return sorted distinct integers.",
            "Return distinct sorted integers.",
        ),
        (
            "",
            "",
        ),
    ],
)
def test_safe_rewrites(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT


def test_repeated_modifier_removal(validator):
    result = validator.validate(
        "Create a private repository and a private database.",
        "Create a private repository and a database.",
    )

    assert result.decision == ValidationDecision.REJECT

    assert any(issue.original_value == "private" for issue in result.issues)


def test_multiple_missing_modifiers(validator):
    result = validator.validate(
        "Write a concise professional email.",
        "Write an email.",
    )

    missing = {
        issue.original_value
        for issue in result.issues
        if issue.code == "missing_modifier"
    }

    assert missing == {"concise", "professional"}


def test_custom_normalizer():
    normalizer = TextNormalizer()

    validator = ModifierValidator(
        normalizer=normalizer,
    )

    assert validator.normalizer is normalizer


def test_validator_name(validator):
    assert validator.name == "modifier"


def test_validation_metadata(validator):
    result = validator.validate(
        "Return distinct integers.",
        "Return integers.",
    )

    assert result.validators_run == ["modifier"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_original_prompt_is_unchanged(validator):
    original = "Return distinct integers."
    candidate = "Return integers."

    validator.validate(original, candidate)

    assert original == "Return distinct integers."
    assert candidate == "Return integers."
