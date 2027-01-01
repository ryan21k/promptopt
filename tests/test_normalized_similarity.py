"""Tests for normalized lexical similarity."""

import pytest

from promptopt.schemas import ValidationDecision
from promptopt.validators.composite import CompositeValidator
from promptopt.validators.normalization import TextNormalizer
from promptopt.validators.similarity import SimilarityValidator


@pytest.fixture
def validator():
    return SimilarityValidator()


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use PostgreSQL.", "Use Postgres."),
        ("Do not use recursion.", "Don't use recursion."),
        ("Process 1,000 records.", "Process 1000 records."),
        ("Allocate 8 GB.", "Allocate 8GB."),
        ("Wait 500 ms.", "Wait 500ms."),
        ("Implement breadth-first search.", "Implement BFS."),
        ("Implement depth-first search.", "Implement DFS."),
        ("Use scikit-learn.", "Use sklearn."),
        ("Use no more than 8 GB.", "Use at most 8GB."),
        ("Return exclusively JSON.", "Return only JSON."),
        (
            "Explain retrieval-augmented generation.",
            "Explain RAG.",
        ),
        ("Use React.js.", "Use React."),
        ("Use asynchronous processing.", "Use async processing."),
        ("Deploy using Kubernetes.", "Deploy using K8s."),
        ("Maintain 95 % accuracy.", "Maintain 95% accuracy."),
        ("Budget $ 100.", "Budget $100."),
    ],
)
def test_equivalent_prompts_have_perfect_similarity(
    validator,
    original,
    candidate,
):
    score = validator.calculate_similarity(
        original,
        candidate,
    )

    assert score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use PostgreSQL.", "Use Postgres."),
        ("Do not use recursion.", "Don't use recursion."),
        ("Process 1,000 records.", "Process 1000 records."),
        ("Allocate 8 GB.", "Allocate 8GB."),
        ("Implement breadth-first search.", "Implement BFS."),
        ("Use no more than 8 GB.", "Use at most 8GB."),
        ("Return exclusively JSON.", "Return only JSON."),
        ("Use scikit-learn.", "Use sklearn."),
    ],
)
def test_similarity_accepts_equivalent_prompts(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT
    assert result.similarity_score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use Python.", "Use Java."),
        ("Use 8 GB.", "Use 8 MB."),
        ("Use at least 5 examples.", "Use at most 5 examples."),
        ("Return distinct integers.", "Return integers."),
        ("Do not delete files.", "Delete files."),
        ("Return 5 examples.", "Return 3 examples."),
        ("Use Python 3.11.", "Use Python 3.12."),
        ("Return the maximum.", "Return the minimum."),
    ],
)
def test_changed_requirements_are_not_identical(
    validator,
    original,
    candidate,
):
    score = validator.calculate_similarity(
        original,
        candidate,
    )

    assert score < 1.0


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use Python.", "Use Java."),
        ("Use 8 GB.", "Use 8 MB."),
        ("Do not delete files.", "Delete files."),
        ("Return exactly 5 examples.", "Return exactly 3 examples."),
        ("Use Python 3.11.", "Use Python 3.12."),
        (
            "Return \u0060HELLO\u0060.",
            "Return \u0060hello\u0060.",
        ),
    ],
)
def test_composite_preserves_existing_safeguards(
    original,
    candidate,
):
    result = CompositeValidator().validate(
        original,
        candidate,
    )

    assert result.decision == ValidationDecision.REJECT


def test_empty_candidate_is_rejected(validator):
    result = validator.validate(
        "Explain binary search.",
        "",
    )

    assert result.decision == ValidationDecision.REJECT


def test_custom_normalizer_is_supported():
    normalizer = TextNormalizer()

    validator = SimilarityValidator(
        normalizer=normalizer,
    )

    assert validator.normalizer is normalizer


def test_custom_thresholds_are_preserved():
    validator = SimilarityValidator(
        accept_threshold=0.90,
        reject_threshold=0.60,
    )

    assert validator.accept_threshold == 0.90
    assert validator.reject_threshold == 0.60


def test_similarity_is_bounded(validator):
    score = validator.calculate_similarity(
        "Explain Python and PostgreSQL.",
        "Explain Python and Postgres.",
    )

    assert 0.0 <= score <= 1.0


def test_original_prompt_is_not_modified(validator):
    original = "Please use Postgres and 8GB."
    candidate = "Use PostgreSQL and 8 GB."

    validator.validate(original, candidate)

    assert original == "Please use Postgres and 8GB."
    assert candidate == "Use PostgreSQL and 8 GB."
