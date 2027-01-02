"""Tests for sequence-aware validation."""

import pytest

from promptopt.schemas import ValidationDecision
from promptopt.validators.sequence import SequenceValidator


@pytest.fixture
def validator():
    return SequenceValidator()


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Translate English to Spanish.",
            "Translate Spanish to English.",
        ),
        (
            "Convert dollars to euros.",
            "Convert euros to dollars.",
        ),
        (
            "Transfer funds from account A to account B.",
            "Transfer funds from account B to account A.",
        ),
        (
            "Move files from source to destination.",
            "Move files from destination to source.",
        ),
        (
            "Copy data from server A to server B.",
            "Copy data from server B to server A.",
        ),
        (
            "Replace the old file with the new file.",
            "Replace the new file with the old file.",
        ),
        (
            "Send records from system A to system B.",
            "Send records from system B to system A.",
        ),
        (
            "Migrate data from database A to database B.",
            "Migrate data from database B to database A.",
        ),
    ],
)
def test_directional_reversals(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT

    assert any(issue.code == "direction_reversed" for issue in result.issues)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Alice manages Bob.",
            "Bob manages Alice.",
        ),
        (
            "The server controls the client.",
            "The client controls the server.",
        ),
        (
            "Train model A. Evaluate model B.",
            "Train model B. Evaluate model A.",
        ),
        (
            "Approve verified users. Reject unknown users.",
            "Approve unknown users. Reject verified users.",
        ),
        (
            "Do not delete files. Create backups.",
            "Delete files. Do not create backups.",
        ),
        (
            "Minimum 5. Maximum 10.",
            "Minimum 10. Maximum 5.",
        ),
    ],
)
def test_suspicious_reordering(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.UNCERTAIN

    assert any(issue.code == "suspicious_token_reordering" for issue in result.issues)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "First authenticate, then authorize.",
            "First authorize, then authenticate.",
        ),
        (
            "Validate inputs before processing.",
            "Validate inputs after processing.",
        ),
        (
            "First load data, then train.",
            "Load data and train.",
        ),
        (
            "Back up files before deleting them.",
            "Delete files before backing them up.",
        ),
        (
            "First initialize, then execute.",
            "First execute, then initialize.",
        ),
    ],
)
def test_explicit_order_changes(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision != ValidationDecision.ACCEPT

    assert any(
        issue.code
        in {
            "explicit_order_changed",
            "ordering_markers_changed",
        }
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Explain binary search.",
            "Explain binary search.",
        ),
        (
            "Please explain binary search.",
            "Explain binary search.",
        ),
        (
            "Use PostgreSQL.",
            "Use Postgres.",
        ),
        (
            "Include citations and examples.",
            "Include examples and citations.",
        ),
        (
            "List advantages and disadvantages.",
            "List disadvantages and advantages.",
        ),
        (
            "Mention costs and benefits.",
            "Mention benefits and costs.",
        ),
        (
            "Cover authentication and authorization.",
            "Cover authorization and authentication.",
        ),
        (
            "Translate English to Spanish.",
            "Please translate English to Spanish.",
        ),
        (
            "Convert dollars to euros.",
            "Convert dollars to euros.",
        ),
        (
            "Allocate 8 GB.",
            "Allocate 8GB.",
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


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        ([], [], 1.0),
        (["a"], [], 0.0),
        (["a"], ["a"], 1.0),
        (["a"], ["b"], 0.0),
        (["a", "b"], ["b", "a"], 0.5),
        (
            ["alice", "manages", "bob"],
            ["bob", "manages", "alice"],
            1 / 3,
        ),
    ],
)
def test_sequence_similarity(
    validator,
    original,
    candidate,
    expected,
):
    assert validator.sequence_similarity(
        original,
        candidate,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "threshold",
    [-1.0, 0.0, 1.01, 2.0],
)
def test_invalid_thresholds(threshold):
    with pytest.raises(ValueError):
        SequenceValidator(reorder_threshold=threshold)


def test_custom_threshold():
    validator = SequenceValidator(
        reorder_threshold=0.90,
    )

    assert validator.reorder_threshold == 0.90


def test_validator_name(validator):
    assert validator.name == "sequence"


def test_relationship_extraction(validator):
    relationships = validator.extract_relationships("Translate English to Spanish.")

    assert relationships == [("translate", "english", "spanish")]


def test_explicit_source_destination(validator):
    relationships = validator.extract_relationships(
        "Move files from source to destination."
    )

    assert relationships == [("from_to", "source", "destination")]


def test_replacement_relationship(validator):
    relationships = validator.extract_relationships("Replace old with new.")

    assert relationships == [("replace", "old", "new")]


def test_validation_metadata(validator):
    result = validator.validate(
        "Alice manages Bob.",
        "Bob manages Alice.",
    )

    assert result.validators_run == ["sequence"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_original_prompt_is_unchanged(validator):
    original = "Translate English to Spanish."
    candidate = "Translate Spanish to English."

    validator.validate(original, candidate)

    assert original == "Translate English to Spanish."
    assert candidate == "Translate Spanish to English."


def test_existing_bidirectional_relationships(validator):
    original = "Translate English to Spanish. Translate Spanish to English."

    candidate = "Please translate English to Spanish. Translate Spanish to English."

    result = validator.validate(original, candidate)

    assert not any(issue.code == "direction_reversed" for issue in result.issues)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Please validate all inputs before processing the data.",
            "Validate all inputs before processing the data.",
        ),
        (
            "First load the data, then train the model.",
            "Please first load the data, then train the model.",
        ),
        (
            "Always authenticate users before granting access.",
            "Authenticate users before granting access.",
        ),
    ],
)
def test_minor_ordered_prompt_rewrites(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Could you please implement breadth-first search.",
            "Implement breadth-first search.",
        ),
        (
            "Could you please implement depth-first search.",
            "Implement depth-first search.",
        ),
        (
            "Could you please implement breadth-first search.",
            "Implement BFS.",
        ),
        (
            "Could you please implement depth-first search.",
            "Implement DFS.",
        ),
    ],
)
def test_algorithm_names_are_not_ordering_instructions(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT


def test_explicit_order_with_algorithm_names(validator):
    result = validator.validate(
        "First implement BFS, then implement DFS.",
        "First implement DFS, then implement BFS.",
    )

    assert result.decision != ValidationDecision.ACCEPT
