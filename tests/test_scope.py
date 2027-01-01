"""Tests for constraint scope preservation."""

import pytest

from promptopt.schemas import ValidationDecision
from promptopt.validators.normalization import TextNormalizer
from promptopt.validators.scope import (
    ConstraintScope,
    ConstraintScopeValidator,
)


@pytest.fixture
def validator():
    return ConstraintScopeValidator()


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Do not delete files. Create backups.",
            "Delete files. Do not create backups.",
        ),
        (
            "Never share passwords. Store usernames.",
            "Share passwords. Never store usernames.",
        ),
        (
            "Must encrypt files. May compress files.",
            "May encrypt files. Must compress files.",
        ),
        (
            "Only administrators can delete files.",
            "Administrators can only delete files.",
        ),
        (
            "Allow reading without writing.",
            "Allow writing without reading.",
        ),
        (
            "Use at least 5 examples and at most 10 citations.",
            "Use at least 10 citations and at most 5 examples.",
        ),
        (
            "Return exactly 5 examples and 3 citations.",
            "Return exactly 3 citations and 5 examples.",
        ),
        (
            "Always validate inputs. Log errors.",
            "Validate inputs. Always log errors.",
        ),
        (
            "Do not modify source files. Update documentation.",
            "Modify source files. Do not update documentation.",
        ),
        (
            "Must authenticate users. May cache responses.",
            "May authenticate users. Must cache responses.",
        ),
        (
            "Return all records except archived records.",
            "Return archived records except all records.",
        ),
        (
            "Use fewer than 10 threads.",
            "Use fewer than 10 processes.",
        ),
        (
            "Proceed if authentication succeeds.",
            "Proceed if authentication fails.",
        ),
        (
            "Retry unless the connection succeeds.",
            "Retry unless the connection fails.",
        ),
        (
            "Never publish private keys.",
            "Never publish public keys.",
        ),
    ],
)
def test_changed_constraint_scope(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.UNCERTAIN

    assert any(issue.code == "constraint_scope_changed" for issue in result.issues)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Do not delete files.",
            "Don't delete files.",
        ),
        (
            "Please do not delete files.",
            "Do not delete files.",
        ),
        (
            "Use no more than 8 GB.",
            "Use at most 8GB.",
        ),
        (
            "Use no fewer than 5 examples.",
            "Use at least 5 examples.",
        ),
        (
            "Return exclusively JSON.",
            "Return only JSON.",
        ),
        (
            "Must use PostgreSQL.",
            "Must use Postgres.",
        ),
        (
            "Never share passwords.",
            "Never share passwords.",
        ),
        (
            "Please use exactly 5 examples.",
            "Use exactly 5 examples.",
        ),
        (
            "Do not delete the files.",
            "Do not delete files.",
        ),
        (
            "Use at least 1,000 records.",
            "Use at least 1000 records.",
        ),
        (
            "Explain binary search.",
            "Explain binary search.",
        ),
        (
            "",
            "",
        ),
    ],
)
def test_preserved_constraint_scope(
    validator,
    original,
    candidate,
):
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT
    assert result.issues == []


def test_prohibition_extraction(validator):
    scopes = validator.extract_scopes("Do not delete files.")

    assert scopes == [
        ConstraintScope(
            constraint="prohibition",
            left_context=(),
            right_context=("delete", "files"),
        )
    ]


def test_exclusivity_extraction(validator):
    scopes = validator.extract_scopes("Only administrators can delete files.")

    assert scopes == [
        ConstraintScope(
            constraint="exclusivity",
            left_context=(),
            right_context=(
                "administrators",
                "can",
                "delete",
                "files",
            ),
        )
    ]


def test_exclusion_extraction(validator):
    scopes = validator.extract_scopes("Allow reading without writing.")

    assert scopes == [
        ConstraintScope(
            constraint="exclusion",
            left_context=("allow", "reading"),
            right_context=("writing",),
        )
    ]


def test_multiple_constraints(validator):
    scopes = validator.extract_scopes("Must encrypt files. May compress files.")

    assert len(scopes) == 2

    assert scopes[0].constraint == "obligation"
    assert scopes[0].right_context == (
        "encrypt",
        "files",
    )

    assert scopes[1].constraint == "permission"
    assert scopes[1].right_context == (
        "compress",
        "files",
    )


def test_longest_constraint_match(validator):
    scopes = validator.extract_scopes("Must not delete files.")

    assert len(scopes) == 1
    assert scopes[0].constraint == "prohibition"


def test_decimal_preservation(validator):
    scopes = validator.extract_scopes("Use at most 2.5 GB.")

    assert scopes[0].right_context == (
        "2.5",
        "gb",
    )


def test_version_preservation(validator):
    scopes = validator.extract_scopes("Must use Python 3.11.")

    assert scopes[0].right_context == (
        "use",
        "python",
        "3.11",
    )


def test_newline_clause_boundaries(validator):
    scopes = validator.extract_scopes("Do not delete files.\nCreate backups.")

    assert len(scopes) == 1

    assert scopes[0].right_context == (
        "delete",
        "files",
    )


def test_no_constraints(validator):
    assert validator.extract_scopes("Explain binary search.") == []


def test_repeated_constraints(validator):
    result = validator.validate(
        "Never delete files. Never share passwords.",
        "Never delete files. Never share usernames.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN

    assert len(result.issues) == 1


def test_independent_clause_reordering(validator):
    result = validator.validate(
        "Never share passwords. Must encrypt files.",
        "Must encrypt files. Never share passwords.",
    )

    assert result.decision == ValidationDecision.ACCEPT


def test_missing_constraint_handled_separately(validator):
    result = validator.validate(
        "Never delete files.",
        "Delete files.",
    )

    # Missing constraints are handled by the
    # original ConstraintValidator.
    assert result.issues == []


def test_added_constraint_handled_separately(validator):
    result = validator.validate(
        "Delete files.",
        "Never delete files.",
    )

    assert result.issues == []


@pytest.mark.parametrize(
    "window",
    [0, -1, -5],
)
def test_invalid_context_window(window):
    with pytest.raises(ValueError):
        ConstraintScopeValidator(
            context_window=window,
        )


def test_custom_context_window():
    validator = ConstraintScopeValidator(
        context_window=2,
    )

    scopes = validator.extract_scopes("Do not delete important files.")

    assert scopes[0].right_context == (
        "delete",
        "important",
    )


def test_custom_normalizer():
    normalizer = TextNormalizer()

    validator = ConstraintScopeValidator(
        normalizer=normalizer,
    )

    assert validator.normalizer is normalizer


def test_validator_name(validator):
    assert validator.name == "constraint_scope"


def test_validation_metadata(validator):
    result = validator.validate(
        "Never delete files.",
        "Never create backups.",
    )

    assert result.validators_run == ["constraint_scope"]

    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_issue_context_values(validator):
    result = validator.validate(
        "Do not delete files.",
        "Do not create backups.",
    )

    issue = result.issues[0]

    assert issue.original_value == ("[prohibition] delete files")

    assert issue.candidate_value == ("[prohibition] create backups")


def test_original_prompt_is_unchanged(validator):
    original = "Never delete files."
    candidate = "Never create backups."

    validator.validate(original, candidate)

    assert original == "Never delete files."
    assert candidate == "Never create backups."
