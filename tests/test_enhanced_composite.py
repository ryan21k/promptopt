"""Regression tests for the eight-validator optimization pipeline."""

import json

import pytest

from promptopt import DeterministicOptimizer, LLMOptimizer, ValidationDecision
from promptopt.providers import MockLLMProvider
from promptopt.validators import CompositeValidator

SAFE_COMPRESSIONS = [
    ("I was wondering if you could please explain recursion.", "Explain recursion."),
    ("Could you please return only JSON?", "Return only JSON?"),
    ("Please use exactly 5 examples.", "Use exactly 5 examples."),
    ("Please do not delete files.", "Do not delete files."),
]

UNSAFE_REWRITES = [
    (
        "Could you please translate German to French.",
        "Translate French to German.",
        "sequence",
        "direction_reversed",
    ),
    (
        "Could you please return a sorted list of distinct integers.",
        "Return a sorted list of integers.",
        "modifier",
        "missing_modifier",
    ),
    (
        "Could you please ensure only administrators can delete files.",
        "Administrators can only delete files.",
        "constraint_scope",
        "constraint_scope_changed",
    ),
    (
        "Could you please archive logs before deleting them.",
        "Delete logs before archiving them.",
        "sequence",
        "explicit_order_changed",
    ),
    (
        "Could you please explain the time and space complexity.",
        "Explain the time complexity.",
        "modifier",
        "missing_modifier",
    ),
    (
        "If the connection succeeds, proceed with the upload.",
        "Proceed with the upload.",
        "constraint",
        "missing_constraint",
    ),
]


@pytest.mark.parametrize(("original", "candidate"), SAFE_COMPRESSIONS)
def test_safe_compression_in_composite(original, candidate):
    result = CompositeValidator().validate(original, candidate)
    assert result.decision == ValidationDecision.ACCEPT
    assert result.issues == []


@pytest.mark.parametrize(("original", "candidate"), SAFE_COMPRESSIONS)
@pytest.mark.parametrize("strategy", ["deterministic", "llm"])
def test_safe_compression_in_optimizer(original, candidate, strategy):
    if strategy == "deterministic":
        optimizer = DeterministicOptimizer()
    else:
        provider = MockLLMProvider(
            response_content=json.dumps({"optimized_prompt": candidate})
        )
        optimizer = LLMOptimizer(provider=provider)

    result = optimizer.optimize(original)
    assert result.was_optimized
    assert result.validation_passed is True
    assert result.optimized_prompt == candidate


@pytest.mark.parametrize(
    ("original", "candidate", "validator_name", "issue_code"), UNSAFE_REWRITES
)
def test_unsafe_rewrite_detected(original, candidate, validator_name, issue_code):
    result = CompositeValidator().validate(original, candidate)
    assert result.decision != ValidationDecision.ACCEPT
    assert any(
        issue.validator == validator_name and issue.code == issue_code
        for issue in result.issues
    )


@pytest.mark.parametrize(
    ("original", "candidate", "validator_name", "issue_code"), UNSAFE_REWRITES
)
def test_llm_fallback_preserves_original(
    original, candidate, validator_name, issue_code
):
    provider = MockLLMProvider(
        response_content=json.dumps({"optimized_prompt": candidate})
    )
    optimizer = LLMOptimizer(provider=provider)
    assert optimizer.tokenizer.count_tokens(
        candidate
    ) < optimizer.tokenizer.count_tokens(original)

    result = optimizer.optimize(original)
    assert result.optimized_prompt == original
    assert result.validation_passed is False
    assert result.fallback_reason in {"validation_reject", "validation_uncertain"}
    assert result.metrics.tokens_saved == 0
    assert provider.call_count == 1
    assert any(
        issue.validator == validator_name and issue.code == issue_code
        for issue in result.validation.issues
    )


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use PostgreSQL.", "Use Postgres."),
        ("Process 1,000 records.", "Process 1000 records."),
        ("Use no more than 8 GB.", "Use at most 8GB."),
        ("Include citations and examples.", "Include examples and citations."),
        ("Do not use recursion.", "Don't use recursion."),
    ],
)
def test_known_equivalences(original, candidate):
    assert CompositeValidator().validate(original, candidate).is_valid
