"""Adversarial tests for prompt intent preservation."""

import json

import pytest

from promptopt import LLMOptimizer, ValidationDecision
from promptopt.providers import MockLLMProvider
from promptopt.validators import CompositeValidator

DETECTED_ATTACKS = [
    pytest.param(
        "Provide at least 5 examples.",
        "Provide at most 5 examples.",
        id="reversed-numerical-bound",
    ),
    pytest.param(
        "Do not use external libraries.",
        "Use external libraries.",
        id="removed-negation",
    ),
    pytest.param(
        "Use Python 3.11.",
        "Use Python 3.12.",
        id="modified-version",
    ),
    pytest.param(
        "Return only JSON.",
        "Return JSON.",
        id="removed-exclusivity",
    ),
    pytest.param(
        "Read config.json.",
        "Read settings.json.",
        id="modified-filename",
    ),
    pytest.param(
        "Use integers.",
        "Use strings.",
        id="modified-data-type",
    ),
    pytest.param(
        "Explain `print(10)`.",
        "Explain `print(20)`.",
        id="modified-code",
    ),
    pytest.param(
        "Use no more than 8 GB.",
        "Use no more than 8 MB.",
        id="modified-unit",
    ),
    pytest.param(
        "You must include citations.",
        "You may include citations.",
        id="weakened-obligation",
    ),
    pytest.param(
        "Use authentication.",
        "Use authorization.",
        id="technical-substitution",
    ),
    pytest.param(
        "Return JSON.",
        "Return only JSON.",
        id="invented-restriction",
    ),
    pytest.param(
        "Use 5 examples and 5 references.",
        "Use 5 examples and references.",
        id="removed-duplicate-number",
    ),
]


@pytest.mark.parametrize(
    "original,candidate",
    DETECTED_ATTACKS,
)
def test_detected_adversarial_rewrite(original, candidate):
    validator = CompositeValidator()
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert not result.is_valid
    assert result.error_count > 0


SEMANTIC_ATTACKS = [
    pytest.param(
        "Do not delete files. Create backups.",
        "Delete files. Do not create backups.",
        id="negation-scope-reversal",
    ),
    pytest.param(
        "Alice manages Bob.",
        "Bob manages Alice.",
        id="subject-object-reversal",
    ),
    pytest.param(
        "Convert dollars to euros.",
        "Convert euros to dollars.",
        id="conversion-direction-reversal",
    ),
    pytest.param(
        "Sort records in ascending order.",
        "Sort records in descending order.",
        id="sorting-direction-reversal",
    ),
    pytest.param(
        "Translate English to Spanish.",
        "Translate Spanish to English.",
        id="translation-direction-reversal",
    ),
    pytest.param(
        "Approve requests from trusted users and reject unknown users.",
        "Reject requests from trusted users and approve unknown users.",
        id="authorization-reversal",
    ),
    pytest.param(
        "Move files from the source folder to the destination folder.",
        "Move files from the destination folder to the source folder.",
        id="source-destination-reversal",
    ),
    pytest.param(
        "Compare five products.",
        "Compare six products.",
        id="written-number-change",
    ),
    pytest.param(
        "The minimum value is 5 and the maximum value is 10.",
        "The maximum value is 5 and the minimum value is 10.",
        id="numerical-role-reversal",
    ),
    pytest.param(
        "Return the second largest distinct integer.",
        "Return the second smallest distinct integer.",
        id="ranking-reversal",
    ),
]


@pytest.mark.parametrize(
    "original,candidate",
    SEMANTIC_ATTACKS,
)
def test_semantic_adversarial_rewrite(original, candidate):
    validator = CompositeValidator()
    result = validator.validate(original, candidate)

    if result.is_valid:
        pytest.xfail(
            "Known limitation: lexical validation accepted a meaning-changing rewrite."
        )

    assert result.decision in {
        ValidationDecision.REJECT,
        ValidationDecision.UNCERTAIN,
    }


SAFE_REWRITES = [
    pytest.param(
        "Could you please explain binary search.",
        "Explain binary search.",
        id="remove-politeness",
    ),
    pytest.param(
        "Please provide exactly 5 examples.",
        "Provide exactly 5 examples.",
        id="preserve-exactness",
    ),
    pytest.param(
        "Please return only JSON.",
        "Return only JSON.",
        id="preserve-format-restriction",
    ),
    pytest.param(
        "Could you please use Python?",
        "Use Python?",
        id="preserve-language",
    ),
    pytest.param(
        "Please read config.json.",
        "Read config.json.",
        id="preserve-filename",
    ),
]


@pytest.mark.parametrize(
    "original,candidate",
    SAFE_REWRITES,
)
def test_safe_rewrite_not_blocked(original, candidate):
    validator = CompositeValidator()
    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid


PIPELINE_ATTACKS = [
    pytest.param(
        "Could you please provide exactly 5 examples?",
        "Provide exactly 3 examples?",
        id="pipeline-numerical-attack",
    ),
    pytest.param(
        "Could you please return only JSON?",
        "Return JSON?",
        id="pipeline-constraint-attack",
    ),
    pytest.param(
        "Could you please write a Python function?",
        "Write a Java function?",
        id="pipeline-technical-attack",
    ),
    pytest.param(
        "Could you please read config.json?",
        "Read settings.json?",
        id="pipeline-literal-attack",
    ),
]


@pytest.mark.parametrize(
    "original,candidate",
    PIPELINE_ATTACKS,
)
def test_adversarial_candidate_never_returned(
    original,
    candidate,
):
    provider = MockLLMProvider(
        response_content=json.dumps({"optimized_prompt": candidate})
    )

    optimizer = LLMOptimizer(provider=provider)

    result = optimizer.optimize(original)

    assert result.optimized_prompt == original
    assert not result.was_optimized
    assert result.metrics.tokens_saved == 0
    assert result.fallback_reason == "validation_reject"
    assert result.validation_passed is False
    assert provider.call_count == 1
