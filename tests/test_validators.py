from time import perf_counter

import pytest
from pydantic import ValidationError

from promptopt.schemas import (
    ValidationDecision,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators import (
    BaseValidator,
    CompositeValidator,
    ConstraintValidator,
    LiteralValidator,
    NumericalValidator,
    SimilarityValidator,
    TechnicalValidator,
)


def make_issue(
    severity: ValidationSeverity,
) -> ValidationIssue:
    return ValidationIssue(
        validator="test_validator",
        code="test_issue",
        message="Test validation issue.",
        severity=severity,
    )


def test_validation_issue():
    issue = ValidationIssue(
        validator="numerical",
        code="missing_number",
        message="A numerical requirement was removed.",
        severity=ValidationSeverity.ERROR,
        original_value="5",
        candidate_value=None,
    )

    assert issue.validator == "numerical"
    assert issue.code == "missing_number"
    assert issue.severity == ValidationSeverity.ERROR
    assert issue.original_value == "5"
    assert issue.candidate_value is None


def test_validation_accept():
    result = ValidationResult(
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid is True


def test_validation_reject():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.ERROR)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.is_valid is False


def test_validation_uncertain():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.WARNING)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.is_valid is False


def test_info_does_not_block_validation():
    result = ValidationResult(
        issues=[make_issue(ValidationSeverity.INFO)],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid is True


def test_error_takes_priority():
    result = ValidationResult(
        issues=[
            make_issue(ValidationSeverity.INFO),
            make_issue(ValidationSeverity.WARNING),
            make_issue(ValidationSeverity.ERROR),
        ],
        validators_run=["test_validator"],
    )

    assert result.decision == ValidationDecision.REJECT


def test_issue_counts():
    result = ValidationResult(
        issues=[
            make_issue(ValidationSeverity.ERROR),
            make_issue(ValidationSeverity.ERROR),
            make_issue(ValidationSeverity.WARNING),
            make_issue(ValidationSeverity.INFO),
        ],
        validators_run=["test_validator"],
    )

    assert result.error_count == 2
    assert result.warning_count == 1
    assert result.info_count == 1


def test_default_validation_result():
    result = ValidationResult()

    assert result.issues == []
    assert result.validators_run == []
    assert result.similarity_score is None
    assert result.latency_ms == 0.0
    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.is_valid is False


def test_validation_result_isolation():
    first = ValidationResult()
    second = ValidationResult()

    first.issues.append(make_issue(ValidationSeverity.ERROR))
    first.validators_run.append("test_validator")

    assert second.issues == []
    assert second.validators_run == []


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_valid_similarity_score(score):
    result = ValidationResult(
        similarity_score=score,
    )

    assert result.similarity_score == score


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_invalid_similarity_score(score):
    with pytest.raises(ValidationError):
        ValidationResult(similarity_score=score)


def test_invalid_validation_latency():
    with pytest.raises(ValidationError):
        ValidationResult(latency_ms=-1.0)


def test_invalid_severity():
    with pytest.raises(ValidationError):
        ValidationIssue(
            validator="test_validator",
            code="test_issue",
            message="Test issue.",
            severity="invalid",
        )


def test_dynamic_validation_decision():
    result = ValidationResult(
        validators_run=["test_validator"],
    )

    assert result.is_valid is True

    result.issues.append(make_issue(ValidationSeverity.ERROR))

    assert result.decision == ValidationDecision.REJECT
    assert result.is_valid is False


class DummyValidator(BaseValidator):
    """Concrete validator used for interface testing."""

    @property
    def name(self) -> str:
        return "dummy"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        start_time = perf_counter()
        issues = []

        if original_prompt != candidate_prompt:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="prompt_changed",
                    message="The prompt was changed.",
                    severity=ValidationSeverity.WARNING,
                    original_value=original_prompt,
                    candidate_value=candidate_prompt,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )


def test_abstract_validator():
    with pytest.raises(TypeError):
        BaseValidator()


def test_validator_inheritance():
    validator = DummyValidator()

    assert isinstance(validator, BaseValidator)


def test_validator_name():
    validator = DummyValidator()

    assert validator.name == "dummy"


def test_validator_accept():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert isinstance(result, ValidationResult)
    assert result.is_valid is True
    assert result.decision == ValidationDecision.ACCEPT
    assert result.issues == []


def test_validator_uncertain():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain iteration.",
    )

    assert result.is_valid is False
    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1


def test_validator_metadata():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.validators_run == ["dummy"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_validator_issue_details():
    validator = DummyValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain iteration.",
    )

    issue = result.issues[0]

    assert issue.validator == "dummy"
    assert issue.code == "prompt_changed"
    assert issue.severity == ValidationSeverity.WARNING
    assert issue.original_value == "Explain recursion."
    assert issue.candidate_value == "Explain iteration."


def test_build_result_defaults():
    validator = DummyValidator()

    result = validator._build_result(
        start_time=perf_counter(),
    )

    assert result.issues == []
    assert result.similarity_score is None
    assert result.validators_run == ["dummy"]
    assert result.is_valid is True


def test_build_result_similarity():
    validator = DummyValidator()

    result = validator._build_result(
        start_time=perf_counter(),
        similarity_score=0.85,
    )

    assert result.similarity_score == 0.85


def test_build_result_issue_isolation():
    validator = DummyValidator()

    issues = [
        make_issue(ValidationSeverity.ERROR),
    ]

    result = validator._build_result(
        start_time=perf_counter(),
        issues=issues,
    )

    issues.clear()

    assert result.error_count == 1
    assert result.decision == ValidationDecision.REJECT


def test_literal_validator_name():
    validator = LiteralValidator()

    assert validator.name == "literal"


def test_literal_validator_inheritance():
    assert isinstance(LiteralValidator(), BaseValidator)


@pytest.mark.parametrize(
    "literal",
    [
        "`print(10)`",
        "```python\nprint(10)\n```",
        '"Hello World"',
        "'Hello World'",
        "“Hello World”",
        "https://example.com/api",
        r"C:\Users\config.json",
        "/etc/config.json",
        "settings.json",
        '{"value": 10}',
        "[1, 2, 3]",
    ],
)
def test_extract_protected_literal(literal):
    validator = LiteralValidator()

    assert validator.extract_literals(f"Explain {literal}") == [literal]


def test_extract_multiple_literals():
    validator = LiteralValidator()

    prompt = (
        "Read config.json, visit https://example.com, "
        'and explain `print(10)` using "Hello World".'
    )

    assert validator.extract_literals(prompt) == [
        "config.json",
        "https://example.com",
        "`print(10)`",
        '"Hello World"',
    ]


def test_literal_safe_compression():
    validator = LiteralValidator()

    result = validator.validate(
        "Could you please explain `print(10)`?",
        "Explain `print(10)`?",
    )

    assert result.is_valid is True
    assert result.issues == []


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Explain `print(10)`.", "Explain `print(20)`."),
        ("Read config.json.", "Read settings.json."),
        ('Return "Hello World".', 'Return "Hello".'),
        (
            "Visit https://example.com.",
            "Visit https://example.org.",
        ),
        (
            r"Open C:\Users\config.json",
            r"Open C:\Users\settings.json",
        ),
        (
            "Read /etc/config.json.",
            "Read /etc/settings.json.",
        ),
        (
            'Process {"value": 10}',
            'Process {"value": 20}',
        ),
        (
            "Process [1, 2, 3]",
            "Process [1, 2]",
        ),
        (
            "```python\nprint(10)\n```",
            "```python\nprint(20)\n```",
        ),
    ],
)
def test_modified_literal(original, candidate):
    validator = LiteralValidator()

    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 2

    assert {issue.code for issue in result.issues} == {
        "missing_literal",
        "added_literal",
    }


def test_removed_literal():
    validator = LiteralValidator()

    result = validator.validate(
        "Summarize https://example.com.",
        "Summarize the website.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "missing_literal"


def test_added_literal():
    validator = LiteralValidator()

    result = validator.validate(
        "Explain the function.",
        "Explain `calculate_total()`.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "added_literal"


def test_removed_duplicate_literal():
    validator = LiteralValidator()

    result = validator.validate(
        "Compare config.json with config.json.",
        "Explain config.json.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.issues[0].code == "missing_literal"


def test_added_duplicate_literal():
    validator = LiteralValidator()

    result = validator.validate(
        "Read config.json.",
        "Compare config.json with config.json.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.issues[0].code == "added_literal"


def test_literal_order_changed():
    validator = LiteralValidator()

    result = validator.validate(
        'Copy "A" to "B".',
        'Copy "B" to "A".',
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "literal_order_changed"


def test_literal_case_sensitive_comparison():
    validator = LiteralValidator()

    result = validator.validate(
        "Read config.json.",
        "Read Config.json.",
    )

    assert result.decision == ValidationDecision.REJECT


def test_no_protected_literals():
    validator = LiteralValidator()

    result = validator.validate(
        "Please explain binary search.",
        "Explain binary search.",
    )

    assert result.is_valid is True


def test_literal_empty_prompts():
    validator = LiteralValidator()

    result = validator.validate("", "")

    assert result.is_valid is True
    assert result.issues == []


def test_literal_validation_metadata():
    validator = LiteralValidator()

    result = validator.validate(
        "Read config.json.",
        "Read config.json.",
    )

    assert result.validators_run == ["literal"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_contractions_are_not_quoted_literals():
    validator = LiteralValidator()

    assert validator.extract_literals("Don't change what isn't necessary.") == []


def test_code_block_preserved_as_single_literal():
    validator = LiteralValidator()

    code = '```python\nprint("Hello")\n```'

    assert validator.extract_literals(code) == [code]


def test_url_trailing_punctuation():
    validator = LiteralValidator()

    assert validator.extract_literals("Visit https://example.com.") == [
        "https://example.com"
    ]


def test_numerical_validator_name():
    assert NumericalValidator().name == "numerical"


def test_numerical_validator_inheritance():
    assert isinstance(NumericalValidator(), BaseValidator)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("5", "5"),
        ("-10", "-10"),
        ("+25", "+25"),
        ("3.14", "3.14"),
        ("1,000", "1000"),
        ("1,000,000", "1000000"),
        ("95%", "95%"),
        ("12.5 %", "12.5%"),
        ("$100", "$100"),
        ("€50", "€50"),
        ("£25", "£25"),
        ("1e-5", "1e-5"),
        ("2.5e+3", "2.5e+3"),
        ("3.11.2", "3.11.2"),
        ("v2.0", "v2.0"),
        ("500 ms", "500ms"),
        ("10 GB", "10GB"),
        ("25 kg", "25kg"),
        ("1/2", "1/2"),
        ("3/4", "3/4"),
        ("5-10", "5-10"),
        ("20–30", "20–30"),
    ],
)
def test_extract_numerical_expression(
    expression,
    expected,
):
    validator = NumericalValidator()

    assert validator.extract_numbers(f"Use {expression}.") == [expected]


def test_extract_multiple_numbers():
    validator = NumericalValidator()

    prompt = (
        "Use Python 3.11.2, process 1,000 records, "
        "achieve 95% accuracy, use 8 GB, "
        "and maintain a threshold of 1e-5."
    )

    assert validator.extract_numbers(prompt) == [
        "3.11.2",
        "1000",
        "95%",
        "8GB",
        "1e-5",
    ]


def test_numerical_safe_compression():
    validator = NumericalValidator()

    result = validator.validate(
        "Could you please provide 5 examples?",
        "Provide 5 examples?",
    )

    assert result.is_valid is True
    assert result.issues == []


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Provide 5 examples.", "Provide 3 examples."),
        ("Maintain 95% accuracy.", "Maintain 90% accuracy."),
        ("Use Python 3.11.", "Use Python 3.12."),
        ("Use Python 3.10.", "Use Python 3.1."),
        ("Set temperature to -10.", "Set temperature to 10."),
        ("Use 500 ms.", "Use 500 seconds."),
        ("Allocate 8 GB.", "Allocate 8 MB."),
        ("Budget $100.", "Budget $50."),
        ("Budget $100.", "Budget €100."),
        ("Use 1e-5.", "Use 1e-3."),
        ("Use version 3.11.2.", "Use version 3.11.3."),
        ("Use 1/2.", "Use 1/3."),
        ("Use 5-10 items.", "Use 5-20 items."),
    ],
)
def test_modified_numerical_requirement(
    original,
    candidate,
):
    validator = NumericalValidator()

    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 2

    assert {issue.code for issue in result.issues} == {
        "missing_number",
        "added_number",
    }


def test_removed_number():
    validator = NumericalValidator()

    result = validator.validate(
        "Provide 5 examples.",
        "Provide examples.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "missing_number"


def test_added_number():
    validator = NumericalValidator()

    result = validator.validate(
        "Provide examples.",
        "Provide 5 examples.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "added_number"


def test_removed_duplicate_number():
    validator = NumericalValidator()

    result = validator.validate(
        "Use 5 inputs and 5 outputs.",
        "Use 5 inputs.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.issues[0].code == "missing_number"


def test_added_duplicate_number():
    validator = NumericalValidator()

    result = validator.validate(
        "Use 5 inputs.",
        "Use 5 inputs and 5 outputs.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.issues[0].code == "added_number"


def test_number_order_changed():
    validator = NumericalValidator()

    result = validator.validate(
        "Set minimum to 5 and maximum to 10.",
        "Set minimum to 10 and maximum to 5.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "number_order_changed"


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Process 1,000 records.", "Process 1000 records."),
        ("Maintain 95 % accuracy.", "Maintain 95% accuracy."),
        ("Use 500 ms.", "Use 500ms."),
        ("Allocate 8 GB.", "Allocate 8GB."),
        ("Budget $ 100.", "Budget $100."),
    ],
)
def test_numerical_format_normalization(
    original,
    candidate,
):
    validator = NumericalValidator()

    result = validator.validate(original, candidate)

    assert result.is_valid is True


def test_no_numerical_requirements():
    validator = NumericalValidator()

    result = validator.validate(
        "Please explain binary search.",
        "Explain binary search.",
    )

    assert result.is_valid is True


def test_numerical_empty_prompts():
    validator = NumericalValidator()

    result = validator.validate("", "")

    assert result.is_valid is True
    assert result.issues == []


def test_numerical_validation_metadata():
    validator = NumericalValidator()

    result = validator.validate(
        "Provide 5 examples.",
        "Provide 5 examples.",
    )

    assert result.validators_run == ["numerical"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_constraint_validator_name():
    assert ConstraintValidator().name == "constraint"


def test_constraint_validator_inheritance():
    assert isinstance(
        ConstraintValidator(),
        BaseValidator,
    )


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("do not", "prohibition"),
        ("don't", "prohibition"),
        ("must not", "prohibition"),
        ("mustn't", "prohibition"),
        ("not", "negation"),
        ("never", "absolute_prohibition"),
        ("cannot", "inability"),
        ("can't", "inability"),
        ("should not", "negative_recommendation"),
        ("no", "negative_quantity"),
        ("only", "exclusivity"),
        ("exclusively", "exclusivity"),
        ("must", "obligation"),
        ("have to", "obligation"),
        ("required to", "obligation"),
        ("may", "permission"),
        ("optional", "optionality"),
        ("should", "recommendation"),
        ("at least", "lower_bound"),
        ("no fewer than", "lower_bound"),
        ("at most", "upper_bound"),
        ("no more than", "upper_bound"),
        ("greater than", "strict_lower_bound"),
        ("less than", "strict_upper_bound"),
        ("exactly", "exactness"),
        ("without", "exclusion"),
        ("exclude", "exclude"),
        ("except", "exception"),
        ("if", "conditional"),
        ("unless", "negative_conditional"),
        ("otherwise", "alternative"),
        ("include", "inclusion"),
        ("always", "universal_requirement"),
        ("preferably", "preference"),
    ],
)
def test_extract_constraint(phrase, expected):
    validator = ConstraintValidator()

    assert validator.extract_constraints(phrase) == [expected]


def test_extract_multiple_constraints():
    validator = ConstraintValidator()

    prompt = (
        "You must provide at least 5 examples, "
        "only use Python, and never use external libraries."
    )

    assert validator.extract_constraints(prompt) == [
        "obligation",
        "lower_bound",
        "exclusivity",
        "absolute_prohibition",
    ]


def test_constraint_safe_compression():
    validator = ConstraintValidator()

    result = validator.validate(
        "Could you please return only JSON?",
        "Return only JSON?",
    )

    assert result.is_valid is True
    assert result.issues == []


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Do not use external libraries.",
            "Use external libraries.",
        ),
        (
            "Return only JSON.",
            "Return JSON.",
        ),
        (
            "Never modify files.",
            "Modify files.",
        ),
        (
            "Solve without recursion.",
            "Solve using recursion.",
        ),
        (
            "Always validate inputs.",
            "Validate inputs.",
        ),
        (
            "Provide exactly 5 examples.",
            "Provide 5 examples.",
        ),
        (
            "Include citations.",
            "Provide a response.",
        ),
        (
            "Use Python if available.",
            "Use Python.",
        ),
    ],
)
def test_removed_constraint(original, candidate):
    validator = ConstraintValidator()

    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "missing_constraint"


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Provide at least 5 examples.",
            "Provide at most 5 examples.",
        ),
        (
            "You must include citations.",
            "You should include citations.",
        ),
        (
            "You may use Python.",
            "You must use Python.",
        ),
        (
            "Use less than 10 GB.",
            "Use at most 10 GB.",
        ),
        (
            "Use greater than 5.",
            "Use at least 5.",
        ),
        (
            "Use Python unless unavailable.",
            "Use Python if unavailable.",
        ),
        (
            "You should validate inputs.",
            "You should not validate inputs.",
        ),
        (
            "You must not use recursion.",
            "You must use recursion.",
        ),
    ],
)
def test_modified_constraint(original, candidate):
    validator = ConstraintValidator()

    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 2

    assert {issue.code for issue in result.issues} == {
        "missing_constraint",
        "added_constraint",
    }


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        (
            "Do not use recursion.",
            "Don't use recursion.",
        ),
        (
            "Return exclusively JSON.",
            "Return only JSON.",
        ),
        (
            "Provide no fewer than 5 examples.",
            "Provide at least 5 examples.",
        ),
        (
            "Use no more than 8 GB.",
            "Use at most 8 GB.",
        ),
        (
            "You have to validate inputs.",
            "You must validate inputs.",
        ),
        (
            "Do not use recursion.",
            "Don’t use recursion.",
        ),
    ],
)
def test_equivalent_constraints(original, candidate):
    validator = ConstraintValidator()

    result = validator.validate(original, candidate)

    assert result.is_valid is True
    assert result.issues == []


def test_added_constraint():
    validator = ConstraintValidator()

    result = validator.validate(
        "Return JSON.",
        "Return only JSON.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "added_constraint"


def test_removed_duplicate_constraint():
    validator = ConstraintValidator()

    result = validator.validate(
        "Never modify files and never expose credentials.",
        "Never modify files and expose credentials.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "missing_constraint"


def test_added_duplicate_constraint():
    validator = ConstraintValidator()

    result = validator.validate(
        "Never modify files and expose credentials.",
        "Never modify files and never expose credentials.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "added_constraint"


def test_constraint_order_changed():
    validator = ConstraintValidator()

    result = validator.validate(
        "Always validate inputs and never expose credentials.",
        "Never expose credentials and always validate inputs.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "constraint_order_changed"


def test_constraint_word_boundaries():
    validator = ConstraintValidator()

    assert validator.extract_constraints("notification notebook mayonnaise") == []


def test_constraint_case_insensitivity():
    validator = ConstraintValidator()

    assert validator.extract_constraints("DO NOT use recursion.") == ["prohibition"]


def test_constraint_longest_phrase_matching():
    validator = ConstraintValidator()

    assert validator.extract_constraints("You must not use recursion.") == [
        "prohibition"
    ]


def test_constraint_whitespace_normalization():
    validator = ConstraintValidator()

    assert validator.extract_constraints("Provide at   least 5 examples.") == [
        "lower_bound"
    ]


def test_no_constraints():
    validator = ConstraintValidator()

    result = validator.validate(
        "Please explain binary search.",
        "Explain binary search.",
    )

    assert result.is_valid is True


def test_constraint_empty_prompts():
    validator = ConstraintValidator()

    result = validator.validate("", "")

    assert result.is_valid is True
    assert result.issues == []


def test_constraint_validation_metadata():
    validator = ConstraintValidator()

    result = validator.validate(
        "Return only JSON.",
        "Return only JSON.",
    )

    assert result.validators_run == ["constraint"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_technical_validator_name():
    assert TechnicalValidator().name == "technical"


def test_technical_validator_inheritance():
    assert isinstance(TechnicalValidator(), BaseValidator)


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("Python", "python"),
        ("Java", "java"),
        ("JavaScript", "javascript"),
        ("JS", "javascript"),
        ("TypeScript", "typescript"),
        ("TS", "typescript"),
        ("C++", "c++"),
        ("C#", "c#"),
        ("React.js", "react"),
        ("Next.js", "next.js"),
        ("Node.js", "node.js"),
        ("FastAPI", "fastapi"),
        ("PostgreSQL", "postgresql"),
        ("Postgres", "postgresql"),
        ("MongoDB", "mongodb"),
        ("integers", "integer"),
        ("strings", "string"),
        ("linked list", "linked list"),
        ("binary search tree", "binary search tree"),
        ("binary search", "binary search"),
        ("BFS", "breadth-first search"),
        ("DFS", "depth-first search"),
        ("random forest", "random forest"),
        ("linear regression", "linear regression"),
        ("logistic regression", "logistic regression"),
        ("RAG", "rag"),
        ("retrieval-augmented generation", "rag"),
        ("JSON", "json"),
        ("CSV", "csv"),
        ("Markdown", "markdown"),
        ("Docker", "docker"),
        ("K8s", "kubernetes"),
        ("IPv4", "ipv4"),
        ("IPv6", "ipv6"),
        ("RBAC", "rbac"),
        ("multithreading", "multithreading"),
        ("multiprocessing", "multiprocessing"),
        ("unit tests", "unit testing"),
        ("pytest", "pytest"),
        ("scikit-learn", "scikit-learn"),
    ],
)
def test_extract_technical_term(term, expected):
    validator = TechnicalValidator()

    assert validator.extract_terms(term) == [expected]


def test_extract_multiple_technical_terms():
    validator = TechnicalValidator()

    prompt = (
        "Build a REST API using Python, FastAPI, "
        "PostgreSQL, and pgvector for RAG. "
        "Return JSON."
    )

    assert validator.extract_terms(prompt) == [
        "rest api",
        "python",
        "fastapi",
        "postgresql",
        "pgvector",
        "rag",
        "json",
    ]


def test_technical_safe_compression():
    validator = TechnicalValidator()

    result = validator.validate(
        "Could you please implement binary search in Python?",
        "Implement binary search in Python?",
    )

    assert result.is_valid is True
    assert result.issues == []


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use Python.", "Use Java."),
        ("Use JavaScript.", "Use TypeScript."),
        ("Use C++.", "Use C#."),
        ("Build with FastAPI.", "Build with Flask."),
        ("Use PostgreSQL.", "Use MySQL."),
        ("Return JSON.", "Return CSV."),
        ("Use integers.", "Use strings."),
        ("Use binary search.", "Use linear search."),
        ("Use merge sort.", "Use quick sort."),
        ("Use random forest.", "Use decision tree."),
        ("Use linear regression.", "Use logistic regression."),
        ("Use authentication.", "Use authorization."),
        ("Use encryption.", "Use hashing."),
        ("Use multithreading.", "Use multiprocessing."),
        ("Use IPv4.", "Use IPv6."),
        ("Use HTTP.", "Use HTTPS."),
        ("Write unit tests.", "Write integration tests."),
        ("Use a classifier.", "Use a regressor."),
    ],
)
def test_modified_technical_requirement(original, candidate):
    validator = TechnicalValidator()

    result = validator.validate(original, candidate)

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 2

    assert {issue.code for issue in result.issues} == {
        "missing_technical_term",
        "added_technical_term",
    }


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use PostgreSQL.", "Use Postgres."),
        ("Use JavaScript.", "Use JS."),
        ("Use TypeScript.", "Use TS."),
        ("Use React.js.", "Use React."),
        ("Use Node.js.", "Use NodeJS."),
        ("Use Kubernetes.", "Use K8s."),
        (
            "Use retrieval-augmented generation.",
            "Use RAG.",
        ),
        (
            "Use breadth-first search.",
            "Use BFS.",
        ),
    ],
)
def test_equivalent_technical_terms(original, candidate):
    validator = TechnicalValidator()

    result = validator.validate(original, candidate)

    assert result.is_valid is True
    assert result.issues == []


def test_removed_technical_term():
    validator = TechnicalValidator()

    result = validator.validate(
        "Implement binary search in Python.",
        "Implement binary search.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "missing_technical_term"
    assert result.issues[0].original_value == "python"


def test_added_technical_term():
    validator = TechnicalValidator()

    result = validator.validate(
        "Implement binary search.",
        "Implement binary search in Python.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1
    assert result.issues[0].code == "added_technical_term"
    assert result.issues[0].candidate_value == "python"


def test_removed_duplicate_technical_term():
    validator = TechnicalValidator()

    result = validator.validate(
        "Read JSON and return JSON.",
        "Read and return JSON.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1


def test_added_duplicate_technical_term():
    validator = TechnicalValidator()

    result = validator.validate(
        "Read and return JSON.",
        "Read JSON and return JSON.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count == 1


def test_technical_term_order_changed():
    validator = TechnicalValidator()

    result = validator.validate(
        "Convert Python code to Java.",
        "Convert Java code to Python.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "technical_term_order_changed"


def test_technical_longest_phrase_matching():
    validator = TechnicalValidator()

    assert validator.extract_terms("Use a binary search tree.") == [
        "binary search tree"
    ]


def test_technical_word_boundaries():
    validator = TechnicalValidator()

    assert validator.extract_terms("javascripted pythonic javafoo") == []


def test_technical_special_characters():
    validator = TechnicalValidator()

    assert validator.extract_terms("Use C++, C#, and Node.js.") == [
        "c++",
        "c#",
        "node.js",
    ]


def test_technical_case_insensitivity():
    validator = TechnicalValidator()

    assert validator.extract_terms("PYTHON fastapi POSTGRESQL") == [
        "python",
        "fastapi",
        "postgresql",
    ]


def test_technical_whitespace_normalization():
    validator = TechnicalValidator()

    assert validator.extract_terms("Use binary   search.") == ["binary search"]


def test_no_technical_terms():
    validator = TechnicalValidator()

    result = validator.validate(
        "Please explain the weather.",
        "Explain the weather.",
    )

    assert result.is_valid is True


def test_technical_empty_prompts():
    validator = TechnicalValidator()

    result = validator.validate("", "")

    assert result.is_valid is True
    assert result.issues == []


def test_technical_validation_metadata():
    validator = TechnicalValidator()

    result = validator.validate(
        "Use Python.",
        "Use Python.",
    )

    assert result.validators_run == ["technical"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is None


def test_similarity_validator_name():
    assert SimilarityValidator().name == "similarity"


def test_similarity_validator_inheritance():
    assert isinstance(SimilarityValidator(), BaseValidator)


def test_similarity_default_thresholds():
    validator = SimilarityValidator()

    assert validator.accept_threshold == 0.80
    assert validator.reject_threshold == 0.50


def test_similarity_custom_thresholds():
    validator = SimilarityValidator(
        accept_threshold=0.95,
        reject_threshold=0.60,
    )

    assert validator.accept_threshold == 0.95
    assert validator.reject_threshold == 0.60


@pytest.mark.parametrize(
    ("accept", "reject"),
    [
        (1.1, 0.5),
        (0.8, -0.1),
        (0.5, 0.8),
        (0.5, 0.5),
        (float("nan"), 0.5),
        (0.8, float("inf")),
    ],
)
def test_invalid_similarity_thresholds(accept, reject):
    with pytest.raises(ValueError):
        SimilarityValidator(
            accept_threshold=accept,
            reject_threshold=reject,
        )


def test_similarity_tokenization():
    validator = SimilarityValidator()

    assert validator.tokenize("Could you please explain binary search.") == [
        "explain",
        "binary",
        "search",
    ]


def test_similarity_preserve_negation():
    validator = SimilarityValidator()

    assert validator.tokenize("Never use recursion without validation.") == [
        "never",
        "use",
        "recursion",
        "without",
        "validation",
    ]


def test_similarity_case_normalization():
    validator = SimilarityValidator()

    assert validator.tokenize("PYTHON Python python") == ["python", "python", "python"]


def test_similarity_unicode():
    validator = SimilarityValidator()

    assert validator.tokenize("Explain café.") == ["explain", "café"]


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["c", "d"], 0.0),
        (["a", "b", "c"], ["a", "b"], 2 / 3),
        ([], [], 1.0),
        (["a"], [], 0.0),
        ([], ["a"], 0.0),
        (["a", "a"], ["a"], 1.0),
    ],
)
def test_jaccard_similarity(original, candidate, expected):
    assert SimilarityValidator.jaccard_similarity(original, candidate) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["c", "d"], 0.0),
        (["a", "b", "c"], ["a", "b"], (2 / 3) ** 0.5),
        ([], [], 1.0),
        (["a"], [], 0.0),
        ([], ["a"], 0.0),
        (["a", "a", "b"], ["a", "b"], 3 / (10**0.5)),
    ],
)
def test_cosine_similarity(original, candidate, expected):
    assert SimilarityValidator.cosine_similarity(original, candidate) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("original", "candidate", "expected"),
    [
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["c", "d"], 0.0),
        (["a", "b", "c"], ["a", "b"], 2 / 3),
        (["a", "a"], ["a"], 0.5),
        (["a"], ["a", "b"], 1.0),
        ([], [], 1.0),
        (["a"], [], 0.0),
        ([], ["a"], 0.0),
    ],
)
def test_word_coverage(original, candidate, expected):
    assert SimilarityValidator.word_coverage(original, candidate) == pytest.approx(
        expected
    )


def test_combined_similarity():
    validator = SimilarityValidator()

    expected = 0.20 * (2 / 3) + 0.30 * ((2 / 3) ** 0.5) + 0.50 * (2 / 3)

    assert validator.calculate_similarity(
        "Python function integer",
        "Python function",
    ) == pytest.approx(expected)


def test_similarity_safe_compression():
    validator = SimilarityValidator()

    result = validator.validate(
        "Could you please explain binary search.",
        "Explain binary search.",
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.similarity_score == pytest.approx(1.0)
    assert result.issues == []


def test_similarity_reject():
    validator = SimilarityValidator()

    result = validator.validate(
        "Explain photosynthesis.",
        "Describe basketball.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.similarity_score == 0.0
    assert result.error_count == 1
    assert result.issues[0].code == "low_lexical_similarity"


def test_similarity_uncertain():
    validator = SimilarityValidator()

    result = validator.validate(
        "Python function integer",
        "Python function",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "uncertain_lexical_similarity"


def test_similarity_custom_threshold_decision():
    validator = SimilarityValidator(
        accept_threshold=0.95,
        reject_threshold=0.60,
    )

    result = validator.validate(
        "Explain binary search time and space complexity.",
        "Explain binary search time complexity.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN


def test_similarity_identical_prompts():
    validator = SimilarityValidator()

    result = validator.validate(
        "Explain machine learning.",
        "Explain machine learning.",
    )

    assert result.is_valid is True
    assert result.similarity_score == pytest.approx(1.0)


def test_similarity_empty_prompts():
    validator = SimilarityValidator()

    result = validator.validate("", "")

    assert result.is_valid is True
    assert result.similarity_score == 1.0


def test_similarity_empty_candidate():
    validator = SimilarityValidator()

    result = validator.validate("Explain recursion.", "")

    assert result.decision == ValidationDecision.REJECT
    assert result.issues[0].code == "empty_similarity_candidate"


def test_similarity_empty_original():
    validator = SimilarityValidator()

    result = validator.validate("", "Explain recursion.")

    assert result.decision == ValidationDecision.REJECT


def test_similarity_stop_words_only():
    validator = SimilarityValidator()

    result = validator.validate("Please", "Could you")

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.issues[0].code == "insufficient_lexical_evidence"


def test_similarity_stop_words_empty_candidate():
    validator = SimilarityValidator()

    result = validator.validate("Please", "")

    assert result.decision == ValidationDecision.REJECT


def test_similarity_metadata():
    validator = SimilarityValidator()

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.validators_run == ["similarity"]
    assert result.latency_ms >= 0.0
    assert result.similarity_score is not None
    assert 0.0 <= result.similarity_score <= 1.0


def test_similarity_accept_threshold_boundary():
    validator = SimilarityValidator(
        accept_threshold=1.0,
        reject_threshold=0.5,
    )

    result = validator.validate("Python", "Python")

    assert result.decision == ValidationDecision.ACCEPT


def test_similarity_reject_threshold_boundary():
    validator = SimilarityValidator(
        accept_threshold=0.8,
        reject_threshold=0.0,
    )

    result = validator.validate("Python", "Java")

    assert result.decision == ValidationDecision.UNCERTAIN


class FailingValidator(BaseValidator):
    """Validator that simulates an execution failure."""

    @property
    def name(self) -> str:
        return "failing"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        raise RuntimeError("Simulated validator failure.")


class IncompleteValidator(BaseValidator):
    """Validator that returns no validation evidence."""

    @property
    def name(self) -> str:
        return "incomplete"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        return ValidationResult()


class InvalidResultValidator(BaseValidator):
    """Validator that violates the result contract."""

    @property
    def name(self) -> str:
        return "invalid_result"

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        return None  # type: ignore[return-value]


def test_composite_validator_name():
    assert CompositeValidator().name == "composite"


def test_composite_validator_inheritance():
    assert isinstance(
        CompositeValidator(),
        BaseValidator,
    )


def test_composite_default_validators():
    validator = CompositeValidator()

    assert [item.name for item in validator.validators] == [
        "literal",
        "numerical",
        "constraint",
        "technical",
        "similarity",
        "sequence",
        "modifier",
        "constraint_scope",
    ]


def test_composite_custom_validators():
    validator = CompositeValidator(
        validators=[
            LiteralValidator(),
            NumericalValidator(),
        ]
    )

    assert [item.name for item in validator.validators] == ["literal", "numerical"]


def test_composite_duplicate_validators():
    with pytest.raises(ValueError):
        CompositeValidator(
            validators=[
                LiteralValidator(),
                LiteralValidator(),
            ]
        )


def test_composite_invalid_validator():
    with pytest.raises(TypeError):
        CompositeValidator(validators=[object()])


def test_composite_configuration_isolation():
    validators = [LiteralValidator()]

    composite = CompositeValidator(validators=validators)

    validators.append(NumericalValidator())

    assert len(composite.validators) == 1


def test_composite_safe_compression():
    result = CompositeValidator().validate(
        "Could you please explain binary search.",
        "Explain binary search.",
    )

    assert result.decision == ValidationDecision.ACCEPT
    assert result.is_valid is True
    assert result.issues == []
    assert result.similarity_score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("original", "candidate", "validator_name"),
    [
        (
            "Read config.json.",
            "Read settings.json.",
            "literal",
        ),
        (
            "Provide 5 examples.",
            "Provide 3 examples.",
            "numerical",
        ),
        (
            "Do not use recursion.",
            "Use recursion.",
            "constraint",
        ),
        (
            "Write a Python function.",
            "Write a Java function.",
            "technical",
        ),
        (
            "Explain photosynthesis.",
            "Describe basketball.",
            "similarity",
        ),
    ],
)
def test_composite_individual_rejections(
    original,
    candidate,
    validator_name,
):
    result = CompositeValidator().validate(
        original,
        candidate,
    )

    assert result.decision == ValidationDecision.REJECT

    assert any(
        issue.validator == validator_name and issue.severity == ValidationSeverity.ERROR
        for issue in result.issues
    )


def test_composite_multiple_violations():
    result = CompositeValidator().validate(
        'Write a Python function using "config.json". '
        "Do not use recursion. Provide 5 examples.",
        'Write a Java function using "settings.json". '
        "Use recursion. Provide 3 examples.",
    )

    detected_validators = {
        issue.validator
        for issue in result.issues
        if issue.severity == ValidationSeverity.ERROR
    }

    assert result.decision == ValidationDecision.REJECT

    assert {
        "literal",
        "numerical",
        "constraint",
        "technical",
    }.issubset(detected_validators)


def test_composite_uncertain():
    result = CompositeValidator().validate(
        "Explain recursion clearly.",
        "Explain recursion.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count >= 1
    assert result.error_count == 0


def test_composite_error_overrides_warning():
    validator = CompositeValidator(
        validators=[
            NumericalValidator(),
            DummyValidator(),
        ]
    )

    result = validator.validate(
        "Provide 5 examples.",
        "Provide 3 examples.",
    )

    assert result.error_count > 0
    assert result.warning_count > 0
    assert result.decision == ValidationDecision.REJECT


def test_composite_runs_all_validators():
    result = CompositeValidator().validate(
        "Read config.json.",
        "Read settings.json.",
    )

    assert result.validators_run == [
        "literal",
        "numerical",
        "constraint",
        "technical",
        "similarity",
        "sequence",
        "modifier",
        "constraint_scope",
    ]


def test_composite_similarity_propagation():
    original = "Explain recursion clearly."
    candidate = "Explain recursion."

    expected = SimilarityValidator().validate(
        original,
        candidate,
    )

    result = CompositeValidator().validate(
        original,
        candidate,
    )

    assert result.similarity_score == pytest.approx(expected.similarity_score)


def test_composite_without_similarity():
    validator = CompositeValidator(validators=[LiteralValidator()])

    result = validator.validate(
        "Please read config.json.",
        "Read config.json.",
    )

    assert result.is_valid is True
    assert result.similarity_score is None


def test_composite_empty_configuration():
    validator = CompositeValidator(validators=[])

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.validators_run == []
    assert result.issues[0].code == "no_validators_configured"


def test_composite_validator_failure():
    validator = CompositeValidator(validators=[FailingValidator()])

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.warning_count == 1
    assert result.issues[0].code == "validator_execution_failed"


def test_composite_continues_after_failure():
    validator = CompositeValidator(
        validators=[
            FailingValidator(),
            LiteralValidator(),
        ]
    )

    result = validator.validate(
        "Please read config.json.",
        "Read config.json.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.validators_run == ["literal"]


def test_composite_failure_with_rejection():
    validator = CompositeValidator(
        validators=[
            FailingValidator(),
            NumericalValidator(),
        ]
    )

    result = validator.validate(
        "Provide 5 examples.",
        "Provide 3 examples.",
    )

    assert result.decision == ValidationDecision.REJECT
    assert result.error_count > 0
    assert result.warning_count > 0


def test_composite_incomplete_validation():
    validator = CompositeValidator(
        validators=[
            IncompleteValidator(),
            LiteralValidator(),
        ]
    )

    result = validator.validate(
        "Please read config.json.",
        "Read config.json.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN

    assert any(issue.code == "incomplete_validation" for issue in result.issues)


def test_composite_invalid_result():
    validator = CompositeValidator(validators=[InvalidResultValidator()])

    result = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.decision == ValidationDecision.UNCERTAIN
    assert result.issues[0].code == "validator_execution_failed"


def test_composite_empty_prompts():
    result = CompositeValidator().validate("", "")

    assert result.is_valid is True
    assert result.similarity_score == 1.0


def test_composite_empty_candidate():
    result = CompositeValidator().validate(
        "Explain recursion.",
        "",
    )

    assert result.decision == ValidationDecision.REJECT


def test_composite_metadata():
    result = CompositeValidator().validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert result.latency_ms >= 0.0
    assert len(result.validators_run) == 8


def test_composite_result_isolation():
    validator = CompositeValidator()

    first = validator.validate(
        "Provide 5 examples.",
        "Provide 3 examples.",
    )

    second = validator.validate(
        "Explain recursion.",
        "Explain recursion.",
    )

    assert first.decision == ValidationDecision.REJECT
    assert second.decision == ValidationDecision.ACCEPT
    assert second.issues == []
