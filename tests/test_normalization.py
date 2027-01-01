"""Tests for canonical text normalization."""

import pytest

from promptopt.validators.normalization import TextNormalizer


@pytest.fixture
def normalizer():
    """Return a text normalizer."""

    return TextNormalizer()


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("", ""),
        ("   ", ""),
        ("Explain Python.", "explain python."),
        ("  Explain recursion.  ", "explain recursion."),
        ("Explain   recursion.", "explain recursion."),
        ("Explain\tbinary search.", "explain binary search."),
        ("Explain\nbinary search.", "explain binary search."),
    ],
)
def test_basic_normalization(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Don't use recursion.", "do not use recursion."),
        ("Don’t use recursion.", "do not use recursion."),
        ("Can't connect.", "cannot connect."),
        ("Mustn't delete files.", "must not delete files."),
        ("Won't execute.", "will not execute."),
        ("Shouldn't restart.", "should not restart."),
        ("You're correct.", "you are correct."),
        ("I've finished.", "i have finished."),
        ("The user's file.", "the user's file."),
        ("It's working.", "it's working."),
    ],
)
def test_contractions(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Process 1,000 records.", "process 1000 records."),
        ("Process 1,000,000 rows.", "process 1000000 rows."),
        ("Allocate 8GB.", "allocate 8 gb."),
        ("Allocate 8 GB.", "allocate 8 gb."),
        ("Use 512MB.", "use 512 mb."),
        ("Wait 500ms.", "wait 500 ms."),
        ("Use 2.5GHz.", "use 2.5 ghz."),
        ("Maintain 95 % accuracy.", "maintain 95% accuracy."),
        ("Budget $ 100.", "budget $100."),
        ("Budget € 500.", "budget €500."),
        ("Use Python 3.11.", "use python 3.11."),
        ("Use -10 values.", "use -10 values."),
        ("Process 1,000.50 units.", "process 1000.50 units."),
    ],
)
def test_numerical_normalization(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Use Postgres.", "use postgresql."),
        ("Use PostgreSQL.", "use postgresql."),
        ("Use React.js.", "use react."),
        ("Use ReactJS.", "use react."),
        ("Use sklearn.", "use scikit-learn."),
        ("Deploy using K8s.", "deploy using kubernetes."),
        ("Implement BFS.", "implement breadth-first search."),
        ("Implement DFS.", "implement depth-first search."),
        (
            "Explain RAG.",
            "explain retrieval-augmented generation.",
        ),
        (
            "Implement RBAC.",
            "implement role-based access control.",
        ),
        ("Use GCP.", "use google cloud platform."),
        ("Use async processing.", "use asynchronous processing."),
        ("Use sync processing.", "use synchronous processing."),
        ("Explain synchronization.", "explain synchronization."),
        ("Explain fragments.", "explain fragments."),
        ("Use postgres_backup.", "use postgres_backup."),
    ],
)
def test_technical_aliases(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Use no more than 8 GB.", "use at most 8 gb."),
        ("Use not more than 8 GB.", "use at most 8 gb."),
        ("Provide no fewer than 5.", "provide at least 5."),
        ("Provide no less than 5.", "provide at least 5."),
        ("Return exclusively JSON.", "return only json."),
        ("Return solely JSON.", "return only json."),
        ("Can not execute.", "cannot execute."),
        ("You must include citations.", "you must include citations."),
        ("You should include citations.", "you should include citations."),
        ("Never delete files.", "never delete files."),
    ],
)
def test_constraint_aliases(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            "Explain \u0060Print('HELLO')\u0060.",
            "explain \u0060Print('HELLO')\u0060.",
        ),
        (
            'Return "HELLO WORLD".',
            'return "HELLO WORLD".',
        ),
        (
            "Return 'HELLO WORLD'.",
            "return 'HELLO WORLD'.",
        ),
        (
            "Visit https://example.com/API.",
            "visit https://example.com/API.",
        ),
        (
            r"Read C:\Users\Ryan\Config.json",
            r"read C:\Users\Ryan\Config.json",
        ),
        (
            "Read /home/Ryan/Config.json",
            "read /home/Ryan/Config.json",
        ),
        (
            'Return {"Name": "Ryan"}.',
            'return {"Name": "Ryan"}.',
        ),
        (
            'Return ["Python", "Java"].',
            'return ["Python", "Java"].',
        ),
        (
            "Explain \u0060\u0060\u0060python\nprint('HELLO')\n\u0060\u0060\u0060",
            "explain \u0060\u0060\u0060python\nprint('HELLO')\n\u0060\u0060\u0060",
        ),
        (
            "Use \u00608GB\u0060.",
            "use \u00608GB\u0060.",
        ),
        (
            'Return "Postgres".',
            'return "Postgres".',
        ),
    ],
)
def test_protected_content(
    normalizer,
    original,
    expected,
):
    assert normalizer.normalize(original) == expected


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use PostgreSQL.", "Use Postgres."),
        ("Do not use recursion.", "Don't use recursion."),
        ("Process 1,000 records.", "Process 1000 records."),
        ("Allocate 8 GB.", "Allocate 8GB."),
        ("Use no more than 8 GB.", "Use at most 8GB."),
        ("Implement breadth-first search.", "Implement BFS."),
        ("Return exclusively JSON.", "Return only JSON."),
        (
            "Explain retrieval-augmented generation.",
            "Explain RAG.",
        ),
    ],
)
def test_equivalent_representations(
    normalizer,
    original,
    candidate,
):
    assert normalizer.normalize(original) == normalizer.normalize(candidate)


@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("Use at least 5 examples.", "Use at most 5 examples."),
        ("Do not delete files.", "Delete files."),
        ("Use 8 GB.", "Use 8 MB."),
        ("Use Python.", "Use Java."),
        ("Alice manages Bob.", "Bob manages Alice."),
        ("Return distinct integers.", "Return integers."),
        ("You must include citations.", "You may include citations."),
        (
            "Return \u0060HELLO\u0060.",
            "Return \u0060hello\u0060.",
        ),
        ("Return 5 examples.", "Return 3 examples."),
        ("Use Python 3.11.", "Use Python 3.12."),
        ("Sort in ascending order.", "Sort in descending order."),
        ("Return the maximum.", "Return the minimum."),
    ],
)
def test_different_meanings_remain_distinct(
    normalizer,
    original,
    candidate,
):
    assert normalizer.normalize(original) != normalizer.normalize(candidate)


@pytest.mark.parametrize(
    "original",
    [
        "",
        "Don't use recursion.",
        "Use Postgres.",
        "Use no more than 8GB.",
        "Process 1,000 records.",
        'Return {"Name": "Ryan"}.',
        "Implement BFS.",
        "  Explain   Python.  ",
        "Maintain 95 % accuracy.",
    ],
)
def test_normalization_is_idempotent(
    normalizer,
    original,
):
    normalized = normalizer.normalize(original)

    assert normalizer.normalize(normalized) == normalized


def test_original_prompt_remains_unchanged(normalizer):
    original = "Could you please use Postgres and 8GB?"

    normalizer.normalize(original)

    assert original == "Could you please use Postgres and 8GB?"
