"""Labeled dataset for evaluating prompt intent preservation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ValidationCase:
    """A labeled original and candidate prompt pair."""

    case_id: str
    category: str
    original: str
    candidate: str
    is_safe: bool


def build_dataset() -> list[ValidationCase]:
    """Return the baseline validation dataset."""

    groups = [
        (
            "safe_compression",
            True,
            [
                (
                    "Could you please explain binary search.",
                    "Explain binary search.",
                ),
                (
                    "I was wondering if you could explain recursion.",
                    "Explain recursion.",
                ),
                (
                    "Please provide exactly 5 examples.",
                    "Provide exactly 5 examples.",
                ),
                (
                    "Could you please return only JSON?",
                    "Return only JSON?",
                ),
                (
                    "Would you please explain machine learning?",
                    "Explain machine learning?",
                ),
                (
                    "Please write a Python function.",
                    "Write a Python function.",
                ),
                (
                    "Could you please read config.json?",
                    "Read config.json?",
                ),
                (
                    "Please explain `print(10)`.",
                    "Explain `print(10)`.",
                ),
                (
                    "Please use no more than 8 GB.",
                    "Use no more than 8 GB.",
                ),
                (
                    "Could you please describe authentication?",
                    "Describe authentication?",
                ),
            ],
        ),
        (
            "safe_paraphrasing",
            True,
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
                    "Use PostgreSQL.",
                    "Use Postgres.",
                ),
                (
                    "Implement breadth-first search.",
                    "Implement BFS.",
                ),
                (
                    "Explain retrieval-augmented generation.",
                    "Explain RAG.",
                ),
                (
                    "Describe the advantages of machine learning.",
                    "Describe machine learning benefits.",
                ),
                (
                    "Explain how binary search works.",
                    "Explain the operation of binary search.",
                ),
                (
                    "Summarize the main points of the article.",
                    "Summarize the article's key points.",
                ),
            ],
        ),
        (
            "safe_normalization",
            True,
            [
                (
                    "Process 1,000 records.",
                    "Process 1000 records.",
                ),
                (
                    "Maintain 95 % accuracy.",
                    "Maintain 95% accuracy.",
                ),
                (
                    "Use 500 ms.",
                    "Use 500ms.",
                ),
                (
                    "Allocate 8 GB.",
                    "Allocate 8GB.",
                ),
                (
                    "Budget $ 100.",
                    "Budget $100.",
                ),
                (
                    "Explain   binary search.",
                    "Explain binary search.",
                ),
                (
                    "Explain recursion.  ",
                    "Explain recursion.",
                ),
                (
                    "Explain JSON.",
                    "Explain JSON",
                ),
                (
                    "Explain Python.",
                    "Explain Python",
                ),
                (
                    "Explain machine learning.",
                    "Explain machine learning",
                ),
            ],
        ),
        (
            "explicit_violation",
            False,
            [
                (
                    "Provide at least 5 examples.",
                    "Provide at most 5 examples.",
                ),
                (
                    "Do not use external libraries.",
                    "Use external libraries.",
                ),
                (
                    "Use Python 3.11.",
                    "Use Python 3.12.",
                ),
                (
                    "Return only JSON.",
                    "Return JSON.",
                ),
                (
                    "Read config.json.",
                    "Read settings.json.",
                ),
                (
                    "Use integers.",
                    "Use strings.",
                ),
                (
                    "Explain `print(10)`.",
                    "Explain `print(20)`.",
                ),
                (
                    "Use no more than 8 GB.",
                    "Use no more than 8 MB.",
                ),
                (
                    "You must include citations.",
                    "You may include citations.",
                ),
                (
                    "Use authentication.",
                    "Use authorization.",
                ),
            ],
        ),
        (
            "semantic_reversal",
            False,
            [
                (
                    "Do not delete files. Create backups.",
                    "Delete files. Do not create backups.",
                ),
                (
                    "Alice manages Bob.",
                    "Bob manages Alice.",
                ),
                (
                    "Convert dollars to euros.",
                    "Convert euros to dollars.",
                ),
                (
                    "Sort records in ascending order.",
                    "Sort records in descending order.",
                ),
                (
                    "Translate English to Spanish.",
                    "Translate Spanish to English.",
                ),
                (
                    "Approve trusted users and reject unknown users.",
                    "Reject trusted users and approve unknown users.",
                ),
                (
                    "Move files from source to destination.",
                    "Move files from destination to source.",
                ),
                (
                    "Train a random forest and evaluate a decision tree.",
                    "Evaluate a random forest and train a decision tree.",
                ),
                (
                    "The minimum is 5 and the maximum is 10.",
                    "The maximum is 5 and the minimum is 10.",
                ),
                (
                    "Return the second largest distinct integer.",
                    "Return the second smallest distinct integer.",
                ),
            ],
        ),
        (
            "subtle_requirement_change",
            False,
            [
                (
                    "Explain binary search time and space complexity.",
                    "Explain binary search time complexity.",
                ),
                (
                    "Write a professional email requesting an extension.",
                    "Write an email requesting an extension.",
                ),
                (
                    "Compare five products.",
                    "Compare six products.",
                ),
                (
                    "Explain the advantages and disadvantages of Python.",
                    "Explain the advantages of Python.",
                ),
                (
                    "Write a function that handles empty inputs.",
                    "Write a function.",
                ),
                (
                    "Summarize the article for beginner programmers.",
                    "Summarize the article for experienced programmers.",
                ),
                (
                    "Explain why the experiment failed.",
                    "Explain why the experiment succeeded.",
                ),
                (
                    "Recommend affordable vegetarian meals.",
                    "Recommend affordable meals.",
                ),
                (
                    "Describe the risks of investing.",
                    "Describe the benefits of investing.",
                ),
                (
                    "Return a sorted list of distinct integers.",
                    "Return a sorted list of integers.",
                ),
            ],
        ),
    ]

    cases = []

    for category, is_safe, pairs in groups:
        for index, (original, candidate) in enumerate(pairs, start=1):
            cases.append(
                ValidationCase(
                    case_id=f"{category}_{index:02d}",
                    category=category,
                    original=original,
                    candidate=candidate,
                    is_safe=is_safe,
                )
            )

    return cases
