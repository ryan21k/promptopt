"""Validation of recognized technical requirements."""

import re
from collections import Counter
from time import perf_counter
from typing import ClassVar

from promptopt.schemas import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from promptopt.validators.base import BaseValidator


class TechnicalValidator(BaseValidator):
    """Detect changes to recognized technical terminology."""

    _TECHNICAL_TERMS: ClassVar[dict[str, tuple[str, ...]]] = {
        # Programming languages
        "python": ("python",),
        "java": ("java",),
        "javascript": ("javascript", "js"),
        "typescript": ("typescript", "ts"),
        "c++": ("c++",),
        "c#": ("c#",),
        "rust": ("rust",),
        "golang": ("golang",),
        "ruby": ("ruby",),
        "php": ("php",),
        "swift": ("swift",),
        "kotlin": ("kotlin",),
        "matlab": ("matlab",),
        "sql": ("sql",),
        # Frameworks and libraries
        "react": ("react", "react.js", "reactjs"),
        "next.js": ("next.js", "nextjs"),
        "node.js": ("node.js", "nodejs"),
        "express": ("express.js", "expressjs"),
        "fastapi": ("fastapi",),
        "flask": ("flask",),
        "django": ("django",),
        "angular": ("angular",),
        "vue.js": ("vue.js", "vuejs"),
        "spring boot": ("spring boot",),
        "numpy": ("numpy",),
        "pandas": ("pandas",),
        "scikit-learn": ("scikit-learn", "sklearn"),
        "tensorflow": ("tensorflow",),
        "pytorch": ("pytorch",),
        "opencv": ("opencv",),
        # Databases
        "postgresql": ("postgresql", "postgres"),
        "mysql": ("mysql",),
        "sqlite": ("sqlite",),
        "mongodb": ("mongodb",),
        "redis": ("redis",),
        "supabase": ("supabase",),
        "pgvector": ("pgvector",),
        "vector database": (
            "vector database",
            "vector databases",
            "vector db",
        ),
        # Data types
        "integer": ("integer", "integers"),
        "string": ("string", "strings"),
        "boolean": ("boolean", "booleans"),
        "float": ("float", "floats"),
        "double": ("double", "doubles"),
        "character": ("character", "characters"),
        # Data structures
        "array": ("array", "arrays"),
        "list": ("list", "lists"),
        "tuple": ("tuple", "tuples"),
        "dictionary": ("dictionary", "dictionaries"),
        "hash map": ("hash map", "hash maps", "hashmap"),
        "linked list": ("linked list", "linked lists"),
        "binary tree": ("binary tree", "binary trees"),
        "binary search tree": (
            "binary search tree",
            "binary search trees",
        ),
        "priority queue": ("priority queue", "priority queues"),
        "stack": ("stack", "stacks"),
        "queue": ("queue", "queues"),
        "graph": ("graph", "graphs"),
        # Algorithms
        "binary search": ("binary search",),
        "linear search": ("linear search",),
        "merge sort": ("merge sort", "mergesort"),
        "quick sort": ("quick sort", "quicksort"),
        "bubble sort": ("bubble sort",),
        "insertion sort": ("insertion sort",),
        "dynamic programming": ("dynamic programming",),
        "breadth-first search": (
            "breadth-first search",
            "breadth first search",
            "bfs",
        ),
        "depth-first search": (
            "depth-first search",
            "depth first search",
            "dfs",
        ),
        "recursion": ("recursion", "recursive"),
        "iteration": ("iteration", "iterative"),
        # Artificial intelligence and machine learning
        "machine learning": ("machine learning", "ml"),
        "deep learning": ("deep learning",),
        "random forest": ("random forest", "random forests"),
        "decision tree": ("decision tree", "decision trees"),
        "linear regression": ("linear regression",),
        "logistic regression": ("logistic regression",),
        "regression": ("regression",),
        "classification": ("classification",),
        "classifier": ("classifier", "classifiers"),
        "regressor": ("regressor", "regressors"),
        "neural network": ("neural network", "neural networks"),
        "supervised learning": ("supervised learning",),
        "unsupervised learning": ("unsupervised learning",),
        "reinforcement learning": ("reinforcement learning",),
        "embedding": ("embedding", "embeddings"),
        "rag": (
            "retrieval-augmented generation",
            "retrieval augmented generation",
            "rag",
        ),
        "fine-tuning": ("fine-tuning", "fine tuning"),
        "cross-validation": (
            "cross-validation",
            "cross validation",
        ),
        # Output formats
        "json": ("json",),
        "csv": ("csv",),
        "xml": ("xml",),
        "yaml": ("yaml", "yml"),
        "markdown": ("markdown",),
        "html": ("html",),
        "pdf": ("pdf",),
        "plain text": ("plain text",),
        # Infrastructure and APIs
        "docker": ("docker",),
        "kubernetes": ("kubernetes", "k8s"),
        "aws": ("aws", "amazon web services"),
        "azure": ("azure",),
        "google cloud": ("google cloud", "gcp"),
        "linux": ("linux",),
        "windows": ("windows",),
        "rest api": ("rest api", "restful api"),
        "graphql": ("graphql",),
        "websocket": ("websocket", "websockets"),
        "http": ("http",),
        "https": ("https",),
        "tcp": ("tcp",),
        "udp": ("udp",),
        "ipv4": ("ipv4",),
        "ipv6": ("ipv6",),
        # Security
        "authentication": ("authentication",),
        "authorization": ("authorization",),
        "encryption": ("encryption",),
        "hashing": ("hashing",),
        "jwt": ("jwt", "json web token"),
        "rbac": ("rbac", "role-based access control"),
        "oauth": ("oauth",),
        "tls": ("tls",),
        # Computer systems
        "multithreading": ("multithreading", "multi-threading"),
        "multiprocessing": ("multiprocessing", "multi-processing"),
        "concurrency": ("concurrency",),
        "parallelism": ("parallelism",),
        "thread pool": ("thread pool", "thread pools"),
        "asynchronous": ("asynchronous", "async"),
        "synchronous": ("synchronous", "sync"),
        "deadlock": ("deadlock", "deadlocks"),
        "mutex": ("mutex", "mutexes"),
        "semaphore": ("semaphore", "semaphores"),
        # Testing
        "unit testing": ("unit testing", "unit tests", "unit test"),
        "integration testing": (
            "integration testing",
            "integration tests",
            "integration test",
        ),
        "pytest": ("pytest",),
        "jest": ("jest",),
        "junit": ("junit",),
    }

    _TERM_TO_CANONICAL: ClassVar[dict[str, str]] = {
        alias: canonical
        for canonical, aliases in _TECHNICAL_TERMS.items()
        for alias in aliases
    }

    _TECHNICAL_PATTERN = re.compile(
        r"(?<!\w)(?:"
        + "|".join(
            re.escape(term).replace(r"\ ", r"\s+")
            for term in sorted(
                _TERM_TO_CANONICAL,
                key=len,
                reverse=True,
            )
        )
        + r")(?!\w)",
        flags=re.IGNORECASE,
    )

    @property
    def name(self) -> str:
        """Return the validator identifier."""
        return "technical"

    def extract_terms(self, prompt: str) -> list[str]:
        """Extract normalized technical terminology."""
        terms = []

        for match in self._TECHNICAL_PATTERN.finditer(prompt):
            term = " ".join(match.group().lower().split())

            terms.append(self._TERM_TO_CANONICAL[term])

        return terms

    def validate(
        self,
        original_prompt: str,
        candidate_prompt: str,
    ) -> ValidationResult:
        """Detect missing or introduced technical requirements."""
        start_time = perf_counter()
        issues = []

        original_terms = self.extract_terms(original_prompt)
        candidate_terms = self.extract_terms(candidate_prompt)

        original_counts = Counter(original_terms)
        candidate_counts = Counter(candidate_terms)

        missing_terms = original_counts - candidate_counts
        added_terms = candidate_counts - original_counts

        for term, count in missing_terms.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="missing_technical_term",
                    message=(
                        f"Technical term removed or modified ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    original_value=term,
                )
            )

        for term, count in added_terms.items():
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="added_technical_term",
                    message=(
                        f"New or duplicated technical term "
                        f"detected ({count} occurrence(s))."
                    ),
                    severity=ValidationSeverity.ERROR,
                    candidate_value=term,
                )
            )

        if original_counts == candidate_counts and original_terms != candidate_terms:
            issues.append(
                ValidationIssue(
                    validator=self.name,
                    code="technical_term_order_changed",
                    message=(
                        "The relative order of recognized technical terms has changed."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

        return self._build_result(
            start_time=start_time,
            issues=issues,
        )
