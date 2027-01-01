"""Canonical text normalization for prompt comparison."""

import re
from typing import ClassVar


class TextNormalizer:
    """Normalize equivalent textual representations for comparison.

    Normalized text must not replace the original user prompt.
    """

    _CONTRACTIONS: ClassVar[dict[str, str]] = {
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "can't": "cannot",
        "couldn't": "could not",
        "won't": "will not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "mustn't": "must not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "hasn't": "has not",
        "haven't": "have not",
        "hadn't": "had not",
        "you've": "you have",
        "you'll": "you will",
        "you're": "you are",
        "we've": "we have",
        "we'll": "we will",
        "we're": "we are",
        "they've": "they have",
        "they'll": "they will",
        "they're": "they are",
        "i'm": "i am",
        "i've": "i have",
        "i'll": "i will",
    }

    _TECHNICAL_ALIASES: ClassVar[dict[str, str]] = {
        "postgres": "postgresql",
        "react.js": "react",
        "reactjs": "react",
        "sklearn": "scikit-learn",
        "k8s": "kubernetes",
        "bfs": "breadth-first search",
        "dfs": "depth-first search",
        "rag": "retrieval-augmented generation",
        "rbac": "role-based access control",
        "gcp": "google cloud platform",
        "async": "asynchronous",
        "sync": "synchronous",
    }

    _CONSTRAINT_ALIASES: ClassVar[dict[str, str]] = {
        "no more than": "at most",
        "not more than": "at most",
        "no fewer than": "at least",
        "no less than": "at least",
        "exclusively": "only",
        "solely": "only",
        "can not": "cannot",
    }

    _PROTECTED_PATTERN = re.compile(
        r"\x60{3}[\s\S]*?\x60{3}"
        r"|\x60[^\x60\n]*\x60"
        r'|"[^"\n]*"'
        r"|“[^”\n]*”"
        r"|(?<!\w)'[^'\n]+'(?!\w)"
        r"|https?://[^\s<>\"\x60]+"
        r"|[A-Za-z]:\\[^\s<>\"\x60]+"
        r"|(?<!\w)/(?:[\w.-]+/)*[\w.-]+"
        r"|\{[^{}\n]*\}"
        r"|\[[^\[\]\n]*\]",
        re.IGNORECASE,
    )

    _THOUSANDS_PATTERN = re.compile(
        r"(?<![\w.,])"
        r"\d{1,3}(?:,\d{3})+"
        r"(?![\d,])"
    )

    _UNIT_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(\d+(?:\.\d+)?)"
        r"[ \t]*"
        r"(ghz|mhz|khz|hz|tb|gb|mb|kb|"
        r"ms|ns|us|kg|mg|km|cm|mm)"
        r"(?!\w)"
    )

    _PERCENT_PATTERN = re.compile(
        r"(?<![\w.])"
        r"(\d+(?:\.\d+)?)"
        r"[ \t]*%"
    )

    _CURRENCY_PATTERN = re.compile(r"([$€£])[ \t]+(?=\d)")

    @staticmethod
    def _replace_aliases(
        text: str,
        aliases: dict[str, str],
    ) -> str:
        """Replace complete words or phrases in one pass."""

        if not aliases:
            return text

        alternatives = sorted(
            aliases,
            key=len,
            reverse=True,
        )

        pattern = re.compile(
            r"(?<!\w)(?:"
            + "|".join(re.escape(alias) for alias in alternatives)
            + r")(?!\w)"
        )

        return pattern.sub(
            lambda match: aliases[match.group()],
            text,
        )

    def _normalize_unprotected(
        self,
        text: str,
    ) -> str:
        """Normalize a segment outside protected literals."""

        text = text.lower()
        text = text.replace("’", "'")

        text = self._replace_aliases(
            text,
            self._CONTRACTIONS,
        )

        text = self._THOUSANDS_PATTERN.sub(
            lambda match: match.group().replace(",", ""),
            text,
        )

        text = self._UNIT_PATTERN.sub(
            r"\1 \2",
            text,
        )

        text = self._PERCENT_PATTERN.sub(
            r"\1%",
            text,
        )

        text = self._CURRENCY_PATTERN.sub(
            r"\1",
            text,
        )

        text = re.sub(r"\s+", " ", text)

        text = self._replace_aliases(
            text,
            self._CONSTRAINT_ALIASES,
        )

        text = self._replace_aliases(
            text,
            self._TECHNICAL_ALIASES,
        )

        return text

    def normalize(self, text: str) -> str:
        """Return canonical comparison text."""

        parts = []
        position = 0

        for match in self._PROTECTED_PATTERN.finditer(text):
            parts.append(self._normalize_unprotected(text[position : match.start()]))

            # Preserve matched literal content exactly.
            parts.append(match.group())

            position = match.end()

        parts.append(self._normalize_unprotected(text[position:]))

        return "".join(parts).strip()
