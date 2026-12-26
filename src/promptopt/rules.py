import re

FILLER_PATTERNS = (
    r"^i was wondering if you could\s+",
    r"^i was wondering if you can\s+",
    r"^could you please\s+",
    r"^would you please\s+",
    r"^can you please\s+",
    r"^could you\s+",
    r"^would you\s+",
    r"^please\s+",
)


def contains_sensitive_structure(text: str) -> bool:
    """Detect content that should be preserved conservatively."""
    markers = (
        "\n",
        "\r",
        "\t",
        "`",
        '"',
        "'",
        "“",
        "”",
        "‘",
        "’",
        "{",
        "}",
        "<",
        ">",
        "[",
        "]",
        "\\",
    )
    return any(marker in text for marker in markers)


def normalize_whitespace(text: str) -> str:
    """Remove unnecessary surrounding whitespace."""
    if contains_sensitive_structure(text):
        return text

    return text.strip()


def remove_filler_phrases(text: str) -> str:
    """Remove recognized introductory filler phrases."""
    if contains_sensitive_structure(text):
        return text

    candidate = text

    for _ in range(3):
        previous = candidate

        for pattern in FILLER_PATTERNS:
            candidate = re.sub(
                pattern,
                "",
                candidate,
                count=1,
                flags=re.IGNORECASE,
            )

        if candidate == previous:
            break

    if not candidate:
        return text

    if candidate != text:
        candidate = candidate[0].upper() + candidate[1:]

    return candidate
