"""Normalization and alignment for English board text.

String fidelity and mathematical equivalence are separate operations.
`canonicalize` keeps word boundaries. `canonicalize_math` is only for
operator spacing, so `x = 4` does not match inside `2x = 4`.
"""

import re

_REPLACEMENTS = {
    "×": "x",
    "·": "*",
    "−": "-",
    "–": "-",
    "—": "-",
    "÷": "/",
    "π": "pi",
    "²": "^2",
    "³": "^3",
    "°": " degrees",
    "→": "->",
    "Ω": " ohm",
}

_NON_CONTENT = re.compile(r"[^a-z0-9+\-*/=^()%. ]")
_SPACE = re.compile(r"\s+")


def canonicalize(value: str) -> str:
    """Lowercase English/math text and collapse whitespace."""

    text = value.lower().strip()
    for source, target in _REPLACEMENTS.items():
        text = text.replace(source, target)
    text = text.replace("->", " to ")
    text = _NON_CONTENT.sub(" ", text)
    text = _SPACE.sub(" ", text)
    return text.strip()


def canonicalize_math(value: str) -> str:
    """Canonical form with spaces around operators removed."""

    text = canonicalize(value)
    text = re.sub(r"\s*([+\-*/=^])\s*", r"\1", text)
    return text.replace(" ", "")


def levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (char_left != char_right)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def similarity(left: str, right: str) -> float:
    """Normalized similarity in [0, 1] on canonical text."""

    a = canonicalize(left)
    b = canonicalize(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def contains_span(haystack: str, needle: str) -> bool:
    """True when needle appears as its own span, not inside a longer token.

    Digit and letter boundaries stop `x = 4` from matching `2x = 4`, and
    stop `play` from matching `played`. Operator spacing is ignored for
    expressions that contain digits or operators.
    """

    needle_c = canonicalize(needle)
    haystack_c = canonicalize(haystack)
    if not needle_c or not haystack_c:
        return False
    if _bounded(haystack_c, needle_c):
        return True
    if re.search(r"\d|[=+\-*/^%]", needle_c):
        return _bounded(canonicalize_math(haystack), canonicalize_math(needle))
    return False


def _bounded(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def best_similarity(haystack: str, needle: str) -> float:
    """Best similarity between needle and any similarly sized token window."""

    if contains_span(haystack, needle):
        return 1.0
    needle_c = canonicalize(needle)
    hay_c = canonicalize(haystack)
    if not needle_c or not hay_c:
        return 0.0
    needle_tokens = needle_c.split()
    hay_tokens = hay_c.split()
    if not hay_tokens:
        return 0.0
    width = len(needle_tokens)
    best = similarity(hay_c, needle_c) if len(hay_tokens) <= width + 1 else 0.0
    for size in range(max(1, width - 1), width + 2):
        if size > len(hay_tokens):
            continue
        for start in range(0, len(hay_tokens) - size + 1):
            window = " ".join(hay_tokens[start : start + size])
            best = max(best, similarity(window, needle_c))
            if best >= 0.999:
                return 1.0
    return best


def normalize_text(value: str) -> str:
    """Backward-compatible alias used by the OCR path."""

    return canonicalize(value)
