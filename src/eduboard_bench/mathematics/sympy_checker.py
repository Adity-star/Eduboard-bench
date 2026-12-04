"""Algebraic equivalence checking via SymPy.

Provides a single entry point, :func:`check_algebraic_equivalence`, that
returns ``True`` when two mathematical expressions are symbolically equal
and ``False`` for any input that cannot be parsed or is not equivalent.
Callers should treat ``False`` as "unknown" and fall back to text similarity.
"""

import re

try:
    import sympy
    _SYMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    sympy = None  # type: ignore[assignment]
    _SYMPY_AVAILABLE = False


_IMPLICIT_MUL = re.compile(r"(\d)([a-zA-Z])")
_TRAILING_EQUALS = re.compile(r"=\s*$")


def normalize_equation_string(text: str) -> str:
    """Pre-process a mathematical string for SymPy parsing.

    Transformations applied:
    - Strip surrounding whitespace.
    - Insert ``*`` between a digit and a letter (``2x`` → ``2*x``).
    - Replace ``^`` with ``**`` (common educational notation).
    - Replace ``×`` with ``*`` and ``÷`` with ``/``.
    - Drop trailing ``=`` that was added accidentally (e.g. ``x = 4 =``).

    Returns the normalized string; does not raise.
    """

    s = text.strip()
    s = s.replace("^", "**")
    s = s.replace("×", "*")
    s = s.replace("÷", "/")
    s = s.replace("−", "-")
    s = _IMPLICIT_MUL.sub(r"\1*\2", s)
    s = _TRAILING_EQUALS.sub("", s).strip()
    return s


def check_algebraic_equivalence(candidate: str, reference: str) -> bool:
    """Return ``True`` when *candidate* and *reference* are algebraically equal.

    Both strings are pre-processed by :func:`normalize_equation_string`
    before being passed to SymPy.  If either string cannot be parsed, or if
    SymPy raises any exception during the equivalence check, the function
    returns ``False`` rather than propagating the exception.

    Supported cases:
    - Scalar expressions: ``"2*x + 3"`` vs ``"2x + 3"``
    - Equations (containing ``=``): ``"x = 4"`` vs ``"x = 4"``
    - Single-sided expressions: difference simplifies to zero

    Args:
        candidate: String produced by OCR or model output.
        reference: Expected ground-truth string from the benchmark.

    Returns:
        ``True`` if the expressions are symbolically equivalent, ``False``
        otherwise (including parse failures).
    """

    try:
        c_str = normalize_equation_string(candidate)
        r_str = normalize_equation_string(reference)

        if not c_str or not r_str:
            return False

        if not _SYMPY_AVAILABLE:
            return False

        c_expr = _parse(c_str)
        r_expr = _parse(r_str)

        if c_expr is None or r_expr is None:
            return False

        return _equivalent(c_expr, r_expr)

    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse(text: str):
    """Parse *text* with SymPy; return ``None`` on failure."""
    if not _SYMPY_AVAILABLE:
        return None
    try:
        # sympify with evaluate=False preserves structure for Eq objects
        result = sympy.sympify(text, evaluate=True)
        return result
    except (sympy.SympifyError, SyntaxError, TypeError, ValueError):
        return None


def _equivalent(a, b) -> bool:
    """Check symbolic equivalence between two SymPy expressions."""
    if not _SYMPY_AVAILABLE or a is None or b is None:
        return False
    try:
        # Both are Eq objects (equations)
        if isinstance(a, sympy.Eq) and isinstance(b, sympy.Eq):
            lhs_diff = sympy.simplify(a.lhs - b.lhs)
            rhs_diff = sympy.simplify(a.rhs - b.rhs)
            return lhs_diff == 0 and rhs_diff == 0

        # One is Eq, the other is a plain expression — not comparable
        if isinstance(a, sympy.Eq) != isinstance(b, sympy.Eq):
            return False

        # Both plain expressions
        diff = sympy.simplify(a - b)
        return diff == 0

    except (TypeError, AttributeError, sympy.SympifyError):
        return False
