"""Mathematics-specific evaluation utilities for EduBoard-Bench."""

from .sympy_checker import check_algebraic_equivalence, normalize_equation_string

__all__ = ["check_algebraic_equivalence", "normalize_equation_string"]
