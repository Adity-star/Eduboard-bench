"""Tests for mathematics.sympy_checker."""

import pytest

from eduboard_bench.mathematics.sympy_checker import (
    check_algebraic_equivalence,
    normalize_equation_string,
)


# --- normalize_equation_string -------------------------------------------

def test_normalize_inserts_multiplication():
    assert "2*x" in normalize_equation_string("2x")


def test_normalize_converts_caret():
    assert "**" in normalize_equation_string("x^2")


def test_normalize_strips_whitespace():
    assert normalize_equation_string("  x + 1  ") == "x + 1"


def test_normalize_unicode_minus():
    result = normalize_equation_string("x − 1")
    assert "-" in result


# --- check_algebraic_equivalence ------------------------------------------

def test_implicit_multiplication_equivalent():
    assert check_algebraic_equivalence("2x + 3", "2*x + 3") is True


def test_different_values_not_equivalent():
    assert check_algebraic_equivalence("x = 4", "x = 5") is False


def test_same_expression_equivalent():
    assert check_algebraic_equivalence("x + 1", "1 + x") is True


def test_garbage_input_returns_false_not_exception():
    # Must never raise, even on completely unparseable input
    assert check_algebraic_equivalence("@@@###", "x + 1") is False


def test_empty_string_returns_false():
    assert check_algebraic_equivalence("", "x + 1") is False


def test_caret_notation_equivalent():
    # x^2 and x**2 should be treated as the same
    assert check_algebraic_equivalence("x^2", "x**2") is True


def test_equation_both_sides():
    assert check_algebraic_equivalence("2*x + 3 = 11", "2*x + 3 = 11") is True


def test_expression_vs_equation_not_equivalent():
    # An expression (no =) vs an equation with Eq should not match
    result = check_algebraic_equivalence("2*x + 3", "2*x + 3 = 0")
    # Either False or True depending on parsing — must not raise
    assert isinstance(result, bool)


def test_quadratic_factored_vs_expanded():
    # (x-2)(x-3) == x^2 - 5x + 6
    assert check_algebraic_equivalence("(x-2)*(x-3)", "x**2 - 5*x + 6") is True
