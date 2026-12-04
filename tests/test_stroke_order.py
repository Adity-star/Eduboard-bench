"""Tests for evaluation.stroke_order."""

import pytest

from eduboard_bench.evaluation.stroke_order import calculate_stroke_order_score


def test_empty_order_returns_not_applicable():
    result = calculate_stroke_order_score(
        expected_draw_order=[],
        recognized_frame_text=["some frame text"],
    )
    assert result.status == "not_applicable"
    assert result.score is None


def test_all_items_in_correct_order():
    # Items appear on successive frames in correct order
    frames = ["equation", "balance scale", "subtraction step", "solution"]
    order = ["equation", "balance scale", "subtraction step", "solution"]
    result = calculate_stroke_order_score(
        expected_draw_order=order,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    # Perfect coverage and perfect order → score should be high
    assert result.score >= 0.9


def test_reversed_order_scores_lower_than_correct():
    # Correct order
    frames_correct = ["A first", "B second", "C third", "D fourth"]
    # Reversed order
    frames_reversed = ["D fourth", "C third", "B second", "A first"]
    order = ["A first", "B second", "C third", "D fourth"]

    result_correct = calculate_stroke_order_score(
        expected_draw_order=order, recognized_frame_text=frames_correct
    )
    result_reversed = calculate_stroke_order_score(
        expected_draw_order=order, recognized_frame_text=frames_reversed
    )

    assert result_correct.score > result_reversed.score


def test_missing_items_reduce_score():
    # Only first item appears
    frames = ["equation", "unrelated content", "more unrelated content"]
    order = ["equation", "balance scale", "solution"]
    result = calculate_stroke_order_score(
        expected_draw_order=order,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    assert result.score < 1.0


def test_no_items_appear_scores_zero():
    frames = ["random unrelated content frame one", "random frame two"]
    order = ["equation", "diagram", "solution"]
    result = calculate_stroke_order_score(
        expected_draw_order=order,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(0.0, abs=0.01)


def test_score_in_unit_interval():
    frames = ["equation here", "some other text"]
    order = ["equation", "balance scale", "solution"]
    result = calculate_stroke_order_score(
        expected_draw_order=order,
        recognized_frame_text=frames,
    )
    assert 0.0 <= result.score <= 1.0


def test_details_contain_observed_order():
    frames = ["equation", "solution"]
    order = ["equation", "diagram", "solution"]
    result = calculate_stroke_order_score(
        expected_draw_order=order,
        recognized_frame_text=frames,
    )
    assert "observed_order" in result.details
    assert "coverage_score" in result.details
    assert "order_score" in result.details
