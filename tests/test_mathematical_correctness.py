"""Tests for evaluation.mathematical_correctness."""

import pytest

from eduboard_bench.evaluation.mathematical_correctness import (
    evaluate_mathematical_correctness,
)


def _frame(text: str) -> dict:
    return {"recognized_text": text}


def test_empty_lists_returns_not_applicable():
    result = evaluate_mathematical_correctness(
        frame_results=[_frame("x = 4")],
        expected_equations=[],
        expected_steps=[],
    )
    assert result.status == "not_applicable"
    assert result.score is None


def test_no_frames_returns_failed():
    result = evaluate_mathematical_correctness(
        frame_results=[],
        expected_equations=["x = 4"],
        expected_steps=[],
    )
    assert result.status == "failed"


def test_matching_equation_scores_above_zero():
    frames = [_frame("x = 4"), _frame("2x = 8")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=["x = 4"],
        expected_steps=[],
    )
    assert result.status == "scored"
    assert result.score > 0.0


def test_missing_equation_scores_zero():
    frames = [_frame("some unrelated whiteboard text")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=["x = 999999"],
        expected_steps=[],
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(0.0, abs=0.05)


def test_steps_only_no_equations():
    frames = [_frame("Write the equation here"), _frame("Subtract 3 from both sides")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=[],
        expected_steps=["Write the equation", "Subtract 3"],
    )
    assert result.status == "scored"
    assert result.score > 0.0


def test_combined_score_is_mean_of_equation_and_step():
    frames = [_frame("x = 4"), _frame("Write x = 4")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=["x = 4"],
        expected_steps=["Write x = 4"],
    )
    assert result.status == "scored"
    # Both should match → score near 1.0
    assert result.score >= 0.9


def test_score_in_unit_interval():
    frames = [_frame("x = 4")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=["x = 4", "completely wrong xyz"],
        expected_steps=[],
    )
    assert 0.0 <= result.score <= 1.0


def test_details_contain_unmatched_equations():
    frames = [_frame("some text")]
    result = evaluate_mathematical_correctness(
        frame_results=frames,
        expected_equations=["x = 999"],
        expected_steps=[],
    )
    assert "unmatched_equations" in result.details
