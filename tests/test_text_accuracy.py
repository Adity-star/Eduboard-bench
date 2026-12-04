"""Tests for evaluation.text_accuracy."""

import pytest

from eduboard_bench.evaluation.text_accuracy import calculate_text_accuracy


def _frame(text: str) -> dict:
    return {"recognized_text": text}


def test_empty_expected_returns_not_applicable():
    result = calculate_text_accuracy(
        frame_results=[_frame("2x + 3 = 11")],
        expected_text=[],
    )
    assert result.status == "not_applicable"
    assert result.score is None


def test_no_frames_returns_failed():
    result = calculate_text_accuracy(
        frame_results=[],
        expected_text=["2x + 3 = 11"],
    )
    assert result.status == "failed"
    assert result.score is None


def test_perfect_match_scores_one():
    frames = [_frame("2x + 3 = 11"), _frame("2x = 8"), _frame("x = 4")]
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["2x + 3 = 11", "2x = 8", "x = 4"],
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(1.0, abs=0.01)


def test_partial_match_between_zero_and_one():
    frames = [_frame("2x + 3 = 11")]  # only first item present
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["2x + 3 = 11", "completely absent text xyz"],
    )
    assert result.status == "scored"
    assert 0.0 < result.score < 1.0


def test_no_match_scores_zero():
    frames = [_frame("some unrelated text")]
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["2x + 3 = 11", "2x = 8"],
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(0.0, abs=0.05)


def test_equations_combined_with_text():
    frames = [_frame("x = 4"), _frame("area = l * w")]
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["x = 4"],
        expected_equations=["area = l * w"],
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(1.0, abs=0.01)


def test_score_in_unit_interval():
    frames = [_frame("hello world")]
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["hello world", "missing item abc"],
    )
    assert result.status == "scored"
    assert 0.0 <= result.score <= 1.0


def test_details_contain_items():
    frames = [_frame("x = 4")]
    result = calculate_text_accuracy(
        frame_results=frames,
        expected_text=["x = 4"],
    )
    assert "items" in result.details
    assert result.details["total_expected"] == 1
