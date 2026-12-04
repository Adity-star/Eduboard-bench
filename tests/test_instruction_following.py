"""Tests for evaluation.instruction_following."""

import pytest

from eduboard_bench.evaluation.instruction_following import calculate_instruction_following


def test_empty_steps_returns_not_applicable():
    result = calculate_instruction_following(
        expected_steps=[],
        recognized_frame_text=["some text"],
    )
    assert result.status == "not_applicable"
    assert result.score is None


def test_no_frames_returns_failed():
    result = calculate_instruction_following(
        expected_steps=["Write the equation"],
        recognized_frame_text=[],
    )
    assert result.status == "failed"
    assert result.score is None


def test_all_steps_found_scores_one():
    frames = ["Write the equation here", "Now subtract 3 from both sides", "x = 4"]
    steps = ["Write the equation", "Subtract 3", "x = 4"]
    result = calculate_instruction_following(
        expected_steps=steps,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(1.0, abs=0.01)


def test_missing_steps_reduce_score():
    frames = ["Write the equation here"]
    steps = ["Write the equation", "Completely absent step xyz", "Also missing abc"]
    result = calculate_instruction_following(
        expected_steps=steps,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    assert result.score < 1.0


def test_no_steps_found_scores_zero():
    frames = ["random unrelated content"]
    steps = ["Draw a balance scale", "Subtract from both sides"]
    result = calculate_instruction_following(
        expected_steps=steps,
        recognized_frame_text=frames,
    )
    assert result.status == "scored"
    assert result.score == pytest.approx(0.0, abs=0.05)


def test_anchors_reduce_score_when_missing():
    frames = ["Write the equation"]
    steps = ["Write the equation"]
    # Anchor not present in any frame
    result = calculate_instruction_following(
        expected_steps=steps,
        recognized_frame_text=frames,
        step_anchors=["completely absent anchor xyz"],
    )
    assert result.status == "scored"
    # step found (1.0) × anchor (0.0) = 0.0
    assert result.score == pytest.approx(0.0, abs=0.01)


def test_details_contain_completed_and_missing():
    frames = ["Draw a triangle"]
    steps = ["Draw a triangle", "Label the angles"]
    result = calculate_instruction_following(
        expected_steps=steps,
        recognized_frame_text=frames,
    )
    assert "completed_steps" in result.details
    assert "missing_steps" in result.details
    assert len(result.details["completed_steps"]) + len(result.details["missing_steps"]) == 2
