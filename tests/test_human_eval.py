"""Tests for the human_eval package."""

import csv
import pytest

from eduboard_bench.human_eval import (
    HumanEvalResult,
    HumanEvalTask,
    cohen_kappa,
    compute_summary,
    export_to_csv,
    mean_absolute_agreement,
)


def _make_task(prompt_id: str = "math_001") -> HumanEvalTask:
    return HumanEvalTask(
        prompt_id=prompt_id,
        video_path="outputs/videos/math_001.mp4",
        evaluator_id="teacher_1",
    )


def _make_result(
    accuracy=4, clarity=3, teaching=4, logical=5, completeness=3
) -> HumanEvalResult:
    return HumanEvalResult(
        task=_make_task(),
        accuracy_score=accuracy,
        clarity_score=clarity,
        teaching_quality_score=teaching,
        logical_progression_score=logical,
        completeness_score=completeness,
    )


# --- HumanEvalResult validation -------------------------------------------

def test_score_out_of_range_raises():
    with pytest.raises(Exception):
        HumanEvalResult(
            task=_make_task(),
            accuracy_score=6,  # > 5
            clarity_score=3,
            teaching_quality_score=3,
            logical_progression_score=3,
            completeness_score=3,
        )


def test_score_zero_raises():
    with pytest.raises(Exception):
        HumanEvalResult(
            task=_make_task(),
            accuracy_score=0,  # < 1
            clarity_score=3,
            teaching_quality_score=3,
            logical_progression_score=3,
            completeness_score=3,
        )


def test_valid_result_overall_score():
    r = _make_result(accuracy=5, clarity=5, teaching=5, logical=5, completeness=5)
    assert r.overall_score == pytest.approx(5.0)


def test_overall_score_is_mean():
    r = _make_result(accuracy=4, clarity=2, teaching=4, logical=4, completeness=1)
    assert r.overall_score == pytest.approx(3.0)


# --- cohen_kappa ----------------------------------------------------------

def test_identical_ratings_kappa_one():
    ratings = [1, 2, 3, 4, 5]
    assert cohen_kappa(ratings, ratings) == pytest.approx(1.0)


def test_different_lengths_raises():
    with pytest.raises(ValueError):
        cohen_kappa([1, 2, 3], [1, 2])


def test_empty_lists_raises():
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_kappa_between_minus_one_and_one():
    a = [1, 2, 3, 4, 5]
    b = [5, 4, 3, 2, 1]
    kappa = cohen_kappa(a, b)
    assert -1.0 <= kappa <= 1.0


def test_mean_absolute_agreement_perfect():
    ratings = [3, 4, 5, 2, 1]
    assert mean_absolute_agreement(ratings, ratings) == pytest.approx(0.0)


def test_mean_absolute_agreement_known_value():
    a = [1, 2]
    b = [3, 4]
    # |1-3| + |2-4| / 2 = 2.0
    assert mean_absolute_agreement(a, b) == pytest.approx(2.0)


# --- export_to_csv --------------------------------------------------------

def test_export_to_csv_creates_file(tmp_path):
    result = _make_result()
    output = tmp_path / "human_eval.csv"
    export_to_csv([result], output)
    assert output.exists()
    assert output.stat().st_size > 0


def test_export_to_csv_parseable(tmp_path):
    results = [_make_result(), _make_result(accuracy=2, clarity=2)]
    output = tmp_path / "human_eval.csv"
    export_to_csv(results, output)
    with output.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert len(rows) == 2
    assert "accuracy_score" in rows[0]


def test_export_empty_list_writes_header_only(tmp_path):
    output = tmp_path / "empty.csv"
    export_to_csv([], output)
    assert output.exists()
    with output.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows == []


# --- compute_summary ------------------------------------------------------

def test_compute_summary_empty():
    s = compute_summary([])
    assert s["n"] == 0
    assert s["overall_mean"] == 0.0


def test_compute_summary_known_values():
    r1 = _make_result(accuracy=4, clarity=4, teaching=4, logical=4, completeness=4)
    r2 = _make_result(accuracy=2, clarity=2, teaching=2, logical=2, completeness=2)
    s = compute_summary([r1, r2])
    assert s["n"] == 2
    assert s["accuracy_score"] == pytest.approx(3.0)
    assert s["overall_mean"] == pytest.approx(3.0)
