"""Tests for evaluation.aggregate."""

import pytest

from eduboard_bench.evaluation.aggregate import aggregate_scores
from eduboard_bench.types import omitted, scored


def test_empty_list_returns_none_overall():
    result = aggregate_scores([])
    assert result.overall_score is None
    assert result.weighted_score is None
    assert result.scored_count == 0
    assert result.metric_count == 0


def test_all_scored_overall_is_mean():
    metrics = [
        scored("text_accuracy", 0.8),
        scored("temporal_consistency", 0.6),
    ]
    result = aggregate_scores(metrics)
    assert result.overall_score == pytest.approx(0.7, abs=0.001)
    assert result.scored_count == 2
    assert result.metric_count == 2


def test_mixed_scored_and_omitted_counts_correct():
    metrics = [
        scored("text_accuracy", 1.0),
        omitted("instruction_following", "not_applicable", "No steps provided."),
        omitted("stroke_order", "failed", "No video."),
    ]
    result = aggregate_scores(metrics)
    assert result.scored_count == 1
    assert result.metric_count == 3
    assert len(result.skipped_metrics) == 2
    assert result.overall_score == pytest.approx(1.0, abs=0.001)


def test_all_omitted_returns_none():
    metrics = [
        omitted("text_accuracy", "not_applicable", "reason"),
        omitted("stroke_order", "failed", "reason"),
    ]
    result = aggregate_scores(metrics)
    assert result.overall_score is None
    assert result.weighted_score is None


def test_weighted_score_differs_from_unweighted():
    # Give text_accuracy weight 0.9, stroke_order weight 0.1
    metrics = [
        scored("text_accuracy", 1.0),
        scored("stroke_order", 0.0),
    ]
    custom_weights = {"text_accuracy": 0.9, "stroke_order": 0.1}
    result = aggregate_scores(metrics, weights=custom_weights)
    # Unweighted = 0.5, weighted ≈ 0.9
    assert result.overall_score == pytest.approx(0.5, abs=0.01)
    assert result.weighted_score == pytest.approx(0.9, abs=0.01)


def test_scored_metrics_names_in_result():
    metrics = [
        scored("text_accuracy", 0.75),
        scored("temporal_consistency", 0.85),
    ]
    result = aggregate_scores(metrics)
    assert "text_accuracy" in result.scored_metrics
    assert "temporal_consistency" in result.scored_metrics


def test_scores_clamped_to_unit_interval():
    # scored() already clamps, but aggregate should not go outside [0,1]
    metrics = [scored("text_accuracy", 1.0), scored("temporal_consistency", 1.0)]
    result = aggregate_scores(metrics)
    assert 0.0 <= result.overall_score <= 1.0
    assert 0.0 <= result.weighted_score <= 1.0
