"""Aggregate per-dimension metric results into a single benchmark score."""

from pydantic import BaseModel, Field

from ..types import MetricResult

_DEFAULT_WEIGHTS: dict[str, float] = {
    "text_accuracy": 0.20,
    "temporal_consistency": 0.20,
    "instruction_following": 0.20,
    "stroke_order": 0.15,
    "subject_correctness": 0.15,
    "pedagogical_clarity": 0.10,
}


class AggregateScore(BaseModel):
    """Combined benchmark result for one evaluated video."""

    overall_score: float | None
    weighted_score: float | None
    scored_metrics: list[str]
    skipped_metrics: list[str]
    metric_count: int
    scored_count: int
    weights_used: dict[str, float] = Field(default_factory=dict)


def aggregate_scores(
    metric_results: list[MetricResult],
    weights: dict[str, float] | None = None,
) -> AggregateScore:
    """Combine per-dimension :class:`MetricResult` objects.

    Only metrics with ``status == 'scored'`` and a non-None score
    contribute to the numeric scores.

    Args:
        metric_results: One result per evaluation dimension.
        weights: Optional per-metric weight overrides. Defaults to
            :data:`_DEFAULT_WEIGHTS`.

    Returns:
        An :class:`AggregateScore` with both unweighted and
        weighted overall scores.
    """

    effective_weights = dict(_DEFAULT_WEIGHTS)
    if weights:
        effective_weights.update(weights)

    scored_metrics: list[str] = []
    skipped_metrics: list[str] = []

    for result in metric_results:
        if result.status == "scored" and result.score is not None:
            scored_metrics.append(result.name)
        else:
            skipped_metrics.append(result.name)

    if not scored_metrics:
        return AggregateScore(
            overall_score=None,
            weighted_score=None,
            scored_metrics=[],
            skipped_metrics=skipped_metrics,
            metric_count=len(metric_results),
            scored_count=0,
            weights_used=effective_weights,
        )

    score_map: dict[str, float] = {
        r.name: r.score  # type: ignore[assignment]
        for r in metric_results
        if r.status == "scored" and r.score is not None
    }

    # Unweighted mean
    overall_score = sum(score_map.values()) / len(score_map)

    # Weighted mean (only over scored metrics)
    weight_total = sum(
        effective_weights.get(name, 1.0 / len(scored_metrics))
        for name in scored_metrics
    )
    if weight_total > 0:
        weighted_score = (
            sum(
                score_map[name]
                * effective_weights.get(name, 1.0 / len(scored_metrics))
                for name in scored_metrics
            )
            / weight_total
        )
    else:
        weighted_score = overall_score

    return AggregateScore(
        overall_score=round(overall_score, 4),
        weighted_score=round(weighted_score, 4),
        scored_metrics=scored_metrics,
        skipped_metrics=skipped_metrics,
        metric_count=len(metric_results),
        scored_count=len(scored_metrics),
        weights_used=effective_weights,
    )
