"""Shared result types for official metrics.

Official scores are in [0, 1]. A metric that cannot be scored is omitted.
Omitted metrics are never stored as 0 or 1.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MetricStatus = Literal[
    "scored",
    "not_applicable",
    "insufficient_evidence",
    "failed",
]


class MetricResult(BaseModel):
    name: str
    score: float | None = None
    status: MetricStatus
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("score")
    @classmethod
    def score_in_unit_interval(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {value}")
        return round(float(value), 4)


def scored(name: str, score: float, **details: Any) -> MetricResult:
    return MetricResult(
        name=name,
        score=max(0.0, min(1.0, float(score))),
        status="scored",
        details=details,
    )


def omitted(
    name: str,
    status: MetricStatus,
    reason: str,
    **details: Any,
) -> MetricResult:
    return MetricResult(
        name=name,
        score=None,
        status=status,
        reason=reason,
        details=details,
    )
