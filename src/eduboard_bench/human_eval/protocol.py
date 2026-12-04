"""Data models for the EduBoard-Bench human evaluation protocol."""

from datetime import datetime, timezone
from typing import Annotated

from pydantic import BaseModel, Field, field_validator


class HumanEvalTask(BaseModel):
    """Identifies one human evaluation assignment."""

    prompt_id: str = Field(min_length=1)
    video_path: str = Field(min_length=1)
    evaluator_id: str = Field(min_length=1)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )


_ScoreField = Annotated[int, Field(ge=1, le=5)]


class HumanEvalResult(BaseModel):
    """Scores produced by a teacher evaluating one video.

    All five scoring dimensions use a 1–5 integer scale:

    - **1** = very poor / fails completely
    - **3** = acceptable / meets minimum standard
    - **5** = excellent / exceeds expectations

    See :data:`~eduboard_bench.human_eval.rubric.RUBRIC` for detailed
    scoring criteria per dimension.
    """

    task: HumanEvalTask

    accuracy_score: _ScoreField
    clarity_score: _ScoreField
    teaching_quality_score: _ScoreField
    logical_progression_score: _ScoreField
    completeness_score: _ScoreField

    notes: str = ""

    @field_validator(
        "accuracy_score",
        "clarity_score",
        "teaching_quality_score",
        "logical_progression_score",
        "completeness_score",
    )
    @classmethod
    def score_in_range(cls, value: int) -> int:
        if not 1 <= value <= 5:
            raise ValueError(f"Score must be between 1 and 5, got {value}")
        return value

    @property
    def overall_score(self) -> float:
        """Unweighted mean of all five dimensions."""
        return (
            self.accuracy_score
            + self.clarity_score
            + self.teaching_quality_score
            + self.logical_progression_score
            + self.completeness_score
        ) / 5.0

    def to_flat_dict(self) -> dict:
        """Return a flat dict suitable for CSV export."""
        return {
            "prompt_id": self.task.prompt_id,
            "video_path": self.task.video_path,
            "evaluator_id": self.task.evaluator_id,
            "timestamp": self.task.timestamp,
            "accuracy_score": self.accuracy_score,
            "clarity_score": self.clarity_score,
            "teaching_quality_score": self.teaching_quality_score,
            "logical_progression_score": self.logical_progression_score,
            "completeness_score": self.completeness_score,
            "overall_score": round(self.overall_score, 2),
            "notes": self.notes,
        }
