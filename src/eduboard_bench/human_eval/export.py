"""Export and summarise human evaluation results."""

import csv
from pathlib import Path
from typing import Any

from .protocol import HumanEvalResult
from .rubric import DIMENSION_NAMES

_SCORE_COLS = [
    "accuracy_score",
    "clarity_score",
    "teaching_quality_score",
    "logical_progression_score",
    "completeness_score",
    "overall_score",
]


def export_to_csv(results: list[HumanEvalResult], path: str | Path) -> None:
    """Write human evaluation results to a CSV file.

    Args:
        results: List of :class:`~.protocol.HumanEvalResult` objects.
        path: Output file path.  Parent directories are created if needed.
    """

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        # Write an empty file with just the header
        fieldnames = [
            "prompt_id", "video_path", "evaluator_id", "timestamp",
            *_SCORE_COLS,
            "notes",
        ]
        with resolved.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
        return

    rows = [r.to_flat_dict() for r in results]
    fieldnames = list(rows[0].keys())

    with resolved.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_summary(results: list[HumanEvalResult]) -> dict[str, Any]:
    """Compute per-dimension and overall mean scores.

    Args:
        results: List of :class:`~.protocol.HumanEvalResult` objects.

    Returns:
        Dict with keys: ``n``, ``overall_mean``, and one key per
        dimension name containing the mean score for that dimension.
        Returns all zeros when *results* is empty.
    """

    if not results:
        return {
            "n": 0,
            "overall_mean": 0.0,
            **{dim: 0.0 for dim in DIMENSION_NAMES},
        }

    n = len(results)
    summary: dict[str, Any] = {"n": n}

    for dim in DIMENSION_NAMES:
        values = [getattr(r, dim) for r in results]
        summary[dim] = round(sum(values) / n, 4)

    summary["overall_mean"] = round(
        sum(r.overall_score for r in results) / n, 4
    )

    return summary
