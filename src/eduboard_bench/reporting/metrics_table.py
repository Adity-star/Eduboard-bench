"""Metrics table construction and formatting for benchmark reports.

Builds a pandas DataFrame from per-prompt evaluation result dicts and
provides a Markdown-table formatter for use in Markdown report files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

# Columns produced by the evaluation pipeline (must match evaluate_videos.py)
_COLUMNS = [
    "prompt_id",
    "subject",
    "grade",
    "level",
    "teaching_format",
    "text_rendering_accuracy",
    "temporal_consistency",
    "instruction_following_score",
    "stroke_order_score",
    "mathematical_correctness",
    "overall_score",
    "frames_evaluated",
    "judge_provider",
]

_NUMERIC_COLS = [
    "text_rendering_accuracy",
    "temporal_consistency",
    "instruction_following_score",
    "stroke_order_score",
    "mathematical_correctness",
    "overall_score",
]


def build_metrics_table(rows: list[dict[str, Any]]) -> "pd.DataFrame":
    """Build a tidy metrics DataFrame from per-prompt result dicts.

    Missing columns are filled with ``None``.  Numeric columns are cast
    to ``float`` where possible so aggregation functions work correctly.

    Args:
        rows: One dict per evaluated prompt, in the format produced by
            ``scripts/evaluate_videos.py``.

    Returns:
        A :class:`pandas.DataFrame` with the columns defined in
        :data:`_COLUMNS`.
    """

    import pandas as pd  # deferred import — pandas is optional for callers

    df = pd.DataFrame(rows)

    # Ensure all expected columns exist (fill missing with None)
    for col in _COLUMNS:
        if col not in df.columns:
            df[col] = None

    # Reorder to canonical column order (keeping any extra columns at the end)
    extra_cols = [c for c in df.columns if c not in _COLUMNS]
    df = df[_COLUMNS + extra_cols]

    # Coerce numeric columns
    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def format_metrics_table(df: "pd.DataFrame") -> str:
    """Return a Markdown table string from a metrics DataFrame.

    Only the canonical columns are included.  Numeric values are rounded
    to four decimal places.

    Args:
        df: DataFrame produced by :func:`build_metrics_table`.

    Returns:
        A Markdown-formatted table string.
    """

    display_cols = [c for c in _COLUMNS if c in df.columns]
    display_df = df[display_cols].copy()

    for col in _NUMERIC_COLS:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)

    return display_df.to_markdown(index=False)
