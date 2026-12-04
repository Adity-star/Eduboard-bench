"""CSV and Markdown report generation for EduBoard-Bench results.

Usage::

    from eduboard_bench.reporting.report import write_csv_report, write_markdown_report

    write_csv_report(df, "outputs/reports/metrics.csv")
    write_markdown_report(df, "outputs/reports/report.md")
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from .metrics_table import _NUMERIC_COLS, build_metrics_table


def write_csv_report(df: "pd.DataFrame", path: str | Path) -> None:
    """Write the metrics DataFrame to a CSV file.

    Parent directories are created automatically.

    Args:
        df: Metrics DataFrame from :func:`~.metrics_table.build_metrics_table`.
        path: Output file path.
    """

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(resolved, index=False, encoding="utf-8")


def write_json_report(results: list[dict[str, Any]], path: str | Path) -> None:
    """Write raw per-prompt result dicts to a JSON file.

    Args:
        results: List of per-prompt result dicts.
        path: Output file path.
    """

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


def write_markdown_report(
    df: "pd.DataFrame",
    path: str | Path,
    title: str = "EduBoard-Bench Results",
) -> None:
    """Write a human-readable Markdown report.

    The report includes:
    - Overall benchmark statistics (mean, std, min, max per metric).
    - Per-subject and per-level breakdowns.
    - Failure analysis (text accuracy < 0.5).
    - Full per-prompt results table.

    Args:
        df: Metrics DataFrame.
        path: Output file path.
        title: Report title shown in the H1 heading.
    """

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append(f"# {title}\n")
    lines.append(f"**Videos evaluated:** {len(df)}\n")

    # ------------------------------------------------------------------ #
    # Overall statistics
    # ------------------------------------------------------------------ #

    lines.append("## Overall Statistics\n")

    scored_num_cols = [c for c in _NUMERIC_COLS if c in df.columns]
    if scored_num_cols:
        import pandas as pd

        stats = df[scored_num_cols].agg(["mean", "std", "min", "max"])
        lines.append(stats.round(4).to_markdown())
        lines.append("")

        # Confidence intervals (95%)
        lines.append("### 95% Confidence Intervals\n")
        n = len(df)
        if n > 1:
            for col in scored_num_cols:
                col_data = df[col].dropna()
                if len(col_data) < 2:
                    continue
                mean_val = col_data.mean()
                std_val = col_data.std()
                ci = 1.96 * std_val / math.sqrt(len(col_data))
                lines.append(
                    f"- **{col}**: {mean_val:.4f} ± {ci:.4f} "
                    f"[{max(0.0, mean_val - ci):.4f}, {min(1.0, mean_val + ci):.4f}]"
                )
        lines.append("")

    # ------------------------------------------------------------------ #
    # Per-subject breakdown
    # ------------------------------------------------------------------ #

    if "subject" in df.columns and scored_num_cols:
        lines.append("## Per-Subject Breakdown\n")
        subject_stats = df.groupby("subject")[scored_num_cols].mean().round(4)
        lines.append(subject_stats.to_markdown())
        lines.append("")

    # ------------------------------------------------------------------ #
    # Per-level breakdown
    # ------------------------------------------------------------------ #

    if "level" in df.columns and scored_num_cols:
        lines.append("## Per-Level Breakdown\n")
        level_stats = df.groupby("level")[scored_num_cols].mean().round(4)
        lines.append(level_stats.to_markdown())
        lines.append("")

    # ------------------------------------------------------------------ #
    # Per-teaching-format breakdown
    # ------------------------------------------------------------------ #

    if "teaching_format" in df.columns and scored_num_cols:
        format_counts = df["teaching_format"].value_counts()
        if len(format_counts) > 1:
            lines.append("## Per-Format Breakdown\n")
            fmt_stats = df.groupby("teaching_format")[scored_num_cols].mean().round(4)
            lines.append(fmt_stats.to_markdown())
            lines.append("")

    # ------------------------------------------------------------------ #
    # Failure analysis
    # ------------------------------------------------------------------ #

    if "text_rendering_accuracy" in df.columns:
        failures = df[df["text_rendering_accuracy"].lt(0.5)]
        if not failures.empty:
            lines.append("## Failure Analysis (text accuracy < 0.50)\n")
            fail_cols = [
                c for c in ["prompt_id", "subject", "text_rendering_accuracy", "temporal_consistency"]
                if c in failures.columns
            ]
            lines.append(failures[fail_cols].to_markdown(index=False))
            lines.append("")

    # ------------------------------------------------------------------ #
    # Full per-prompt table
    # ------------------------------------------------------------------ #

    lines.append("## Per-Prompt Results\n")
    from .metrics_table import format_metrics_table

    lines.append(format_metrics_table(df))
    lines.append("")

    resolved.write_text("\n".join(lines), encoding="utf-8")


def build_report_from_ocr_outputs(
    ocr_dir: str | Path,
    reports_dir: str | Path,
    title: str = "EduBoard-Bench Results",
) -> None:
    """Re-generate CSV and Markdown reports from existing OCR JSON outputs.

    Reads all ``*.json`` files in *ocr_dir*, builds the metrics table, and
    writes ``full_metrics.csv`` and ``report.md`` into *reports_dir*.

    Args:
        ocr_dir: Directory containing per-prompt OCR JSON outputs.
        reports_dir: Directory where report files are written.
        title: Report title.
    """

    ocr_path = Path(ocr_dir)
    reports_path = Path(reports_dir)

    ocr_files = sorted(ocr_path.glob("*.json"))
    if not ocr_files:
        raise FileNotFoundError(f"No OCR JSON files found in {ocr_dir}")

    rows: list[dict[str, Any]] = []
    for json_file in ocr_files:
        with json_file.open(encoding="utf-8") as fh:
            data = json.load(fh)

        tc = data.get("temporal_consistency", {})
        judge = data.get("judge", {})

        rows.append(
            {
                "prompt_id": json_file.stem,
                "text_rendering_accuracy": data.get("text_rendering_accuracy"),
                "temporal_consistency": tc.get("overall_temporal_consistency"),
                "instruction_following_score": (
                    judge.get("instruction_following_score", 0) / 100.0
                    if judge
                    else None
                ),
                "stroke_order_score": (
                    judge.get("stroke_order_score", 0) / 100.0
                    if judge
                    else None
                ),
                "frames_evaluated": data.get("frames_evaluated"),
            }
        )

    df = build_metrics_table(rows)
    write_csv_report(df, reports_path / "full_metrics.csv")
    write_markdown_report(df, reports_path / "report.md", title=title)
