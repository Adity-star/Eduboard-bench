"""Tests for reporting.metrics_table and reporting.report."""

import pytest


def _sample_rows():
    return [
        {
            "prompt_id": "math_linear_equation_001",
            "subject": "mathematics",
            "grade": "class_8",
            "level": "middle",
            "teaching_format": "whiteboard",
            "text_rendering_accuracy": 0.85,
            "temporal_consistency": 0.90,
            "instruction_following_score": 0.70,
            "stroke_order_score": 0.65,
            "frames_evaluated": 12,
            "judge_provider": "dummy",
        },
        {
            "prompt_id": "phys_newtons_second_law_001",
            "subject": "physics",
            "grade": "class_9",
            "level": "secondary",
            "teaching_format": "whiteboard",
            "text_rendering_accuracy": 0.40,  # below 0.5 — appears in failure analysis
            "temporal_consistency": 0.80,
            "instruction_following_score": 0.60,
            "stroke_order_score": 0.55,
            "frames_evaluated": 10,
            "judge_provider": "dummy",
        },
    ]


# --- build_metrics_table --------------------------------------------------

def test_build_metrics_table_returns_dataframe():
    from eduboard_bench.reporting.metrics_table import build_metrics_table

    df = build_metrics_table(_sample_rows())
    assert len(df) == 2


def test_build_metrics_table_has_expected_columns():
    from eduboard_bench.reporting.metrics_table import build_metrics_table

    df = build_metrics_table(_sample_rows())
    assert "prompt_id" in df.columns
    assert "text_rendering_accuracy" in df.columns
    assert "temporal_consistency" in df.columns


def test_build_metrics_table_fills_missing_columns():
    from eduboard_bench.reporting.metrics_table import build_metrics_table

    rows = [{"prompt_id": "test_001"}]  # missing most columns
    df = build_metrics_table(rows)
    assert "text_rendering_accuracy" in df.columns


def test_build_metrics_table_numeric_columns_are_float():
    import pandas as pd
    from eduboard_bench.reporting.metrics_table import build_metrics_table

    df = build_metrics_table(_sample_rows())
    assert df["text_rendering_accuracy"].dtype == float


# --- write_csv_report -----------------------------------------------------

def test_write_csv_report_creates_file(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_csv_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "metrics.csv"
    write_csv_report(df, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_write_csv_report_parseable(tmp_path):
    import csv as _csv

    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_csv_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "metrics.csv"
    write_csv_report(df, out)

    with out.open(encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    assert len(rows) == 2
    assert "prompt_id" in rows[0]


# --- write_markdown_report ------------------------------------------------

def test_write_markdown_report_creates_file(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_markdown_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "report.md"
    write_markdown_report(df, out)
    assert out.exists()
    assert out.stat().st_size > 100


def test_write_markdown_report_contains_title(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_markdown_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "report.md"
    write_markdown_report(df, out, title="Test Benchmark Results")
    content = out.read_text(encoding="utf-8")
    assert "Test Benchmark Results" in content


def test_write_markdown_report_contains_per_subject(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_markdown_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "report.md"
    write_markdown_report(df, out)
    content = out.read_text(encoding="utf-8")
    assert "Per-Subject" in content


def test_write_markdown_report_failure_section_present(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_markdown_report

    # Row with text_rendering_accuracy = 0.40 triggers failure section
    df = build_metrics_table(_sample_rows())
    out = tmp_path / "report.md"
    write_markdown_report(df, out)
    content = out.read_text(encoding="utf-8")
    assert "Failure" in content


def test_write_markdown_creates_parent_dirs(tmp_path):
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_markdown_report

    df = build_metrics_table(_sample_rows())
    out = tmp_path / "nested" / "deep" / "report.md"
    write_markdown_report(df, out)
    assert out.exists()
