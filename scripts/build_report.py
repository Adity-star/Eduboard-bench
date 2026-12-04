"""Re-generate CSV and Markdown reports from existing OCR JSON outputs.

Reads all ``*.json`` files in the OCR output directory and writes
``full_metrics.csv`` and ``report.md`` into the reports directory.

Usage::

    python scripts/build_report.py
    python scripts/build_report.py --ocr-dir outputs/ocr --reports-dir outputs/reports
"""

import argparse
import sys

from eduboard_bench.reporting.report import build_report_from_ocr_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build benchmark reports from existing OCR JSON outputs."
    )
    parser.add_argument(
        "--ocr-dir",
        default="outputs/ocr",
        help="Directory containing per-prompt OCR JSON files (default: outputs/ocr).",
    )
    parser.add_argument(
        "--reports-dir",
        default="outputs/reports",
        help="Directory where report files are written (default: outputs/reports).",
    )
    parser.add_argument(
        "--title",
        default="EduBoard-Bench Results",
        help="Report title shown in the Markdown header.",
    )

    args = parser.parse_args()

    try:
        build_report_from_ocr_outputs(
            ocr_dir=args.ocr_dir,
            reports_dir=args.reports_dir,
            title=args.title,
        )
    except FileNotFoundError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"Report generation failed: {error}", file=sys.stderr)
        raise

    print(f"Reports written to {args.reports_dir}/")


if __name__ == "__main__":
    main()
