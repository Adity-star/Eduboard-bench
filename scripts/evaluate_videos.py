"""
Evaluate generated videos across all five benchmark metrics.

Metrics:
  text_accuracy           – OCR token recall (expected_text + equations)
  temporal_consistency    – persistence of text across frames
  instruction_following   – fraction of teaching steps evidenced
  stroke_order            – sequence adherence (LIS-based)
  mathematical_correctness – algebraic + step correctness (SymPy)

Outputs per --reports-dir:
  full_metrics.csv   – one row per video, all numeric scores
  summary.md         – human-readable aggregate table
  results.json       – machine-readable, includes per-metric detail
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from eduboard_bench.media.ocr import evaluate_video_text
from eduboard_bench.prompts import load_prompt_files

DEFAULT_PROMPT_FILES = [
    "data/prompts/mathematics.json",
    "data/prompts/physics.json",
    "data/prompts/english_language.json",
]


def _none_to_null(value) -> float | None:
    """Convert None to explicit null for display; keeps 0.0 as 0.0."""
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated videos for all benchmark metrics."
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_PROMPT_FILES,
        help="Prompt JSON files to load.",
    )

    parser.add_argument(
        "--videos-dir",
        default="outputs/videos",
        help="Directory containing generated .mp4 files.",
    )

    parser.add_argument(
        "--frames-dir",
        default="outputs/frames",
        help="Directory where extracted frames are saved.",
    )

    parser.add_argument(
        "--ocr-dir",
        default="outputs/ocr",
        help="Directory where per-video OCR JSON is saved.",
    )

    parser.add_argument(
        "--reports-dir",
        default="outputs/reports",
        help="Directory where CSV, Markdown, and JSON reports are saved.",
    )

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=6,
        help="Evaluate every Nth frame (default: 6).",
    )

    parser.add_argument(
        "--prompt-ids",
        nargs="+",
        default=None,
        help="Evaluate only these prompt IDs.",
    )

    parser.add_argument(
        "--judge",
        default="dummy",
        choices=["dummy", "gemini"],
        help="Judge provider: dummy (no API key) or gemini.",
    )

    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model name, e.g. gemini-2.5-flash.",
    )

    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help=(
            "Evaluate only shard I of N prompts (0-indexed, round-robin). "
            "Example: --shard 1/4 evaluates every 4th prompt starting at index 1."
        ),
    )

    args = parser.parse_args()

    # Load prompts
    try:
        dataset = load_prompt_files(args.files)
    except Exception as error:
        print(f"Failed to load prompts: {error}", file=sys.stderr)
        sys.exit(1)

    records = dataset.records

    if args.prompt_ids:
        requested_ids = set(args.prompt_ids)
        records = [r for r in records if r.id in requested_ids]

    # Shard: round-robin assignment so shards are balanced regardless of total count
    if args.shard is not None:
        try:
            i_str, n_str = args.shard.split("/")
            shard_i, shard_n = int(i_str), int(n_str)
            if not (0 <= shard_i < shard_n):
                raise ValueError
        except (ValueError, AttributeError):
            print(
                f"Invalid --shard '{args.shard}'. Format: I/N where 0 <= I < N.",
                file=sys.stderr,
            )
            sys.exit(1)
        total = len(records)
        records = [r for idx, r in enumerate(records) if idx % shard_n == shard_i]
        print(f"Shard {shard_i}/{shard_n}: evaluating {len(records)}/{total} prompts")

    if not records:
        print("No prompts selected.", file=sys.stderr)
        sys.exit(1)

    videos_directory = Path(args.videos_dir)
    frames_directory = Path(args.frames_dir)
    ocr_directory = Path(args.ocr_dir)
    reports_directory = Path(args.reports_dir)
    reports_directory.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []
    full_results: list[dict] = []

    for record in records:
        video_path = videos_directory / f"{record.id}.mp4"

        if not video_path.exists():
            print(f"  Skipping {record.id}: video not found at {video_path}")
            continue

        print(f"Evaluating {record.id}...")

        try:
            result = evaluate_video_text(
                video_path=video_path,
                expected_text=record.expected_text,
                expected_steps=record.expected_steps,
                expected_draw_order=record.expected_draw_order,
                expected_equations=record.expected_equations,
                draw_evidence={k: list(v) for k, v in record.draw_evidence.items()},
                prompt_text=record.prompt,
                teaching_format=record.teaching_format,
                frames_directory=frames_directory / record.id,
                ocr_output_path=ocr_directory / f"{record.id}.json",
                frame_interval=args.frame_interval,
                judge_provider=args.judge,
                judge_model=args.judge_model,
            )

        except Exception as error:
            import traceback
            print(f"  Failed to evaluate {record.id}: {error}")
            traceback.print_exc()
            continue

        judge = result["judge"]

        metric_rows.append({
            "prompt_id": record.id,
            "subject": record.subject,
            "grade": record.grade,
            "frames_evaluated": result["frames_evaluated"],
            "text_accuracy": result["text_accuracy"],
            "temporal_consistency": result["temporal_consistency"],
            "instruction_following": result["instruction_following"],
            "stroke_order": result["stroke_order"],
            "mathematical_correctness": result["mathematical_correctness"],
            "aggregate_score": result["aggregate_score"],
            # Judge outputs kept for reference
            "judge_instruction_following": judge["instruction_following_score"],
            "judge_stroke_order": judge["stroke_order_score"],
            "missing_steps": "; ".join(judge["missing_steps"]),
            "order_issues": "; ".join(judge["order_issues"]),
            "judge_explanation": judge["explanation"],
        })

        full_results.append({
            "prompt_id": record.id,
            "subject": record.subject,
            "grade": record.grade,
            **result,
        })

    if not metric_rows:
        print("No videos were evaluated.", file=sys.stderr)
        sys.exit(1)

    metrics = pd.DataFrame(metric_rows)

    # ------------------------------------------------------------------ #
    # CSV output
    # ------------------------------------------------------------------ #
    csv_path = reports_directory / "full_metrics.csv"
    metrics.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Saved metrics CSV: {csv_path}")

    # ------------------------------------------------------------------ #
    # JSON output (machine-readable, includes all metric detail)
    # ------------------------------------------------------------------ #
    json_path = reports_directory / "results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)
    print(f"Saved results JSON: {json_path}")

    # ------------------------------------------------------------------ #
    # Markdown summary
    # ------------------------------------------------------------------ #
    score_cols = [
        "text_accuracy",
        "temporal_consistency",
        "instruction_following",
        "stroke_order",
        "mathematical_correctness",
        "aggregate_score",
    ]

    # Compute column averages, skipping None
    averages = {col: metrics[col].dropna().mean() for col in score_cols}

    summary_path = reports_directory / "summary.md"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("# EduBoard-Bench Evaluation Summary\n\n")
        f.write(f"**Videos evaluated:** {len(metrics)}\n\n")
        f.write("## Aggregate Scores\n\n")
        f.write("| Metric | Average |\n|--------|--------|\n")
        labels = {
            "text_accuracy": "Text Accuracy",
            "temporal_consistency": "Temporal Consistency",
            "instruction_following": "Instruction Following",
            "stroke_order": "Stroke Order",
            "mathematical_correctness": "Mathematical Correctness",
            "aggregate_score": "**Aggregate (weighted)**",
        }
        for col, label in labels.items():
            avg = averages[col]
            cell = f"{avg:.2%}" if avg == avg else "n/a"  # nan check
            f.write(f"| {label} | {cell} |\n")

        f.write("\n## Per-Prompt Results\n\n")
        display_cols = ["prompt_id", "subject"] + score_cols
        display = metrics[display_cols].copy()
        for col in score_cols:
            display[col] = display[col].apply(
                lambda v: f"{v:.3f}" if v == v else "n/a"
            )
        f.write(display.to_markdown(index=False))
        f.write("\n\n## Notes\n\n")
        f.write("- Scores are in [0, 1] unless marked n/a (metric not applicable).\n")
        f.write("- `aggregate_score` uses weights: text 20%, temporal 20%, "
                "instruction 20%, stroke 15%, math 15%, pedagogy 10%.\n")
        f.write("- Judge scores are heuristic only when `--judge dummy` is used.\n")

    print(f"Saved summary: {summary_path}")

    # ------------------------------------------------------------------ #
    # Print summary to stdout
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 55)
    print("RESULTS")
    print("=" * 55)
    for col, label in labels.items():
        avg = averages[col]
        cell = f"{avg:.2%}" if avg == avg else "n/a"
        print(f"  {label:<32} {cell}")
    print("=" * 55)


if __name__ == "__main__":
    main()
