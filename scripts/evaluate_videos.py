import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from eduboard_bench.media.ocr import evaluate_video_text
from eduboard_bench.prompts import load_prompt_files

from eduboard_bench.evaluation.temporal_consistency import (
    calculate_temporal_consistency,
)

DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    # "data/prompts/science.jsonl",
    # "data/prompts/english.jsonl",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate generated videos for text-rendering accuracy."
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_PROMPT_FILES,
        help="Prompt JSONL files.",
    )

    parser.add_argument(
        "--videos-dir",
        default="outputs/videos",
        help="Directory containing generated videos.",
    )

    parser.add_argument(
        "--frames-dir",
        default="outputs/frames",
        help="Directory where extracted frames are saved.",
    )

    parser.add_argument(
        "--ocr-dir",
        default="outputs/ocr",
        help="Directory where OCR results are saved.",
    )

    parser.add_argument(
        "--reports-dir",
        default="outputs/reports",
        help="Directory where metric reports are saved.",
    )

    parser.add_argument(
        "--frame-interval",
        type=int,
        default=6,
        help="Evaluate every Nth frame.",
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
        help="Judge provider: dummy or gemini.",
    )

    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model name, for example gemini-2.5-flash.",
    )

    args = parser.parse_args()

    try:
        dataset = load_prompt_files(args.files)
    except Exception as error:
        print(f"Failed to load prompts: {error}")
        sys.exit(1)

    records = dataset.records

    if args.prompt_ids:
        requested_ids = set(args.prompt_ids)
        records = [
            record for record in records if record.id in requested_ids
        ]

    videos_directory = Path(args.videos_dir)
    frames_directory = Path(args.frames_dir)
    ocr_directory = Path(args.ocr_dir)
    reports_directory = Path(args.reports_dir)

    reports_directory.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []

    for record in records:
        video_path = videos_directory / f"{record.id}.mp4"

        if not video_path.exists():
            print(f"Skipping {record.id}: video not found.")
            continue

        print(f"Evaluating {record.id}...")

        try:
            result = evaluate_video_text(
                video_path=video_path,
                expected_text=record.expected_text,
                expected_steps=record.expected_steps,
                expected_draw_order=record.expected_draw_order,
                frames_directory=frames_directory / record.id,
                ocr_output_path=ocr_directory / f"{record.id}.json",
                frame_interval=args.frame_interval,
                judge_provider=args.judge,
                judge_model=args.judge_model,
            )

        except Exception as error:
            import traceback

            print(f"\nFailed to evaluate {record.id}")
            print(f"Error: {error}")
            traceback.print_exc()
            continue

        temporal_result = result["temporal_consistency"]

        judge_result = result["judge"]

        metric_rows.append(
            {
                "prompt_id": record.id,
                "subject": record.subject,
                "grade": record.grade,
                "video_path": str(video_path),
                "frames_evaluated": result["frames_evaluated"],
                "expected_text_count": result["expected_text_count"],
                "matched_text_count": result["matched_text_count"],
                "text_rendering_accuracy": result[
                    "text_rendering_accuracy"
                ],
                "temporal_consistency": result["temporal_consistency"][
                    "overall_temporal_consistency"
                ],
                "instruction_following_score": judge_result[
                    "instruction_following_score"
                ],
                "stroke_order_score": judge_result[
                    "stroke_order_score"
                ],
                "missing_steps": "; ".join(
                    judge_result["missing_steps"]
                ),
                "order_issues": "; ".join(
                    judge_result["order_issues"]
                ),
                "judge_explanation": judge_result["explanation"],
            }
        )

    if not metric_rows:
        print("No videos were evaluated.")
        sys.exit(1)

    metrics = pd.DataFrame(metric_rows)

    metrics_csv = reports_directory / "full_metrics.csv"
    metrics.to_csv(metrics_csv, index=False, encoding="utf-8")

    average_text_accuracy = metrics["text_rendering_accuracy"].mean()
    average_temporal_consistency = metrics["temporal_consistency"].mean()
    average_instruction_following = metrics[
        "instruction_following_score"
    ].mean()
    average_stroke_order = metrics["stroke_order_score"].mean()

    summary_path = reports_directory / "summary.md"

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("# EduBoard-Bench: Text and Temporal Consistency\n\n")
        file.write(f"**Videos evaluated:** {len(metrics)}\n\n")
        file.write(
            f"**Average text-rendering accuracy:** "
            f"{average_text_accuracy:.2%}\n\n"
        )
        file.write(
            f"**Average temporal consistency:** "
            f"{average_temporal_consistency:.2%}\n\n"
        )
        file.write("## Per-prompt results\n\n")
        file.write(
            metrics[
                [
                    "prompt_id",
                    "frames_evaluated",
                    "expected_text_count",
                    "matched_text_count",
                    "text_rendering_accuracy",
                    "temporal_consistency",
                    "instruction_following_score",
                    "stroke_order_score",
                    "missing_steps",
                    "order_issues",
                ]
            ].to_markdown(index=False)
        )

    print(f"Saved metrics: {metrics_csv}")
    print(f"Saved summary: {summary_path}")
    print(
        f"Average text-rendering accuracy: "
        f"{average_text_accuracy:.2%}"
    )
    print(
        f"Average temporal consistency: "
        f"{average_temporal_consistency:.2%}"
    )
    print(
        f"Average instruction following: "
        f"{average_instruction_following:.2%}/100"
    )
    print(
        f"Average stroke order: "
        f"{average_stroke_order:.2%}/100"
    )


if __name__ == "__main__":
    main()