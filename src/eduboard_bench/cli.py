"""Command-line entry point for EduBoard-Bench.

Usage::

    eduboard-bench generate --provider dummy --limit 5
    eduboard-bench evaluate --judge dummy
    eduboard-bench report
    eduboard-bench run --limit 5

All commands accept ``--help`` for full option descriptions.
"""

import argparse
import sys
from pathlib import Path

DEFAULT_PROMPT_FILES = [
    "data/prompts/mathematics.json",
    "data/prompts/physics.json",
    "data/prompts/english_language.json",
]


def cmd_validate(args: argparse.Namespace) -> int:
    from eduboard_bench.prompts import load_prompt_files

    files = args.files or DEFAULT_PROMPT_FILES
    try:
        dataset = load_prompt_files(files)
    except Exception as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 1

    print(f"Validated {len(dataset.records)} prompts across {len(files)} file(s).")
    print(f"Unique IDs: {len(dataset.ids)}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from eduboard_bench.generation.registry import get_generator
    from eduboard_bench.prompts import load_prompt_files

    files = args.files or DEFAULT_PROMPT_FILES

    try:
        dataset = load_prompt_files(files)
    except Exception as error:
        print(f"Failed to load prompts: {error}", file=sys.stderr)
        return 1

    records = dataset.records

    if args.prompt_ids:
        requested = set(args.prompt_ids)
        records = [r for r in records if r.id in requested]

    if args.limit is not None:
        records = records[: args.limit]

    if not records:
        print("No prompts selected.", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generator = get_generator(args.provider)

    if args.model:
        generator.model_name = args.model

    manifest_path = output_dir / "manifest.jsonl"
    success_count = 0

    print(f"Generating {len(records)} videos using {generator.provider_name}...")

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for idx, record in enumerate(records, start=1):
            print(f"[{idx}/{len(records)}] {record.id}...")
            result = generator.generate(record, output_dir)
            manifest.write(result.model_dump_json() + "\n")

            if result.success:
                success_count += 1
                print(f"  Saved: {result.video_path}")
            else:
                print(f"  Failed: {result.error_message}")

    print(f"Done: {success_count}/{len(records)} succeeded.")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from eduboard_bench.media.ocr import evaluate_video_text
    from eduboard_bench.prompts import load_prompt_files
    from eduboard_bench.reporting.metrics_table import build_metrics_table
    from eduboard_bench.reporting.report import write_csv_report, write_markdown_report

    files = args.files or DEFAULT_PROMPT_FILES

    try:
        dataset = load_prompt_files(files)
    except Exception as error:
        print(f"Failed to load prompts: {error}", file=sys.stderr)
        return 1

    records = dataset.records

    if args.prompt_ids:
        requested = set(args.prompt_ids)
        records = [r for r in records if r.id in requested]

    videos_dir = Path(args.videos_dir)
    frames_dir = Path(args.frames_dir)
    ocr_dir = Path(args.ocr_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for record in records:
        video_path = videos_dir / f"{record.id}.mp4"
        if not video_path.exists():
            print(f"Skipping {record.id}: video not found at {video_path}")
            continue

        print(f"Evaluating {record.id}...")

        try:
            result = evaluate_video_text(
                video_path=video_path,
                expected_text=record.expected_text,
                expected_steps=record.expected_steps,
                expected_draw_order=record.expected_draw_order,
                frames_directory=frames_dir / record.id,
                ocr_output_path=ocr_dir / f"{record.id}.json",
                frame_interval=args.frame_interval,
                judge_provider=args.judge,
                judge_model=args.judge_model,
            )
        except Exception as error:
            import traceback
            print(f"Failed to evaluate {record.id}: {error}")
            traceback.print_exc()
            continue

        tc = result["temporal_consistency"]
        judge = result["judge"]

        rows.append(
            {
                "prompt_id": record.id,
                "subject": record.subject,
                "grade": record.grade,
                "level": str(record.level),
                "teaching_format": record.teaching_format,
                "text_rendering_accuracy": result["text_rendering_accuracy"],
                "temporal_consistency": tc.get("overall_temporal_consistency"),
                "instruction_following_score": judge.get("instruction_following_score", 0) / 100.0,
                "stroke_order_score": judge.get("stroke_order_score", 0) / 100.0,
                "frames_evaluated": result["frames_evaluated"],
                "judge_provider": args.judge,
            }
        )

    if not rows:
        print("No videos were evaluated.", file=sys.stderr)
        return 1

    df = build_metrics_table(rows)
    csv_path = reports_dir / "full_metrics.csv"
    md_path = reports_dir / "report.md"

    write_csv_report(df, csv_path)
    write_markdown_report(df, md_path)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved report: {md_path}")
    print(f"Evaluated: {len(rows)} videos")

    for col in ["text_rendering_accuracy", "temporal_consistency", "instruction_following_score"]:
        if col in df.columns:
            mean_val = df[col].dropna().mean()
            print(f"  {col}: {mean_val:.4f}")

    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from eduboard_bench.reporting.report import build_report_from_ocr_outputs

    try:
        build_report_from_ocr_outputs(
            ocr_dir=args.ocr_dir,
            reports_dir=args.reports_dir,
            title=args.title,
        )
        print(f"Report written to {args.reports_dir}")
    except Exception as error:
        print(f"Report generation failed: {error}", file=sys.stderr)
        return 1

    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run full pipeline: generate → evaluate."""

    # Delegate to generate then evaluate
    gen_ns = argparse.Namespace(
        files=args.files,
        provider=args.provider,
        model=args.model,
        output_dir=args.output_dir,
        limit=args.limit,
        prompt_ids=None,
    )
    rc = cmd_generate(gen_ns)
    if rc != 0:
        return rc

    eval_ns = argparse.Namespace(
        files=args.files,
        videos_dir=args.output_dir,
        frames_dir="outputs/frames",
        ocr_dir="outputs/ocr",
        reports_dir=args.reports_dir,
        frame_interval=6,
        judge=args.judge,
        judge_model=None,
        prompt_ids=None,
    )
    return cmd_evaluate(eval_ns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eduboard-bench",
        description="EduBoard-Bench: evaluation benchmark for educational video generation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    p_val = subparsers.add_parser("validate", help="Validate prompt files.")
    p_val.add_argument("--files", nargs="+", default=None, help="Prompt JSON files.")
    p_val.set_defaults(func=cmd_validate)

    # generate
    p_gen = subparsers.add_parser("generate", help="Generate benchmark videos.")
    p_gen.add_argument("--files", nargs="+", default=None)
    p_gen.add_argument("--provider", default="dummy")
    p_gen.add_argument("--model", default=None)
    p_gen.add_argument("--output-dir", default="outputs/videos")
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--prompt-ids", nargs="+", default=None)
    p_gen.set_defaults(func=cmd_generate)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate generated videos.")
    p_eval.add_argument("--files", nargs="+", default=None)
    p_eval.add_argument("--videos-dir", default="outputs/videos")
    p_eval.add_argument("--frames-dir", default="outputs/frames")
    p_eval.add_argument("--ocr-dir", default="outputs/ocr")
    p_eval.add_argument("--reports-dir", default="outputs/reports")
    p_eval.add_argument("--frame-interval", type=int, default=6)
    p_eval.add_argument("--judge", default="dummy")
    p_eval.add_argument("--judge-model", default=None)
    p_eval.add_argument("--prompt-ids", nargs="+", default=None)
    p_eval.set_defaults(func=cmd_evaluate)

    # report
    p_rep = subparsers.add_parser("report", help="Build report from existing OCR outputs.")
    p_rep.add_argument("--ocr-dir", default="outputs/ocr")
    p_rep.add_argument("--reports-dir", default="outputs/reports")
    p_rep.add_argument("--title", default="EduBoard-Bench Results")
    p_rep.set_defaults(func=cmd_report)

    # run
    p_run = subparsers.add_parser("run", help="Run full generate+evaluate pipeline.")
    p_run.add_argument("--files", nargs="+", default=None)
    p_run.add_argument("--provider", default="dummy")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--output-dir", default="outputs/videos")
    p_run.add_argument("--reports-dir", default="outputs/reports")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--judge", default="dummy")
    p_run.set_defaults(func=cmd_run)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
