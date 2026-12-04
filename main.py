"""
EduBoard-Bench — unified entry point.

Runs the full benchmark pipeline in sequence or delegates to individual
scripts. All sub-commands are thin wrappers; the real logic lives in
scripts/ and src/eduboard_bench/.

Quick start (no GPU needed):
    python main.py pipeline --provider dummy --limit 5

Full pipeline on real model (16GB GPU required):
    python main.py pipeline --provider cogvideox-2b --limit 10 --resume

Sub-commands:
    validate    Validate all 50 prompts (schema, duplicates, distributions)
    generate    Generate videos (dummy or real model)
    evaluate    Run all 5 metrics on generated videos
    report      Build Markdown report + GIFs
    annotate    Launch Gradio human annotation UI
    pipeline    Run validate → generate → evaluate → report in sequence
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def run(cmd: list[str], check: bool = True) -> int:
    """Run a Python script from the scripts/ directory."""
    full = [sys.executable] + cmd
    print(f"\n{'='*60}")
    print(f"  {' '.join(full)}")
    print("=" * 60)
    result = subprocess.run(full, cwd=str(ROOT))
    if check and result.returncode not in (0, -1):  # -1 is Windows quirk
        print(f"\nCommand failed with exit code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    return result.returncode


def cmd_validate(args: argparse.Namespace) -> None:
    run(["scripts/validate_prompt.py"])


def cmd_generate(args: argparse.Namespace) -> None:
    if args.provider == "dummy":
        cmd = [
            "scripts/run_benchmark.py",
            "--provider", "dummy",
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
    else:
        cmd = [
            "scripts/run_adapter_benchmark.py",
            "--model", args.provider,
            "--seed", str(args.seed),
        ]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.resume:
            cmd.append("--resume")
        if args.shard:
            cmd += ["--shard", args.shard]
        if args.lora_weights:
            cmd += ["--lora-weights", args.lora_weights]
    run(cmd)


def cmd_evaluate(args: argparse.Namespace) -> None:
    videos_dir = (
        f"outputs/videos/{args.provider}"
        if args.provider != "dummy"
        else "outputs/videos"
    )
    cmd = [
        "scripts/evaluate_videos.py",
        "--files",
        "data/prompts/maths.json",
        "data/prompts/english.json",
        "data/prompts/physics.json",
        "--videos-dir", videos_dir,
        "--reports-dir", f"outputs/reports/{args.provider}",
        "--judge", args.judge,
    ]
    if args.shard:
        cmd += ["--shard", args.shard]
    run(cmd)


def cmd_report(args: argparse.Namespace) -> None:
    results_path = (
        f"outputs/reports/{args.provider}/results.json"
        if args.provider != "dummy"
        else "outputs/reports/results.json"
    )
    cmd = [
        "scripts/make_report.py",
        "--results", results_path,
        "--output-md", f"outputs/reports/{args.provider}/report.md",
        "--output-json", f"outputs/reports/{args.provider}/report_summary.json",
    ]
    if args.gifs:
        cmd.append("--gifs")
    run(cmd)


def cmd_annotate(args: argparse.Namespace) -> None:
    videos_dir = (
        f"outputs/videos/{args.provider}"
        if args.provider != "dummy"
        else "outputs/videos"
    )
    cmd = [
        "scripts/annotate.py",
        "--videos-dir", videos_dir,
        "--files",
        "data/prompts/maths.json",
        "data/prompts/english.json",
        "data/prompts/physics.json",
    ]
    if args.share:
        cmd.append("--share")
    run(cmd)


def cmd_pipeline(args: argparse.Namespace) -> None:
    print("\nEduBoard-Bench — Full Pipeline")
    print(f"  Provider : {args.provider}")
    print(f"  Limit    : {args.limit or 'all'}")
    print(f"  Shard    : {args.shard or 'none'}")
    print(f"  Judge    : {args.judge}")

    cmd_validate(args)
    cmd_generate(args)
    cmd_evaluate(args)
    cmd_report(args)
    print("\nPipeline complete.")
    print(f"  Report : outputs/reports/{args.provider}/report.md")
    if args.gifs:
        print(f"  GIFs   : outputs/gifs/{args.provider}/")


def _add_common(p: argparse.ArgumentParser) -> None:
    """Add flags shared across multiple sub-commands."""
    p.add_argument(
        "--provider",
        default="dummy",
        help="Video provider: 'dummy' or a model name like 'cogvideox-2b'.",
    )
    p.add_argument("--limit", type=int, default=None,
                   help="Max prompts to process.")
    p.add_argument("--resume", action="store_true",
                   help="Skip already-generated videos.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed.")
    p.add_argument(
        "--shard", default=None, metavar="I/N",
        help="Run shard I of N (e.g. --shard 0/3). See docs/scaling.md.",
    )
    p.add_argument("--judge", default="dummy", choices=["dummy", "gemini"],
                   help="Evaluation judge.")
    p.add_argument("--gifs", action="store_true",
                   help="Export GIFs in report step.")
    p.add_argument("--share", action="store_true",
                   help="Create public Gradio link (annotate step).")
    p.add_argument("--lora-weights", dest="lora_weights", default=None,
                   help="LoRA checkpoint for generate step.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="EduBoard-Bench: benchmark for AI-generated educational videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subs = parser.add_subparsers(dest="command", required=True)

    for name, fn, help_text in [
        ("validate", cmd_validate, "Validate all 50 prompts"),
        ("generate", cmd_generate, "Generate videos"),
        ("evaluate", cmd_evaluate, "Evaluate generated videos"),
        ("report",   cmd_report,   "Build report and GIFs"),
        ("annotate", cmd_annotate, "Human annotation UI"),
        ("pipeline", cmd_pipeline, "Run full pipeline end-to-end"),
    ]:
        sub = subs.add_parser(name, help=help_text)
        _add_common(sub)
        sub.set_defaults(func=fn)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
