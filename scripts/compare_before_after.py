"""
Build a before/after fine-tuning comparison table.

Loads two results.json files (base model and LoRA fine-tuned model),
joins on prompt_id, and writes a Markdown table showing per-metric
delta for each prompt plus overall averages.

Usage:
    python scripts/compare_before_after.py \\
        --before outputs/reports/results.json \\
        --after  outputs/reports/cogvideox-2b-lora/results.json \\
        --output docs/finetuning_results.md

If only --before is provided (no fine-tuned results yet), the script
writes a template table with placeholder values and an honest note.
"""

import argparse
import json
import sys
from pathlib import Path

METRICS = [
    "text_accuracy",
    "temporal_consistency",
    "instruction_following",
    "stroke_order",
    "mathematical_correctness",
    "aggregate_score",
]

METRIC_LABELS = {
    "text_accuracy": "Text Accuracy",
    "temporal_consistency": "Temporal Consistency",
    "instruction_following": "Instruction Following",
    "stroke_order": "Stroke Order",
    "mathematical_correctness": "Math Correctness",
    "aggregate_score": "Aggregate (weighted)",
}


def load_results(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {r["prompt_id"]: r for r in raw}
    return {raw["prompt_id"]: raw}


def fmt(val) -> str:
    if val is None:
        return "n/a"
    return f"{val:.3f}"


def delta_str(before, after) -> str:
    if before is None or after is None:
        return "—"
    d = after - before
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.3f}"


def main():
    parser = argparse.ArgumentParser(
        description="Compare base vs fine-tuned benchmark results."
    )
    parser.add_argument(
        "--before", required=True,
        help="results.json from base model run."
    )
    parser.add_argument(
        "--after", default=None,
        help="results.json from fine-tuned model run. Omit to generate placeholder table."
    )
    parser.add_argument(
        "--output", default="docs/finetuning_results.md",
        help="Output Markdown file."
    )
    parser.add_argument(
        "--before-label", default="Base (CogVideoX-2B)",
        help="Label for the base model column."
    )
    parser.add_argument(
        "--after-label", default="Fine-tuned (LoRA 200 steps)",
        help="Label for the fine-tuned model column."
    )
    args = parser.parse_args()

    before_path = Path(args.before)
    if not before_path.exists():
        print(f"Before results not found: {before_path}", file=sys.stderr)
        sys.exit(1)

    before = load_results(before_path)

    after: dict[str, dict] = {}
    after_available = False
    if args.after:
        after_path = Path(args.after)
        if after_path.exists():
            after = load_results(after_path)
            after_available = True
        else:
            print(
                f"Warning: after results not found at {after_path}. "
                "Generating placeholder table.",
                file=sys.stderr,
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompt_ids = sorted(set(before.keys()) | set(after.keys()))

    # --- Compute per-metric averages ---
    def avg(results: dict, metric: str) -> float | None:
        vals = [
            r[metric] for r in results.values()
            if r.get(metric) is not None
        ]
        return sum(vals) / len(vals) if vals else None

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# EduBoard-Bench — Fine-Tuning Results\n\n")

        if not after_available:
            f.write(
                "> ⚠️  **Fine-tuned results not yet available.**  "
                "Run the following to generate them:\n"
                ">\n"
                "> ```bash\n"
                "> # 1. Build synthetic training data\n"
                "> python scripts/build_finetune_set.py\n"
                ">\n"
                "> # 2. Fine-tune (requires 16GB GPU)\n"
                "> python scripts/finetune_lora.py --config config/finetune/cogvideox_lora.yaml\n"
                ">\n"
                "> # 3. Run benchmark on the LoRA checkpoint\n"
                "> python scripts/run_adapter_benchmark.py \\\\\n"
                ">     --model cogvideox-2b \\\\\n"
                ">     --lora-weights outputs/checkpoints/cogvideox_lora/checkpoint-200 \\\\\n"
                ">     --output-dir outputs/videos/cogvideox-2b-lora \\\\\n"
                ">     --limit 10 --seed 42\n"
                ">\n"
                "> # 4. Evaluate\n"
                "> python scripts/evaluate_videos.py \\\\\n"
                ">     --files data/prompts/maths.json \\\\\n"
                ">     --videos-dir outputs/videos/cogvideox-2b-lora \\\\\n"
                ">     --reports-dir outputs/reports/cogvideox-2b-lora\n"
                ">\n"
                "> # 5. Re-run this script\n"
                "> python scripts/compare_before_after.py \\\\\n"
                f">     --before {args.before} \\\\\n"
                f">     --after outputs/reports/cogvideox-2b-lora/results.json\n"
                "> ```\n\n"
            )

        f.write("## Aggregate Comparison\n\n")

        # Aggregate table
        f.write(f"| Metric | {args.before_label} | {args.after_label} | Δ |\n")
        f.write("|--------|" + "-" * (len(args.before_label) + 2) + "|" +
                "-" * (len(args.after_label) + 2) + "|---|\n")

        for m in METRICS:
            b_avg = avg(before, m)
            a_avg = avg(after, m) if after_available else None
            d = delta_str(b_avg, a_avg)
            after_cell = fmt(a_avg) if after_available else "*pending*"
            f.write(f"| {METRIC_LABELS[m]} | {fmt(b_avg)} | {after_cell} | {d} |\n")

        f.write("\n## Per-Prompt Results\n\n")

        # Per-prompt table header
        col_b = args.before_label[:20]
        col_a = (args.after_label[:20]) if after_available else "pending"
        f.write(f"| Prompt ID | Metric | {col_b} | {col_a} | Δ |\n")
        f.write("|-----------|--------|" + "-" * (len(col_b) + 2) + "|" +
                "-" * (len(col_a) + 2) + "|---|\n")

        for pid in prompt_ids:
            b_rec = before.get(pid, {})
            a_rec = after.get(pid, {}) if after_available else {}
            first_row = True
            for m in METRICS:
                bval = b_rec.get(m)
                aval = a_rec.get(m) if after_available else None
                if bval is None and aval is None:
                    continue
                pid_cell = f"`{pid}`" if first_row else ""
                after_cell = fmt(aval) if after_available else "*pending*"
                f.write(
                    f"| {pid_cell} | {METRIC_LABELS[m]} | "
                    f"{fmt(bval)} | {after_cell} | {delta_str(bval, aval)} |\n"
                )
                first_row = False

        f.write("\n## Methodology\n\n")
        f.write(
            "- **Base model:** CogVideoX-2B, no fine-tuning, seed=42, 50 inference steps\n"
            "- **Fine-tuned:** CogVideoX-2B + LoRA (rank 32), 200 steps on synthetic whiteboard videos\n"
            "- **Training data:** Programmatic whiteboard videos generated by `build_finetune_set.py`\n"
            "- **Evaluation:** Same 10 prompts, same seed, same metrics pipeline\n"
            "- **Honest reporting:** If Δ is negative or negligible, it is reported as-is. "
            "No cherry-picking.\n\n"
        )
        f.write(
            "### Expected outcomes\n\n"
            "Fine-tuning on synthetic whiteboard videos should improve:\n"
            "- **text_accuracy** — model learns to render equations with correct spacing\n"
            "- **temporal_consistency** — model learns text should persist across frames\n"
            "- **stroke_order** — model learns to present steps in teaching sequence\n\n"
            "Fine-tuning is unlikely to improve:\n"
            "- **mathematical_correctness** — the model has no symbolic reasoning; "
            "only OCR similarity improves\n"
            "- **instruction_following** on novel diagram prompts — requires more data\n\n"
            "> If no improvement is observed, this will be reported honestly. "
            "Fine-tuning on 100-200 steps with 10-50 videos may produce no measurable improvement; "
            "this is a known limitation of small LoRA runs.\n"
        )

    print(f"Saved: {out_path}")
    if after_available:
        print("\nAggregate deltas:")
        for m in METRICS:
            b_avg = avg(before, m)
            a_avg = avg(after, m)
            print(f"  {METRIC_LABELS[m]:<30}  {fmt(b_avg)} → {fmt(a_avg)}  Δ={delta_str(b_avg, a_avg)}")


if __name__ == "__main__":
    main()
