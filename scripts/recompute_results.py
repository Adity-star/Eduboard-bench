"""
Recompute metric scores from existing OCR JSON files.

Use this when you have OCR cache but want to regenerate results.json
after metric code changes, without re-running frame extraction + OCR.

Usage:
    python scripts/recompute_results.py \
        --ocr-dir outputs/ocr \
        --files data/prompts/maths.json data/prompts/physics.json data/prompts/english.json \
        --reports-dir outputs/reports
"""

import argparse
import json
import sys
from pathlib import Path

from eduboard_bench.prompts import load_prompt_files
from eduboard_bench.evaluation.text_accuracy import calculate_text_accuracy
from eduboard_bench.evaluation.temporal_consistency import calculate_temporal_consistency
from eduboard_bench.evaluation.instruction_following import calculate_instruction_following
from eduboard_bench.evaluation.stroke_order import calculate_stroke_order_score
from eduboard_bench.evaluation.mathematical_correctness import evaluate_mathematical_correctness
from eduboard_bench.evaluation.aggregate import aggregate_scores
from eduboard_bench.evaluation.judge import DummyJudge

DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/physics.json",
    "data/prompts/english.json",
]


def main():
    parser = argparse.ArgumentParser(
        description="Recompute metrics from cached OCR JSON without re-running OCR."
    )
    parser.add_argument("--ocr-dir", default="outputs/ocr")
    parser.add_argument("--files", nargs="+", default=DEFAULT_PROMPT_FILES)
    parser.add_argument("--reports-dir", default="outputs/reports")
    args = parser.parse_args()

    ocr_dir = Path(args.ocr_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_prompt_files(args.files)
    prompt_map = {r.id: r for r in dataset.records}

    judge = DummyJudge()
    full_results = []

    for ocr_path in sorted(ocr_dir.glob("*.json")):
        prompt_id = ocr_path.stem

        if prompt_id not in prompt_map:
            print(f"  Skipping {prompt_id}: not in prompt files")
            continue

        record = prompt_map[prompt_id]

        with open(ocr_path, "r", encoding="utf-8") as f:
            ocr_data = json.load(f)

        frame_results = ocr_data.get("frame_results", [])
        # Normalize: old format has 'matches' key inside each frame;
        # metric modules only need 'recognized_text'
        frame_results_clean = [
            {"frame": fr.get("frame", ""), "recognized_text": fr.get("recognized_text", "")}
            for fr in frame_results
        ]
        recognized_frame_text = [f["recognized_text"] for f in frame_results_clean]

        print(f"Processing {prompt_id} ({len(frame_results_clean)} frames)...")

        text_acc = calculate_text_accuracy(
            frame_results=frame_results_clean,
            expected_text=record.expected_text,
            expected_equations=record.expected_equations,
        )

        temporal = calculate_temporal_consistency(
            frame_results=frame_results_clean,
            expected_text=record.expected_text,
            teaching_format=record.teaching_format,
        )

        instr = calculate_instruction_following(
            expected_steps=record.expected_steps,
            recognized_frame_text=recognized_frame_text,
        )

        stroke = calculate_stroke_order_score(
            expected_draw_order=record.expected_draw_order,
            recognized_frame_text=recognized_frame_text,
            draw_evidence={k: " ".join(v) for k, v in record.draw_evidence.items()},
            teaching_format=record.teaching_format,
        )

        math_corr = evaluate_mathematical_correctness(
            frame_results=frame_results_clean,
            expected_equations=record.expected_equations,
            expected_steps=record.expected_steps,
        )

        aggregate = aggregate_scores([text_acc, instr, stroke, math_corr])

        judge_result = judge.evaluate(
            prompt=record.prompt,
            expected_steps=record.expected_steps,
            expected_draw_order=record.expected_draw_order,
            recognized_frame_text=recognized_frame_text,
        )

        temporal_score = temporal.get("overall_temporal_consistency")

        result = {
            "prompt_id": prompt_id,
            "subject": record.subject,
            "grade": record.grade,
            "frames_evaluated": len(frame_results_clean),
            "text_accuracy": text_acc.score,
            "temporal_consistency": temporal_score,
            "instruction_following": instr.score,
            "stroke_order": stroke.score,
            "mathematical_correctness": math_corr.score,
            "aggregate_score": aggregate.weighted_score,
            "text_accuracy_detail": text_acc.model_dump(),
            "temporal_consistency_detail": temporal,
            "instruction_following_detail": instr.model_dump(),
            "stroke_order_detail": stroke.model_dump(),
            "mathematical_correctness_detail": math_corr.model_dump(),
            "aggregate_detail": aggregate.model_dump(),
            "judge": judge_result.model_dump(),
        }

        full_results.append(result)

        print(
            f"  text={text_acc.score}  temporal={temporal_score}  "
            f"instr={instr.score}  stroke={stroke.score}  "
            f"math={math_corr.score}  agg={aggregate.weighted_score}"
        )

    if not full_results:
        print("No results computed.", file=sys.stderr)
        sys.exit(1)

    out_path = reports_dir / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(full_results)} results to {out_path}")


if __name__ == "__main__":
    main()
