"""
Bootstrap results.json from the existing OCR JSON cache.

Reads every outputs/ocr/*.json, re-runs all metric modules over the
cached frame_results, and writes outputs/reports/results.json.

This is a one-off tool to unblock Phase 3 on machines where the full
evaluate_videos.py pipeline cannot run (no GPU, no Tesseract on PATH).
mathematical_correctness is skipped when SymPy is unavailable.

Usage:
    python scripts/bootstrap_results.py
"""

import json
import sys
from pathlib import Path

# --- make sure src/ is importable without installing the package ---
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from eduboard_bench.prompts import load_prompt_files
from eduboard_bench.evaluation.text_accuracy import calculate_text_accuracy
from eduboard_bench.evaluation.temporal_consistency import calculate_temporal_consistency
from eduboard_bench.evaluation.instruction_following import calculate_instruction_following
from eduboard_bench.evaluation.stroke_order import calculate_stroke_order_score
from eduboard_bench.evaluation.aggregate import aggregate_scores
from eduboard_bench.evaluation.judge import DummyJudge
from eduboard_bench.types import omitted

# mathematical_correctness requires SymPy — import defensively
try:
    from eduboard_bench.evaluation.mathematical_correctness import evaluate_mathematical_correctness
    _MATH_AVAILABLE = True
except Exception:
    _MATH_AVAILABLE = False
    print("  [warning] mathematical_correctness unavailable (SymPy not installed); skipping")

PROMPT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/physics.json",
    "data/prompts/english.json",
]
OCR_DIR   = Path("outputs/ocr")
OUT_PATH  = Path("outputs/reports/results.json")

def main():
    dataset   = load_prompt_files(PROMPT_FILES)
    prompt_map = {r.id: r for r in dataset.records}
    judge      = DummyJudge()
    results    = []

    for ocr_path in sorted(OCR_DIR.glob("*.json")):
        pid = ocr_path.stem
        if pid not in prompt_map:
            print(f"  skip {pid} — not in prompt files")
            continue

        record = prompt_map[pid]
        with open(ocr_path, encoding="utf-8") as f:
            ocr = json.load(f)

        # Normalise frame list — strip legacy 'matches' key
        frames_clean = [
            {"frame": fr.get("frame", ""), "recognized_text": fr.get("recognized_text", "")}
            for fr in ocr.get("frame_results", [])
        ]
        rft = [fr["recognized_text"] for fr in frames_clean]

        text_acc   = calculate_text_accuracy(frames_clean, record.expected_text,
                                             record.expected_equations)
        temporal   = calculate_temporal_consistency(frames_clean, record.expected_text,
                                                    teaching_format=record.teaching_format)
        instr      = calculate_instruction_following(record.expected_steps, rft)
        stroke     = calculate_stroke_order_score(record.expected_draw_order, rft,
                                                  {k: " ".join(v) for k, v in record.draw_evidence.items()},
                                                  record.teaching_format)
        if _MATH_AVAILABLE:
            math_corr = evaluate_mathematical_correctness(frames_clean,
                                                          record.expected_equations,
                                                          record.expected_steps)
        else:
            math_corr = omitted("mathematical_correctness", "failed",
                                "SymPy not installed in this environment.")
        agg        = aggregate_scores([text_acc, instr, stroke, math_corr])
        judge_r    = judge.evaluate(record.prompt, record.expected_steps,
                                    record.expected_draw_order, rft)

        t_score = temporal.get("overall_temporal_consistency")
        results.append({
            "prompt_id":               pid,
            "subject":                 record.subject,
            "grade":                   record.grade,
            "frames_evaluated":        len(frames_clean),
            "text_accuracy":           text_acc.score,
            "temporal_consistency":    t_score,
            "instruction_following":   instr.score,
            "stroke_order":            stroke.score,
            "mathematical_correctness": math_corr.score,
            "aggregate_score":         agg.weighted_score,
            "text_accuracy_detail":    text_acc.model_dump(),
            "temporal_consistency_detail": temporal,
            "instruction_following_detail": instr.model_dump(),
            "stroke_order_detail":     stroke.model_dump(),
            "mathematical_correctness_detail": math_corr.model_dump(),
            "aggregate_detail":        agg.model_dump(),
            "judge":                   judge_r.model_dump(),
        })
        print(f"  {pid}: text={text_acc.score} temporal={t_score} "
              f"instr={instr.score} stroke={stroke.score} "
              f"math={math_corr.score} agg={agg.weighted_score}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {len(results)} records → {OUT_PATH}")

if __name__ == "__main__":
    main()
