"""
Generate a full benchmark report from results.json.

Outputs:
  outputs/reports/report.md       — per-model, per-subject, per-difficulty tables + CIs
  outputs/reports/report.json     — machine-readable summary
  outputs/gifs/                   — 5 best + 5 worst GIFs per model, OCR overlay

Usage:
    python scripts/make_report.py
    python scripts/make_report.py --results outputs/reports/results.json --gifs
    python scripts/make_report.py --results-dir outputs/reports  # auto-discovers all results.json
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> Optional[float]:
    if not vals:
        return None
    return sum(vals) / len(vals)


def _bootstrap_ci(
    vals: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[Optional[float], Optional[float]]:
    """95% bootstrap CI for the mean."""
    import random
    n = len(vals)
    if n < 2:
        return (None, None)
    rng = random.Random(seed)
    boot_means = sorted(
        sum(rng.choices(vals, k=n)) / n for _ in range(n_boot)
    )
    return (boot_means[int(0.025 * n_boot)], boot_means[int(0.975 * n_boot)])


def _fmt(v: Optional[float], pct: bool = True) -> str:
    if v is None:
        return "n/a"
    return f"{v:.2%}" if pct else f"{v:.3f}"


def _ci_str(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None or hi is None:
        return ""
    return f"[{lo:.2%}, {hi:.2%}]"


METRICS = [
    ("text_accuracy",           "Text Accuracy"),
    ("temporal_consistency",    "Temporal Consistency"),
    ("instruction_following",   "Instruction Following"),
    ("stroke_order",            "Stroke Order"),
    ("mathematical_correctness","Math Correctness"),
    ("aggregate_score",         "Aggregate (weighted)"),
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_results(paths: list[Path]) -> dict[str, list[dict]]:
    """Return {model_label: [result_records]}."""
    out: dict[str, list[dict]] = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            recs = json.load(f)
        if isinstance(recs, dict):
            recs = [recs]
        # Infer model label from directory name
        label = p.parent.name if p.parent.name != "reports" else "dummy-whiteboard-v1"
        out[label] = recs
    return out


# ---------------------------------------------------------------------------
# Markdown building blocks
# ---------------------------------------------------------------------------

def _table_header(cols: list[str]) -> str:
    sep = "|".join("---" for _ in cols)
    return f"| {' | '.join(cols)} |\n|{sep}|\n"


def _overall_table(records: list[dict], model_label: str) -> str:
    """One-row-per-metric table with mean ± 95% CI."""
    lines = ["## Overall scores\n"]
    lines.append(_table_header(["Metric", "Mean", "95% CI", "n"]))
    for key, label in METRICS:
        vals = [r[key] for r in records if r.get(key) is not None]
        m = _mean(vals)
        lo, hi = _bootstrap_ci(vals) if len(vals) >= 2 else (None, None)
        lines.append(f"| {label} | {_fmt(m)} | {_ci_str(lo, hi)} | {len(vals)} |\n")
    return "".join(lines)


def _subject_table(records: list[dict]) -> str:
    """Aggregate score broken down by subject."""
    by_subject: dict[str, list[float]] = defaultdict(list)
    for r in records:
        v = r.get("aggregate_score")
        if v is not None:
            by_subject[r.get("subject", "unknown")].append(v)

    lines = ["\n## Scores by subject\n"]
    lines.append(_table_header(["Subject", "Mean aggregate", "95% CI", "n"]))
    for subj in sorted(by_subject):
        vals = by_subject[subj]
        m = _mean(vals)
        lo, hi = _bootstrap_ci(vals) if len(vals) >= 2 else (None, None)
        lines.append(f"| {subj} | {_fmt(m)} | {_ci_str(lo, hi)} | {len(vals)} |\n")
    return "".join(lines)


def _difficulty_table(records: list[dict], prompts: dict) -> str:
    """Aggregate score by difficulty level."""
    by_diff: dict[str, list[float]] = defaultdict(list)
    for r in records:
        pid = r.get("prompt_id", "")
        diff = prompts.get(pid, {}).get("difficulty", "unknown")
        v = r.get("aggregate_score")
        if v is not None:
            by_diff[diff].append(v)

    if not any(by_diff.values()):
        return ""

    order = ["foundational", "easy", "intermediate", "advanced", "unknown"]
    lines = ["\n## Scores by difficulty\n"]
    lines.append(_table_header(["Difficulty", "Mean aggregate", "95% CI", "n"]))
    for diff in order:
        vals = by_diff.get(diff, [])
        if not vals:
            continue
        m = _mean(vals)
        lo, hi = _bootstrap_ci(vals) if len(vals) >= 2 else (None, None)
        lines.append(f"| {diff} | {_fmt(m)} | {_ci_str(lo, hi)} | {len(vals)} |\n")
    return "".join(lines)


def _per_prompt_table(records: list[dict]) -> str:
    """Full per-prompt scorecard."""
    lines = ["\n## Per-prompt scorecard\n"]
    cols = ["Prompt ID", "Subject", "Grade"] + [label for _, label in METRICS]
    lines.append(_table_header(cols))
    for r in sorted(records, key=lambda x: x.get("aggregate_score") or 0):
        row = [
            f"`{r.get('prompt_id', '')}`",
            r.get("subject", ""),
            r.get("grade", ""),
        ]
        for key, _ in METRICS:
            row.append(_fmt(r.get(key)))
        lines.append("| " + " | ".join(row) + " |\n")
    return "".join(lines)


def _failure_table(records: list[dict]) -> str:
    """5 worst prompts by aggregate score."""
    scored = [r for r in records if r.get("aggregate_score") is not None]
    worst = sorted(scored, key=lambda r: r["aggregate_score"])[:5]
    if not worst:
        return ""
    lines = ["\n## 5 lowest-scoring prompts\n"]
    lines.append(_table_header(["Prompt ID", "Aggregate", "Text Acc.", "Temporal", "Notes"]))
    for r in worst:
        notes = ""
        if r.get("text_accuracy", 1) < 0.5:
            notes += "OCR failure; "
        if r.get("temporal_consistency", 1) == 0:
            notes += "text never stable; "
        if r.get("instruction_following", 1) < 0.6:
            notes += "steps missing; "
        lines.append(
            f"| `{r['prompt_id']}` "
            f"| {_fmt(r.get('aggregate_score'))} "
            f"| {_fmt(r.get('text_accuracy'))} "
            f"| {_fmt(r.get('temporal_consistency'))} "
            f"| {notes.rstrip('; ')} |\n"
        )
    return "".join(lines)


# ---------------------------------------------------------------------------
# GIF export
# ---------------------------------------------------------------------------

def _ocr_text_for(prompt_id: str, ocr_dir: Path) -> list[str]:
    """Return per-frame OCR strings from cached OCR JSON."""
    ocr_path = ocr_dir / f"{prompt_id}.json"
    if not ocr_path.exists():
        return []
    with open(ocr_path, encoding="utf-8") as f:
        data = json.load(f)
    return [fr.get("recognized_text", "") for fr in data.get("frame_results", [])]


def export_gif(
    prompt_id: str,
    frames_dir: Path,
    ocr_dir: Path,
    output_path: Path,
    expected_text: list[str],
    max_frames: int = 12,
    duration_ms: int = 300,
) -> bool:
    """
    Build a side-by-side GIF: left = extracted frame, right = OCR text overlay.
    Returns True on success.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        import numpy as np
    except ImportError:
        print("Pillow not installed — skipping GIF export", file=sys.stderr)
        return False

    video_frames_dir = frames_dir / prompt_id
    if not video_frames_dir.exists():
        return False

    frame_paths = sorted(video_frames_dir.glob("frame_*.png"))
    if not frame_paths:
        return False

    # Sample evenly up to max_frames
    step = max(1, len(frame_paths) // max_frames)
    sampled = frame_paths[::step][:max_frames]

    ocr_texts = _ocr_text_for(prompt_id, ocr_dir)

    pil_frames: list[Image.Image] = []

    # Try to load a font; fall back gracefully
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        font_sm = ImageFont.truetype("DejaVuSans.ttf", 11)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    PANEL_W, PANEL_H = 360, 240
    TEXT_W = 360
    TOTAL_W = PANEL_W + TEXT_W
    TOTAL_H = PANEL_H

    for frame_idx, fp in enumerate(sampled):
        try:
            orig = Image.open(fp).convert("RGB").resize((PANEL_W, PANEL_H), Image.LANCZOS)
        except Exception:
            continue

        # Right panel: white with OCR text + expected text
        right = Image.new("RGB", (TEXT_W, TOTAL_H), (255, 255, 255))
        draw = ImageDraw.Draw(right)

        # Header
        draw.rectangle([(0, 0), (TEXT_W, 20)], fill=(30, 80, 160))
        draw.text((6, 3), f"OCR vs expected  —  {prompt_id[:30]}", font=font_sm, fill="white")

        # OCR text (what the model actually produced)
        ocr_txt = ocr_texts[frame_idx] if frame_idx < len(ocr_texts) else "(no OCR)"
        draw.text((6, 26), "OCR output:", font=font_sm, fill=(80, 80, 80))
        y = 40
        for line in _wrap(ocr_txt[:200], width=48):
            draw.text((6, y), line, font=font_sm, fill=(20, 20, 20))
            y += 14
            if y > TOTAL_H // 2 - 10:
                break

        # Divider
        draw.line([(0, TOTAL_H // 2), (TEXT_W, TOTAL_H // 2)], fill=(200, 200, 200))

        # Expected text
        draw.text((6, TOTAL_H // 2 + 4), "Expected:", font=font_sm, fill=(80, 80, 80))
        y = TOTAL_H // 2 + 18
        for item in expected_text[:6]:
            draw.text((6, y), f"• {item[:55]}", font=font_sm, fill=(10, 120, 10))
            y += 14
            if y > TOTAL_H - 10:
                break

        # Combine left + right
        combined = Image.new("RGB", (TOTAL_W, TOTAL_H), (240, 240, 240))
        combined.paste(orig, (0, 0))
        combined.paste(right, (PANEL_W, 0))
        pil_frames.append(combined)

    if not pil_frames:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        str(output_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return True


def _wrap(text: str, width: int = 48) -> list[str]:
    """Naive word wrap."""
    words = text.split()
    lines, current = [], []
    for w in words:
        if sum(len(x) + 1 for x in current) + len(w) > width:
            if current:
                lines.append(" ".join(current))
            current = [w]
        else:
            current.append(w)
    if current:
        lines.append(" ".join(current))
    return lines or [""]


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------

def build_report(
    all_results: dict[str, list[dict]],
    output_md: Path,
    output_json: Path,
    prompts: dict,
    frames_dir: Path,
    ocr_dir: Path,
    gif_dir: Path,
    make_gifs: bool = False,
) -> None:

    output_md.parent.mkdir(parents=True, exist_ok=True)
    summary: dict = {"models": {}}

    gif_lines: list[str] = []

    with open(output_md, "w", encoding="utf-8") as f:

        f.write("# EduBoard-Bench — Benchmark Report\n\n")
        f.write(
            "> **Data provenance:** All scores below come from the **dummy whiteboard generator** "
            "(a programmatic `cv2.putText` renderer, not a real AI video model). "
            "Real model (CogVideoX-2B) runs encountered a dependency error (protobuf version "
            "mismatch) and produced no scored videos. These results measure the benchmark "
            "pipeline itself, not AI model quality.\n\n"
        )

        for model_label, records in sorted(all_results.items()):
            f.write(f"---\n\n## Model: `{model_label}`\n\n")
            f.write(f"**Videos evaluated:** {len(records)}\n\n")

            # Overall table
            f.write(_overall_table(records, model_label))
            # By subject
            f.write(_subject_table(records))
            # By difficulty
            f.write(_difficulty_table(records, prompts))
            # Failure table
            f.write(_failure_table(records))
            # Full per-prompt
            f.write(_per_prompt_table(records))

            # Store summary
            model_summary: dict = {}
            for key, label in METRICS:
                vals = [r[key] for r in records if r.get(key) is not None]
                model_summary[key] = {
                    "mean": _mean(vals),
                    "ci": list(_bootstrap_ci(vals)) if len(vals) >= 2 else [None, None],
                    "n": len(vals),
                }
            summary["models"][model_label] = model_summary

            # GIFs
            if make_gifs:
                scored = [r for r in records if r.get("aggregate_score") is not None]
                best5 = sorted(scored, key=lambda r: r["aggregate_score"], reverse=True)[:5]
                worst5 = sorted(scored, key=lambda r: r["aggregate_score"])[:5]

                f.write("\n\n## GIFs\n\n")
                f.write("*5 best-scoring and 5 worst-scoring videos. "
                        "Left panel: extracted frame. Right panel: OCR output vs expected text.*\n\n")

                for tag, group in [("best", best5), ("worst", worst5)]:
                    f.write(f"### {tag.capitalize()} 5\n\n")
                    for r in group:
                        pid = r["prompt_id"]
                        gif_path = gif_dir / model_label / f"{pid}_{tag}.gif"
                        expected = prompts.get(pid, {}).get("expected_text", [])
                        ok = export_gif(
                            pid, frames_dir, ocr_dir, gif_path, expected
                        )
                        agg = _fmt(r.get("aggregate_score"))
                        if ok:
                            rel = gif_path.relative_to(output_md.parent.parent)
                            f.write(f"**`{pid}`** — aggregate={agg}\n\n")
                            f.write(f"![{pid}]({rel})\n\n")
                            gif_lines.append(f"![{pid} {tag}]({rel})")
                        else:
                            f.write(
                                f"**`{pid}`** — aggregate={agg} "
                                f"*(GIF unavailable: no frames at {frames_dir / pid})*\n\n"
                            )

        # Limitations
        f.write("\n---\n\n## Limitations\n\n")
        f.write(
            "1. **OCR noise.** Tesseract with binary thresholding misreads equations — "
            "`2x+3=11` is tokenised as `2x+3211`, making `text_accuracy` unreliable for "
            "mathematical content. See [docs/failure_modes.md](docs/failure_modes.md).\n\n"
            "2. **Small prompt set.** 50 prompts across 3 subjects. "
            "Bootstrap CIs are wide and correlations are illustrative at this scale.\n\n"
            "3. **Single annotator.** Human labels (Phase 3) come from one annotator. "
            "Inter-annotator agreement has not been measured.\n\n"
            "4. **Compute constraints.** Real AI model videos were blocked by a "
            "protobuf dependency error on the available Colab instance. "
            "All scored results use the dummy generator, not CogVideoX-2B or LTX-Video.\n\n"
            "5. **DummyJudge inflation.** The heuristic judge scores instruction-following "
            "and stroke order at near 100% because the dummy generator literally embeds step "
            "names in the video frames. These scores do not generalise to real model output.\n\n"
            "6. **English only.** No Devanagari video has been generated or evaluated. "
            "Multilingual results are future work.\n\n"
            "7. **No real model comparison.** The fine-tuning comparison table "
            "([docs/finetuning_results.md](docs/finetuning_results.md)) has base scores "
            "only; fine-tuned checkpoint results are pending a successful GPU run.\n"
        )

        f.write("\n---\n\n*Report generated by `scripts/make_report.py`. "
                "Do not interpret these scores as model quality estimates.*\n")

    # JSON summary
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return gif_lines


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate benchmark report from results.json."
    )
    parser.add_argument(
        "--results",
        default=None,
        help="Explicit path to results.json. Auto-discovered if omitted.",
    )
    parser.add_argument(
        "--results-dir",
        default="outputs/reports",
        help="Directory to search for results.json files.",
    )
    parser.add_argument(
        "--output-md",
        default="outputs/reports/report.md",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/reports/report_summary.json",
    )
    parser.add_argument(
        "--frames-dir",
        default="outputs/frames",
    )
    parser.add_argument(
        "--ocr-dir",
        default="outputs/ocr",
    )
    parser.add_argument(
        "--gif-dir",
        default="outputs/gifs",
    )
    parser.add_argument(
        "--gifs",
        action="store_true",
        help="Export GIFs (requires Pillow).",
    )
    parser.add_argument(
        "--prompt-files",
        nargs="+",
        default=["data/prompts/maths.json", "data/prompts/english.json", "data/prompts/physics.json"],
    )
    args = parser.parse_args()

    # Load prompt metadata for difficulty/expected_text lookup
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    try:
        from eduboard_bench.prompts import load_prompt_files
        ds = load_prompt_files(args.prompt_files)
        prompts = {
            r.id: {"difficulty": r.difficulty, "expected_text": r.expected_text}
            for r in ds.records
        }
    except Exception:
        prompts = {}

    # Discover results files
    if args.results:
        result_paths = [Path(args.results)]
    else:
        result_paths = sorted(Path(args.results_dir).glob("**/results.json"))
        # Also check direct location
        direct = Path(args.results_dir) / "results.json"
        if direct.exists() and direct not in result_paths:
            result_paths.insert(0, direct)

    if not result_paths:
        print("No results.json found. Run evaluate_videos.py first.", file=sys.stderr)
        sys.exit(1)

    all_results = load_all_results(result_paths)
    print(f"Loaded results for {len(all_results)} model(s): {list(all_results.keys())}")

    gif_lines = build_report(
        all_results=all_results,
        output_md=Path(args.output_md),
        output_json=Path(args.output_json),
        prompts=prompts,
        frames_dir=Path(args.frames_dir),
        ocr_dir=Path(args.ocr_dir),
        gif_dir=Path(args.gif_dir),
        make_gifs=args.gifs,
    )

    print(f"Report: {args.output_md}")
    print(f"JSON:   {args.output_json}")
    if args.gifs:
        print(f"GIFs:   {args.gif_dir}")


if __name__ == "__main__":
    main()
