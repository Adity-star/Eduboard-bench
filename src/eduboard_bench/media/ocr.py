import json
from pathlib import Path
from typing import Union

import cv2
import pytesseract
from ..evaluation.temporal_consistency import calculate_temporal_consistency
from ..evaluation.text_accuracy import calculate_text_accuracy
from ..evaluation.instruction_following import calculate_instruction_following
from ..evaluation.stroke_order import calculate_stroke_order_score
from ..evaluation.mathematical_correctness import evaluate_mathematical_correctness
from ..evaluation.aggregate import aggregate_scores
from ..utils.text import normalize_text

from ..evaluation.registry import get_judge

PathLike = Union[str, Path]

# Windows users: update this path if needed.
_default_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if Path(_default_tesseract).exists():
    pytesseract.pytesseract.tesseract_cmd = _default_tesseract





def extract_text_from_frame(frame_path: PathLike) -> str:
    """Run OCR on one image frame."""

    frame = cv2.imread(str(frame_path))

    if frame is None:
        raise RuntimeError(f"Could not read image: {frame_path}")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improve OCR on clean whiteboard-style frames.
    _, thresholded = cv2.threshold(
        gray,
        180,
        255,
        cv2.THRESH_BINARY,
    )

    text = pytesseract.image_to_string(
        thresholded,
        lang="eng",
        config="--psm 6",
    )

    return normalize_text(text)


def evaluate_video_text(
    video_path: PathLike,
    expected_text: list[str],
    expected_steps: list[str],
    expected_draw_order: list[str],
    frames_directory: PathLike,
    ocr_output_path: PathLike,
    expected_equations: list[str] | None = None,
    draw_evidence: dict[str, list[str]] | None = None,
    prompt_text: str = "",
    teaching_format: str = "whiteboard",
    frame_interval: int = 6,
    judge_provider: str = "dummy",
    judge_model: str | None = None,
) -> dict:
    """Extract frames, OCR them, and run all benchmark metrics.

    Returns a dict containing per-metric MetricResult objects plus raw
    OCR data.  Also writes the full result to *ocr_output_path* as JSON.
    """

    from .frames import extract_frames

    video_path = Path(video_path)
    frames_directory = Path(frames_directory)
    ocr_output_path = Path(ocr_output_path)
    expected_equations = expected_equations or []
    draw_evidence = draw_evidence or {}

    frame_paths = extract_frames(
        video_path=video_path,
        output_directory=frames_directory,
        frame_interval=frame_interval,
    )

    # ------------------------------------------------------------------ #
    # OCR every extracted frame
    # ------------------------------------------------------------------ #
    frame_results: list[dict] = []

    for frame_path in frame_paths:
        recognized_text = extract_text_from_frame(frame_path)
        frame_results.append(
            {
                "frame": frame_path.name,
                "recognized_text": recognized_text,
            }
        )

    recognized_frame_text = [f["recognized_text"] for f in frame_results]

    # ------------------------------------------------------------------ #
    # Run all five metrics
    # ------------------------------------------------------------------ #
    text_acc = calculate_text_accuracy(
        frame_results=frame_results,
        expected_text=expected_text,
        expected_equations=expected_equations,
    )

    temporal = calculate_temporal_consistency(
        frame_results=frame_results,
        expected_text=expected_text,
        teaching_format=teaching_format,
    )

    instr = calculate_instruction_following(
        expected_steps=expected_steps,
        recognized_frame_text=recognized_frame_text,
    )

    stroke = calculate_stroke_order_score(
        expected_draw_order=expected_draw_order,
        recognized_frame_text=recognized_frame_text,
        draw_evidence={k: " ".join(v) for k, v in draw_evidence.items()},
        teaching_format=teaching_format,
    )

    math_corr = evaluate_mathematical_correctness(
        frame_results=frame_results,
        expected_equations=expected_equations,
        expected_steps=expected_steps,
    )

    aggregate = aggregate_scores([text_acc, instr, stroke, math_corr])

    # ------------------------------------------------------------------ #
    # LLM judge (instruction-following + stroke order semantic check)
    # ------------------------------------------------------------------ #
    judge_kwargs = {}
    if judge_model:
        judge_kwargs["model"] = judge_model

    judge = get_judge(judge_provider, **judge_kwargs)
    judge_result = judge.evaluate(
        prompt=prompt_text or str(video_path.stem),
        expected_steps=expected_steps,
        expected_draw_order=expected_draw_order,
        recognized_frame_text=recognized_frame_text,
    )

    # ------------------------------------------------------------------ #
    # Build result dict
    # ------------------------------------------------------------------ #
    # Temporal consistency returns a plain dict (not MetricResult)
    temporal_score = temporal.get("overall_temporal_consistency")

    result = {
        "video_path": str(video_path),
        "frames_evaluated": len(frame_results),
        # Metric scores (all in [0, 1] or None when not applicable)
        "text_accuracy": text_acc.score,
        "temporal_consistency": temporal_score,
        "instruction_following": instr.score,
        "stroke_order": stroke.score,
        "mathematical_correctness": math_corr.score,
        "aggregate_score": aggregate.weighted_score,
        # Metric detail objects for downstream inspection
        "text_accuracy_detail": text_acc.model_dump(),
        "temporal_consistency_detail": temporal,
        "instruction_following_detail": instr.model_dump(),
        "stroke_order_detail": stroke.model_dump(),
        "mathematical_correctness_detail": math_corr.model_dump(),
        "aggregate_detail": aggregate.model_dump(),
        # Judge output
        "judge": judge_result.model_dump(),
        # Raw OCR (kept for debugging)
        "frame_results": frame_results,
        # Legacy fields kept for backwards compat with evaluate_videos.py
        "expected_text_count": len(expected_text) + len(expected_equations),
        "matched_text_count": text_acc.details.get("found_count", 0),
        "text_rendering_accuracy": text_acc.score or 0.0,
    }

    ocr_output_path.parent.mkdir(parents=True, exist_ok=True)
    with ocr_output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    return result