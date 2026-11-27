import json
import re
from pathlib import Path
from typing import Union

import cv2
import pytesseract
from ..evaluation.temporal_consistency import calculate_temporal_consistency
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
    frame_interval: int = 6,
    judge_provider: str = "dummy",
    judge_model: str | None = None,
) -> dict:
    """Extract frames, OCR them, and calculate text-rendering accuracy."""

    from .frames import extract_frames

    video_path = Path(video_path)
    frames_directory = Path(frames_directory)
    ocr_output_path = Path(ocr_output_path)

    frame_paths = extract_frames(
        video_path=video_path,
        output_directory=frames_directory,
        frame_interval=frame_interval,
    )

    frame_results: list[dict] = []
    expected_normalized = [normalize_text(item) for item in expected_text]

    for frame_path in frame_paths:
        recognized_text = extract_text_from_frame(frame_path)

        matched_expected = []

        for expected in expected_normalized:
            matched = expected in recognized_text
            matched_expected.append(
                {
                    "expected": expected,
                    "matched": matched,
                }
            )

        frame_results.append(
            {
                "frame": frame_path.name,
                "recognized_text": recognized_text,
                "matches": matched_expected,
            }
        )

    temporal_result = calculate_temporal_consistency(
        frame_results,
        expected_text,
    )

    recognized_frame_text = [
    frame_result.get("recognized_text", "")
    for frame_result in frame_results
    ]

    judge_kwargs = {}

    if judge_model:
        judge_kwargs["model"] = judge_model

    judge = get_judge(judge_provider, **judge_kwargs)

    judge_result = judge.evaluate(
        prompt=str(video_path.parent.name),
        expected_steps=expected_steps,
        expected_draw_order=expected_draw_order,
        recognized_frame_text=recognized_frame_text,
    )

    total_expected = len(expected_normalized)
    matched_expected_count = 0

    for expected in expected_normalized:
        found_in_any_frame = any(
            item["matched"]
            for frame_result in frame_results
            for item in frame_result["matches"]
            if item["expected"] == expected
        )

        if found_in_any_frame:
            matched_expected_count += 1

    accuracy = (
        matched_expected_count / total_expected
        if total_expected > 0
        else 1.0
    )

    result = {
        "video_path": str(video_path),
        "frames_evaluated": len(frame_results),
        "expected_text_count": total_expected,
        "matched_text_count": matched_expected_count,
        "text_rendering_accuracy": round(accuracy, 4),
        "temporal_consistency": temporal_result,
        "missing_expected_text": [
            original
            for original, normalized in zip(expected_text, expected_normalized)
            if normalized not in {
                item["expected"]
                for frame_result in frame_results
                for item in frame_result["matches"]
                if item["matched"]
            }
        ],
        "frame_results": frame_results,
        "judge": judge_result.model_dump(),
    }
    ocr_output_path.parent.mkdir(parents=True, exist_ok=True)

    with ocr_output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    return result