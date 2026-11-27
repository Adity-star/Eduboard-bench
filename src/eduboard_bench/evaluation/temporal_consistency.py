from pathlib import Path
from typing import Any

from ..utils.text import normalize_text


def calculate_temporal_consistency(
    frame_results: list[dict[str, Any]],
    expected_text: list[str],
    minimum_consecutive_frames: int = 2,
) -> dict[str, Any]:
    """Calculate temporal consistency for expected on-screen text.

    Args:
        frame_results: OCR results for each evaluated frame.
        expected_text: Text items that should appear in the video.
        minimum_consecutive_frames: How many consecutive evaluated frames
            an expected item must remain present in to count as stable.

    Returns:
        A dictionary containing per-item stability and overall score.
    """

    if not expected_text:
        return {
            "overall_temporal_consistency": 1.0,
            "stable_text_count": 0,
            "expected_text_count": 0,
            "text_items": [],
        }

    normalized_expected = [
        normalize_text(item) for item in expected_text
    ]

    # Build a lookup: expected text -> list of frame indexes where it matched.
    match_frames: dict[str, list[int]] = {
        expected: [] for expected in normalized_expected
    }

    for frame_index, frame_result in enumerate(frame_results):
        recognized_text = frame_result.get("recognized_text", "")

        for expected in normalized_expected:
            if expected and expected in recognized_text:
                match_frames[expected].append(frame_index)

    text_items: list[dict[str, Any]] = []
    stable_text_count = 0

    for original, normalized in zip(expected_text, normalized_expected):
        appearances = match_frames[normalized]

        longest_run = calculate_longest_consecutive_run(appearances)
        is_stable = longest_run >= minimum_consecutive_frames

        if is_stable:
            stable_text_count += 1

        text_items.append(
            {
                "expected_text": original,
                "normalized_text": normalized,
                "appearance_frame_indexes": appearances,
                "first_seen_frame": appearances[0] if appearances else None,
                "last_seen_frame": appearances[-1] if appearances else None,
                "longest_consecutive_run": longest_run,
                "is_stable": is_stable,
            }
        )

    overall_score = stable_text_count / len(expected_text)

    return {
        "overall_temporal_consistency": round(overall_score, 4),
        "stable_text_count": stable_text_count,
        "expected_text_count": len(expected_text),
        "minimum_consecutive_frames": minimum_consecutive_frames,
        "text_items": text_items,
    }


def calculate_longest_consecutive_run(frame_indexes: list[int]) -> int:
    """Find the longest run of consecutive evaluated-frame indexes."""

    if not frame_indexes:
        return 0

    sorted_indexes = sorted(set(frame_indexes))

    longest_run = 1
    current_run = 1

    for previous, current in zip(sorted_indexes, sorted_indexes[1:]):
        if current == previous + 1:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 1

    return longest_run