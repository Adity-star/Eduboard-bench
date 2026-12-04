"""Temporal consistency of on-screen English text.

Score for one expected item, on a whiteboard, is the fraction of frames
from its first appearance through the end of the clip in which the item
is still present. Slides and animation are scored inside the item's own
visible span, because those formats are allowed to leave a frame.

An item that never appears scores 0. An empty expectation is not
applicable and is not treated as a perfect score. Matching uses token
boundaries, so a shorter expression cannot hide inside a longer one.
"""

from typing import Any

from ..utils.text import canonicalize, contains_span


def calculate_longest_consecutive_run(frame_indexes: list[int]) -> int:
    """Longest run of consecutive evaluated-frame indexes."""

    if not frame_indexes:
        return 0
    ordered = sorted(set(frame_indexes))
    longest = 1
    current = 1
    for previous, nxt in zip(ordered, ordered[1:]):
        if nxt == previous + 1:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def _item_persistence(
    appearances: list[int],
    frame_count: int,
    teaching_format: str,
) -> float:
    if frame_count <= 0 or not appearances:
        return 0.0
    first = appearances[0]
    if teaching_format == "whiteboard":
        last = frame_count - 1
    else:
        last = appearances[-1]
    span = last - first + 1
    if span <= 0:
        return 0.0
    present = set(appearances)
    return sum(1 for index in range(first, last + 1) if index in present) / span


def calculate_temporal_consistency(
    frame_results: list[dict[str, Any]],
    expected_text: list[str],
    minimum_consecutive_frames: int = 2,
    teaching_format: str = "whiteboard",
    stability_persistence_threshold: float = 0.9,
) -> dict[str, Any]:
    """Persistence of each expected string across evaluated frames.

    `overall_temporal_consistency` is None when there is no expected text.
    That case used to return 1.0, which inflated the benchmark.
    """

    if not expected_text:
        return {
            "overall_temporal_consistency": None,
            "status": "not_applicable",
            "stable_text_count": 0,
            "expected_text_count": 0,
            "text_items": [],
            "reason": "No expected on-screen text was annotated.",
        }

    if not frame_results:
        return {
            "overall_temporal_consistency": None,
            "status": "failed",
            "stable_text_count": 0,
            "expected_text_count": len(expected_text),
            "text_items": [],
            "reason": "No frames were available.",
        }

    normalized_frames = [
        canonicalize(str(frame.get("recognized_text", "")))
        for frame in frame_results
    ]
    stability_threshold = (
        1 if len(frame_results) < 2 else minimum_consecutive_frames
    )

    text_items: list[dict[str, Any]] = []
    scores: list[float] = []
    stable_count = 0

    for original in expected_text:
        appearances = [
            index
            for index, text in enumerate(normalized_frames)
            if contains_span(text, original)
        ]
        longest = calculate_longest_consecutive_run(appearances)
        persistence = _item_persistence(
            appearances,
            len(frame_results),
            teaching_format,
        )
        is_stable = bool(appearances) and longest >= stability_threshold and persistence >= stability_persistence_threshold
        if is_stable:
            stable_count += 1
        scores.append(persistence)
        text_items.append(
            {
                "expected_text": original,
                "normalized_text": canonicalize(original),
                "appearance_frame_indexes": appearances,
                "first_seen_frame": appearances[0] if appearances else None,
                "last_seen_frame": appearances[-1] if appearances else None,
                "longest_consecutive_run": longest,
                "persistence": round(persistence, 4),
                "is_stable": is_stable,
            }
        )

    overall = sum(scores) / len(scores)
    return {
        "overall_temporal_consistency": round(overall, 4),
        "status": "scored",
        "stable_text_count": stable_count,
        "expected_text_count": len(expected_text),
        "minimum_consecutive_frames": stability_threshold,
        "teaching_format": teaching_format,
        "stability_persistence_threshold": stability_persistence_threshold,
        "text_items": text_items,
    }
