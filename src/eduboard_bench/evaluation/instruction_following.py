"""Instruction-following evaluation.

Measures the fraction of expected teaching steps that are evidenced in
any frame of the recognized text.
"""

from statistics import mean
from typing import Any

from ..types import MetricResult, omitted, scored
from ..utils.text import best_similarity


def calculate_instruction_following(
    expected_steps: list[str],
    recognized_frame_text: list[str],
    step_anchors: list[str] | None = None,
    step_threshold: float = 0.75,
) -> MetricResult:
    """Fraction of expected teaching steps found in any frame.

    Args:
        expected_steps: Ordered list of teaching steps expected to be
            evidenced in the video.
        recognized_frame_text: One OCR text string per frame.
        step_anchors: Optional list of anchor phrases that must also be
            present; when provided the final score is multiplied by the
            fraction of anchors found.
        step_threshold: Minimum similarity for a step to count as found
            (default 0.75).

    Returns:
        A :class:`MetricResult` scored in [0, 1].
    """

    if not expected_steps:
        return omitted(
            "instruction_following",
            "not_applicable",
            "No expected teaching steps were provided.",
        )

    if not recognized_frame_text:
        return omitted(
            "instruction_following",
            "failed",
            "No recognized frame text was available.",
        )

    completed_steps: list[str] = []
    missing_steps: list[str] = []
    step_details: list[dict[str, Any]] = []

    for step in expected_steps:
        max_sim = max(
            best_similarity(frame_text, step)
            for frame_text in recognized_frame_text
        )
        found = max_sim >= step_threshold
        if found:
            completed_steps.append(step)
        else:
            missing_steps.append(step)
        step_details.append(
            {
                "step": step,
                "max_similarity": round(max_sim, 4),
                "found": found,
            }
        )

    step_score = len(completed_steps) / len(expected_steps)

    anchor_multiplier: float | None = None
    anchor_scores: list[dict[str, Any]] = []

    if step_anchors:
        found_anchors = 0
        for anchor in step_anchors:
            max_sim = max(
                best_similarity(frame_text, anchor)
                for frame_text in recognized_frame_text
            )
            found = max_sim >= step_threshold
            if found:
                found_anchors += 1
            anchor_scores.append(
                {
                    "anchor": anchor,
                    "max_similarity": round(max_sim, 4),
                    "found": found,
                }
            )
        anchor_multiplier = found_anchors / len(step_anchors)
        final = step_score * anchor_multiplier
    else:
        final = step_score

    return scored(
        "instruction_following",
        final,
        step_score=round(step_score, 4),
        anchor_multiplier=anchor_multiplier,
        completed_steps=completed_steps,
        missing_steps=missing_steps,
        step_details=step_details,
        anchor_scores=anchor_scores,
    )
