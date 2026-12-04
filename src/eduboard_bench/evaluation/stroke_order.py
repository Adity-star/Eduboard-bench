"""Stroke-order / drawing-sequence evaluation.

Measures whether items appear on-screen in the expected sequence by
computing the longest increasing subsequence (LIS) of first-appearance
frame indices.
"""

import bisect
from typing import Any

from ..types import MetricResult, omitted, scored
from ..utils.text import canonicalize, contains_span


def _lis(seq: list[int]) -> int:
    """Length of the longest increasing subsequence via patience sort."""

    tails: list[int] = []
    for value in seq:
        pos = bisect.bisect_left(tails, value)
        if pos == len(tails):
            tails.append(value)
        else:
            tails[pos] = value
    return len(tails)


def calculate_stroke_order_score(
    expected_draw_order: list[str],
    recognized_frame_text: list[str],
    draw_evidence: dict[str, str] | None = None,
    teaching_format: str = "whiteboard",
) -> MetricResult:
    """Score teaching-sequence adherence using first-appearance ordering.

    Args:
        expected_draw_order: Items expected to be drawn/written in order.
        recognized_frame_text: One OCR text string per frame, in
            chronological order.
        draw_evidence: Optional dict mapping item name → extra evidence
            string (e.g. a full transcript) to supplement frame search.
        teaching_format: Format hint (not currently altering scoring
            logic, reserved for future use).

    Returns:
        A :class:`MetricResult` scored in [0, 1] combining order and
        coverage.
    """

    if not expected_draw_order:
        return omitted(
            "stroke_order",
            "not_applicable",
            "No expected draw order was provided.",
        )

    draw_evidence = draw_evidence or {}

    first_appearances: list[int | None] = []

    for item in expected_draw_order:
        item_canon = canonicalize(item)
        first_idx: int | None = None

        for idx, frame_text in enumerate(recognized_frame_text):
            if contains_span(frame_text, item_canon):
                first_idx = idx
                break

        if first_idx is None and item in draw_evidence:
            evidence_text = draw_evidence[item]
            if contains_span(evidence_text, item_canon):
                # Assign a synthetic index past all real frames so it
                # counts as appeared but after any real-frame items.
                first_idx = len(recognized_frame_text)

        first_appearances.append(first_idx)

    appeared_idxs = [i for i in first_appearances if i is not None]
    appeared_count = len(appeared_idxs)
    total_items = len(expected_draw_order)

    coverage = appeared_count / total_items if total_items else 0.0

    if appeared_idxs:
        lis_len = _lis(appeared_idxs)
        order_score = lis_len / total_items
    else:
        order_score = 0.0

    final = 0.5 * order_score + 0.5 * coverage

    # Build human-readable order issue list
    observed_order: list[str] = [
        item
        for item, idx in zip(expected_draw_order, first_appearances)
        if idx is not None
    ]
    # Items that appear but not in a monotonically increasing sequence
    order_issues: list[str] = []
    prev_idx = -1
    for item, idx in zip(expected_draw_order, first_appearances):
        if idx is not None:
            if idx < prev_idx:
                order_issues.append(
                    f"'{item}' appeared at frame {idx} but previous item "
                    f"appeared at frame {prev_idx} (out of order)"
                )
            prev_idx = idx

    return scored(
        "stroke_order",
        final,
        order_score=round(order_score, 4),
        coverage_score=round(coverage, 4),
        observed_order=observed_order,
        order_issues=order_issues,
        appeared_count=appeared_count,
        total_items=total_items,
    )
