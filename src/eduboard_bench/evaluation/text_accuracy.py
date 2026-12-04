"""Text and equation accuracy evaluation.

Measures token recall: fraction of expected text/equation items found
in any frame using sliding-window similarity matching.
"""

from statistics import mean
from typing import Any

from ..types import MetricResult, omitted, scored
from ..utils.text import best_similarity


def calculate_text_accuracy(
    frame_results: list[dict[str, Any]],
    expected_text: list[str],
    expected_equations: list[str] | None = None,
    similarity_threshold: float = 0.8,
) -> MetricResult:
    """Fraction of expected text/equation items found in any frame.

    Args:
        frame_results: List of frame dicts with a ``recognized_text`` key.
        expected_text: Items expected to appear on screen.
        expected_equations: Additional equation items (combined with
            ``expected_text`` before scoring).
        similarity_threshold: Minimum similarity for an item to count
            as found (default 0.8).

    Returns:
        A :class:`MetricResult` with ``status='scored'`` when at least
        one item exists, or ``status='not_applicable'`` / ``'failed'``
        otherwise.
    """

    all_items = list(expected_text) + list(expected_equations or [])

    if not all_items:
        return omitted(
            "text_accuracy",
            "not_applicable",
            "No expected text or equation items were provided.",
        )

    if not frame_results:
        return omitted(
            "text_accuracy",
            "failed",
            "No frame results were available for evaluation.",
        )

    frame_texts = [
        str(frame.get("recognized_text", "")) for frame in frame_results
    ]

    max_sims: list[float] = []
    items_detail: list[dict[str, Any]] = []

    for item in all_items:
        max_sim = max(
            best_similarity(frame_text, item) for frame_text in frame_texts
        )
        found = max_sim >= similarity_threshold
        max_sims.append(max_sim)
        items_detail.append(
            {
                "item": item,
                "max_similarity": round(max_sim, 4),
                "found": found,
            }
        )

    found_count = sum(1 for d in items_detail if d["found"])
    total_expected = len(all_items)
    token_recall = found_count / total_expected
    mean_max_sim = mean(max_sims)

    return scored(
        "text_accuracy",
        token_recall,
        token_recall=round(token_recall, 4),
        mean_max_similarity=round(mean_max_sim, 4),
        found_count=found_count,
        total_expected=total_expected,
        threshold=similarity_threshold,
        items=items_detail,
    )
