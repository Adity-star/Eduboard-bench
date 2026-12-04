"""Evaluation modules for EduBoard-Bench."""

from .aggregate import AggregateScore, aggregate_scores
from .instruction_following import calculate_instruction_following
from .stroke_order import calculate_stroke_order_score
from .temporal_consistency import calculate_temporal_consistency
from .text_accuracy import calculate_text_accuracy

__all__ = [
    "AggregateScore",
    "aggregate_scores",
    "calculate_instruction_following",
    "calculate_stroke_order_score",
    "calculate_temporal_consistency",
    "calculate_text_accuracy",
]
