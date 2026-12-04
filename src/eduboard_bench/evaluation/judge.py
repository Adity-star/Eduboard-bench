import json
import os
from abc import ABC, abstractmethod
from typing import Any
from pydantic import BaseModel


class JudgeResult(BaseModel):
    instruction_following_score: float
    stroke_order_score: float
    completed_steps: list[str]
    missing_steps: list[str]
    observed_draw_order: list[str]
    order_issues: list[str]
    explanation: str


from pydantic import BaseModel, Field


class BaseJudge(ABC):
    """Interface for LLM-based lesson evaluators."""

    @abstractmethod
    def evaluate(
        self,
        prompt: str,
        expected_steps: list[str],
        expected_draw_order: list[str],
        recognized_frame_text: list[str],
    ) -> JudgeResult:
        """Evaluate one generated lesson video."""


class DummyJudge(BaseJudge):
    """Offline heuristic judge for pipeline testing.

    It does not use an LLM. It gives a neutral score so the evaluation
    pipeline can run without API keys.
    """

    def evaluate(
        self,
        prompt: str,
        expected_steps: list[str],
        expected_draw_order: list[str],
        recognized_frame_text: list[str],
    ) -> JudgeResult:
        combined_text = " ".join(recognized_frame_text).lower()

        completed_steps = [
            step
            for step in expected_steps
            if any(
                word.lower() in combined_text
                for word in step.split()
                if len(word) > 3
            )
        ]

        missing_steps = [
            step for step in expected_steps if step not in completed_steps
        ]

        observed_draw_order = expected_draw_order[:]
        order_issues = []

        instruction_score = (
            len(completed_steps) / len(expected_steps) * 100
            if expected_steps
            else 100.0
        )

        # Stroke order: check first-appearance order heuristically
        if expected_draw_order:
            combined = " ".join(recognized_frame_text)
            first_seen = []
            for item in expected_draw_order:
                for idx, frame_text in enumerate(recognized_frame_text):
                    if any(w.lower() in frame_text.lower()
                           for w in item.split() if len(w) > 3):
                        first_seen.append(idx)
                        break
                else:
                    first_seen.append(None)

            appeared = [i for i in first_seen if i is not None]
            if len(appeared) >= 2:
                in_order = sum(
                    1 for a, b in zip(appeared, appeared[1:]) if a <= b
                )
                stroke_score = (in_order / (len(appeared) - 1)) * 100
            elif appeared:
                stroke_score = 100.0
            else:
                stroke_score = 0.0
        else:
            stroke_score = 100.0

        return JudgeResult(
            instruction_following_score=round(instruction_score, 2),
            stroke_order_score=round(stroke_score, 2),
            completed_steps=completed_steps,
            missing_steps=missing_steps,
            observed_draw_order=observed_draw_order,
            order_issues=order_issues,
            explanation=(
                "Dummy heuristic judge used for pipeline validation. "
                "It does not perform true semantic evaluation."
            ),
        )