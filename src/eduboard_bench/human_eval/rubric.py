"""Machine-readable scoring rubric for human evaluation.

The :data:`RUBRIC` dict maps each dimension name to its scoring
instructions. The same information appears in a teacher-facing format
in ``data/human_eval/rubric.md``.
"""

RUBRIC: dict[str, str] = {
    "accuracy_score": (
        "Rate the factual and mathematical accuracy of the content on the board. "
        "1 = Multiple critical errors (wrong equations, wrong answers, incorrect facts). "
        "2 = Several errors that would mislead students. "
        "3 = Minor errors that do not affect the core teaching point. "
        "4 = Essentially accurate with only negligible mistakes. "
        "5 = Completely accurate: all equations, facts, and answers are correct."
    ),
    "clarity_score": (
        "Rate how easy it is to read and understand the board content visually. "
        "1 = Text is illegible, overlapping, or missing; diagrams are unrecognisable. "
        "2 = Some key content is hard to read or understand. "
        "3 = Content is generally readable with occasional unclear sections. "
        "4 = Content is clear and well-laid-out with minor issues. "
        "5 = Perfectly legible, well-spaced, labelled, and visually organised."
    ),
    "teaching_quality_score": (
        "Rate how effective the video would be for student learning. "
        "1 = Explanation is confusing, missing, or pedagogically harmful. "
        "2 = Partial explanation; students would likely be confused. "
        "3 = Adequate explanation; covers the topic at the minimum level. "
        "4 = Good explanation with appropriate examples and language for the grade level. "
        "5 = Excellent, engaging explanation that actively aids comprehension."
    ),
    "logical_progression_score": (
        "Rate whether the video follows a coherent, logical teaching sequence. "
        "1 = Steps appear in a random or backwards order; concepts introduced before prerequisites. "
        "2 = Mostly out-of-order; some logical structure evident but hard to follow. "
        "3 = Mostly logical with one or two steps in the wrong place. "
        "4 = Clear logical flow with one minor ordering issue. "
        "5 = Perfect pedagogical sequence: prerequisites before consequences, "
        "general before specific, every step builds on the previous one."
    ),
    "completeness_score": (
        "Rate whether the video covers everything required by the teaching prompt. "
        "1 = Less than half of the required content is present. "
        "2 = Some key elements are missing. "
        "3 = Most elements present, but one important piece is missing or skipped. "
        "4 = Nearly complete; only a minor detail is absent. "
        "5 = Fully complete: all expected steps, diagrams, and explanations are present."
    ),
}

DIMENSION_NAMES: list[str] = list(RUBRIC.keys())
