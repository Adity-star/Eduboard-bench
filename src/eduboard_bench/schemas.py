"""Prompt schema for the English-only Version 1.0 benchmark.

Ground truth lives on `PromptRecord`. Generators receive `GenerationRequest`,
which has no answer fields. Non-English records are rejected so multilingual
evaluation cannot silently enter the v1 score. The `language` field remains
explicit so a later version can extend the literal without renaming columns.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

EvaluationFocus = Literal[
    "text_rendering",
    "temporal_consistency",
    "stroke_order",
    "instruction_following",
    "subject_correctness",
    "text_equation_accuracy",
    "pedagogical_clarity",
    "diagram_correctness",
    "teaching_sequence",
    "narration_quality",
    "visual_readability",
    "accessibility",
]

Level = Literal["primary", "middle", "secondary", "undergraduate"]
TeachingFormat = Literal["whiteboard", "animation", "slides", "virtual_teacher"]
Difficulty = Literal["foundational", "easy", "intermediate", "advanced"]
LessonLength = Literal["short", "long"]
TaskType = Literal["conceptual", "step_by_step", "diagram_heavy"]
SplitName = Literal["dev", "validation", "test"]
TrackName = Literal["v1", "extension"]

V1_SUBJECTS = frozenset({"mathematics", "physics", "english"})
EXTENSION_SUBJECTS = frozenset({"chemistry", "biology", "computer_science"})
KNOWN_SUBJECTS = V1_SUBJECTS | EXTENSION_SUBJECTS


def infer_level(grade: str) -> Level:
    """Map a grade label onto one of the four v1 educational levels."""

    normalized = grade.strip().lower().replace("-", "_").replace(" ", "_")
    aliases: dict[str, Level] = {
        "primary": "primary",
        "middle": "middle",
        "secondary": "secondary",
        "undergraduate": "undergraduate",
        "ug": "undergraduate",
        "university": "undergraduate",
        "college": "undergraduate",
    }
    if normalized in aliases:
        return aliases[normalized]
    match = re.search(r"(\d+)", normalized)
    if match:
        number = int(match.group(1))
        if 1 <= number <= 5:
            return "primary"
        if 6 <= number <= 8:
            return "middle"
        if 9 <= number <= 12:
            return "secondary"
    raise ValueError(f"Cannot map grade {grade!r} to a v1 educational level")


class EvidenceItem(BaseModel):
    id: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)


class ExpectedDiagram(BaseModel):
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    required_labels: list[str] = Field(default_factory=list)
    relations: list[str] = Field(default_factory=list)


class GrammarTarget(BaseModel):
    lemma: str = Field(min_length=1)
    expected_form: str = Field(min_length=1)


class GenerationRequest(BaseModel):
    """What a video model is allowed to see.

    This object intentionally has no expected-answer fields.
    """

    id: str
    prompt: str
    subject: str
    grade: str
    level: Level
    teaching_format: TeachingFormat
    duration_seconds: int
    language: Literal["en"] = "en"
    difficulty: Difficulty = "intermediate"
    lesson_length: LessonLength = "short"
    task_type: TaskType = "conceptual"


class PromptRecord(BaseModel):
    id: str = Field(min_length=3)
    subject: str
    grade: str
    prompt: str = Field(min_length=25)
    language: Literal["en"] = "en"
    teaching_format: TeachingFormat = "whiteboard"
    level: Level | None = None
    difficulty: Difficulty = "intermediate"
    lesson_length: LessonLength = "short"
    task_type: TaskType = "conceptual"
    split: SplitName = "dev"
    track: TrackName = "v1"
    has_audio: bool = False
    duration_seconds: int = Field(default=20, ge=5, le=120)
    evaluation_focus: list[EvaluationFocus] = Field(default_factory=list)
    failure_mode_tags: list[str] = Field(default_factory=list)
    expected_text: list[str] = Field(default_factory=list)
    expected_steps: list[str] = Field(default_factory=list)
    expected_draw_order: list[str] = Field(default_factory=list)
    expected_equations: list[str] = Field(default_factory=list)
    expected_claims: list[str] = Field(default_factory=list)
    expected_reactions: list[str] = Field(default_factory=list)
    expected_code: list[str] = Field(default_factory=list)
    expected_diagrams: list[ExpectedDiagram] = Field(default_factory=list)
    required_elements: list[EvidenceItem] = Field(default_factory=list)
    step_anchors: list[str] = Field(default_factory=list)
    draw_evidence: dict[str, list[str]] = Field(default_factory=dict)
    grammar_targets: list[GrammarTarget] = Field(default_factory=list)
    expected_narration: str | None = None
    expected_captions: list[str] = Field(default_factory=list)
    final_answer: str | None = None

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not value.replace("_", "").isalnum():
            raise ValueError("id must contain letters, numbers and underscore")
        return value.lower()

    @field_validator(
        "expected_text",
        "expected_steps",
        "expected_draw_order",
        "evaluation_focus",
        "expected_equations",
        "expected_claims",
        "step_anchors",
    )
    @classmethod
    def remove_duplicates(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    @field_validator("subject")
    @classmethod
    def normalize_subject(cls, value: str) -> str:
        return value.strip().lower().replace(" ", "_")

    @model_validator(mode="after")
    def fill_and_check(self) -> "PromptRecord":
        if self.language != "en":
            raise ValueError(
                "EduBoard-Bench 1.0 evaluates English only. "
                "Multilingual items are reserved for a later version."
            )
        if self.level is None:
            self.level = infer_level(self.grade)
        if self.subject not in KNOWN_SUBJECTS:
            known = ", ".join(sorted(KNOWN_SUBJECTS))
            raise ValueError(f"Unknown subject {self.subject!r}. Known: {known}")
        if self.track == "v1" and self.subject not in V1_SUBJECTS:
            raise ValueError(
                f"{self.subject} is an extension subject and cannot use track='v1'. "
                "Version 1.0 scores mathematics, physics, and English only."
            )
        if self.draw_evidence:
            missing = [
                name
                for name in self.expected_draw_order
                if name not in self.draw_evidence
            ]
            if missing:
                raise ValueError(
                    f"draw_evidence is missing keys for {missing}"
                )
        return self

    def generation_request(self) -> GenerationRequest:
        """Return the model-facing prompt with ground truth removed."""

        assert self.level is not None
        return GenerationRequest(
            id=self.id,
            prompt=self.prompt,
            subject=self.subject,
            grade=self.grade,
            level=self.level,
            teaching_format=self.teaching_format,
            duration_seconds=self.duration_seconds,
            language=self.language,
            difficulty=self.difficulty,
            lesson_length=self.lesson_length,
            task_type=self.task_type,
        )


class PromptDataset(BaseModel):
    records: list[PromptRecord]

    @property
    def ids(self) -> list[str]:
        return [record.id for record in self.records]

    def validate_unique_ids(self) -> None:
        if len(self.ids) != len(set(self.ids)):
            raise ValueError("Prompt IDs must be unique")

    def by_split(self, split: str) -> list[PromptRecord]:
        return [record for record in self.records if record.split == split]
