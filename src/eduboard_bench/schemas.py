from typing import Literal
from pydantic import BaseModel, Field, field_validator

EvaluationFocus = Literal[
    "text_rendering",
    "temporal_consistency",
    "stroke_order",
    "instruction_following",
]


class PromptRecord(BaseModel):
    id: str = Field(min_length=3)
    subject : str 
    grade: str
    prompt: str = Field(min_length=25)
    expected_text: list[str] = Field(default_factory=list)
    expected_steps: list[str] = Field(default_factory=list)
    expected_draw_order: list[str] = Field(default_factory=list)
    duration_seconds: int = Field(default=20, ge=5, le=120)
    evaluation_focus: list[EvaluationFocus] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not value.replace("_","").isalnum():
            raise ValueError("id must contain letters, numbers and underscore")
        return value.lower()


    @field_validator("expected_text", "expected_steps", "expected_draw_order", "evaluation_focus")
    @classmethod
    def remove_duplicates(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))



class PromptDataset(BaseModel):
    records: list[PromptRecord]
    
    @property
    def ids(self) -> list[str]:
        return [record.id for record in self.records]

    def validate_unique_ids(self) -> None:
        if len(self.ids) != len(set(self.ids)):
            raise ValueError("Prompt IDs must be unique")
