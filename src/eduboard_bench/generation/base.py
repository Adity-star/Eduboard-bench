from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union
from pydantic import BaseModel
from os import PathLike

from ..schemas import PromptRecord


class GenerationResult(BaseModel):
    video_path: Path
    model_name: str
    providers: str
    prompt_id: str
    duration_seconds:int
    success: bool
    error_message: str | None = None


class BaseVideoGenerator(ABC):
    """Common interface for all video-generation providers."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        prompt: PromptRecord,
        output_directory: PathLike,
    ) -> GenerationResult:
        """Generate one video for one benchmark prompt."""