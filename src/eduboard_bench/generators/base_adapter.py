"""
Base adapter interface for Hugging Face diffusers-based video generation models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class GenerationManifest:
    """
    Record of a single video generation attempt.
    Written as JSONL for resumable generation.
    """
    prompt_id: str
    model: str
    seed: int
    timestamp: str
    params: Dict[str, Any]
    video_path: str
    success: bool
    error: Optional[str] = None
    duration_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationManifest":
        return cls(**data)


class ModelAdapter(ABC):
    """
    Abstract base for video generation model adapters.
    
    Responsibilities:
    - Load model with memory-efficient settings (fp16/bf16, CPU offload)
    - Generate video from text prompt with deterministic seed
    - Save output to specified path
    - Handle errors gracefully without aborting the entire benchmark run
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: str = "fp16",
        enable_cpu_offload: bool = True,
        **kwargs
    ):
        """
        Initialize the model adapter.

        Args:
            model_id: Hugging Face model ID (e.g., "THUDM/CogVideoX-2b")
            device: torch device ("cuda" or "cpu")
            dtype: data type ("fp16", "bf16", "fp32")
            enable_cpu_offload: use CPU offload to reduce VRAM
            **kwargs: model-specific configuration
        """
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.enable_cpu_offload = enable_cpu_offload
        self.config = kwargs
        self.pipeline = None

    @abstractmethod
    def load_model(self) -> None:
        """Load the model and prepare the pipeline."""
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        output_path: Path,
        seed: int = 42,
        **generation_kwargs
    ) -> GenerationManifest:
        """
        Generate a video from a text prompt.

        Args:
            prompt: Text description of the video to generate
            output_path: Where to save the generated video
            seed: Random seed for reproducibility
            **generation_kwargs: Model-specific generation parameters

        Returns:
            GenerationManifest with success status and metadata
        """
        pass

    def cleanup(self) -> None:
        """Release GPU memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
            # Force garbage collection
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def should_skip(self, output_path: Path, manifest_path: Path) -> bool:
        """
        Check if generation should be skipped (for resumable runs).

        Args:
            output_path: Expected video file path
            manifest_path: Path to manifest JSONL file

        Returns:
            True if video exists and is recorded in manifest as successful
        """
        if not output_path.exists():
            return False

        # Check if this generation is in the manifest as successful
        if manifest_path.exists():
            with open(manifest_path, "r") as f:
                for line in f:
                    record = GenerationManifest.from_dict(json.loads(line))
                    if record.video_path == str(output_path) and record.success:
                        logger.info(f"Skipping {output_path} (already in manifest)")
                        return True

        return False

    def write_manifest(self, manifest: GenerationManifest, manifest_path: Path) -> None:
        """Append a generation record to the manifest JSONL."""
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a") as f:
            f.write(json.dumps(manifest.to_dict()) + "\n")
        logger.info(f"Wrote manifest entry: {manifest.prompt_id} -> {manifest.video_path}")
