"""
Real model adapters for open video generation models.
"""

from .base_adapter import ModelAdapter, GenerationManifest
from .cogvideox_adapter import CogVideoXAdapter
from .ltx_video_adapter import LTXVideoAdapter

__all__ = [
    "ModelAdapter",
    "GenerationManifest",
    "CogVideoXAdapter",
    "LTXVideoAdapter",
]
