"""
LTX-Video 2B adapter using Hugging Face diffusers pipeline.

Memory requirements:
- LTX-Video 2B 0.9.8-distilled: ~10GB VRAM with fp16 inference
- Custom license: free for entities with <$10M annual revenue

References:
- Model card: https://huggingface.co/Lightricks/LTX-Video
- Diffusers docs: https://huggingface.co/docs/diffusers/api/pipelines/ltx_video
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import logging
import time
import torch

from .base_adapter import ModelAdapter, GenerationManifest

logger = logging.getLogger(__name__)


class LTXVideoAdapter(ModelAdapter):
    """
    Adapter for LTX-Video 2B 0.9.8-distilled via diffusers.LTXPipeline.
    """

    def __init__(
        self,
        model_id: str = "Lightricks/LTX-Video",
        device: str = "cuda",
        dtype: str = "bf16",  # LTX-Video recommends bfloat16
        enable_cpu_offload: bool = True,
        num_frames: int = 121,  # LTX default: 121 frames (8n+1 format)
        height: int = 512,
        width: int = 768,
        num_inference_steps: int = 20,  # Distilled version needs fewer steps
        guidance_scale: float = 3.0,
        fps: int = 24,
        **kwargs
    ):
        super().__init__(
            model_id=model_id,
            device=device,
            dtype=dtype,
            enable_cpu_offload=enable_cpu_offload,
            **kwargs
        )
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.fps = fps

    def load_model(self) -> None:
        """Load LTX-Video pipeline with memory-efficient settings."""
        try:
            from diffusers import LTXPipeline, LTXImageToVideoPipeline
            import torch

            logger.info(f"Loading LTX-Video from {self.model_id}")

            # Map dtype string to torch dtype
            torch_dtype = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "fp32": torch.float32,
            }[self.dtype]

            # Load text-to-video pipeline
            # LTX-Video uses subfolder for different model variants
            self.pipeline = LTXPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
            )

            # Enable memory optimizations
            if self.enable_cpu_offload and self.device == "cuda":
                logger.info("Enabling CPU offload for LTX-Video")
                self.pipeline.enable_model_cpu_offload()
            else:
                self.pipeline = self.pipeline.to(self.device)

            # Enable VAE tiling to reduce VRAM usage
            if hasattr(self.pipeline, "vae") and hasattr(self.pipeline.vae, "enable_tiling"):
                self.pipeline.vae.enable_tiling()

            # Enable sliced attention if available
            if hasattr(self.pipeline, "enable_attention_slicing"):
                self.pipeline.enable_attention_slicing()

            logger.info("LTX-Video pipeline loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load LTX-Video: {e}")
            raise

    def generate(
        self,
        prompt: str,
        output_path: Path,
        seed: int = 42,
        **generation_kwargs
    ) -> GenerationManifest:
        """
        Generate a video using LTX-Video.

        Args:
            prompt: Educational whiteboard video prompt
            output_path: Where to save .mp4 file
            seed: Random seed for reproducibility
            **generation_kwargs: Override default generation params

        Returns:
            GenerationManifest with generation metadata
        """
        start_time = time.time()
        timestamp = datetime.now(timezone.utc).isoformat()

        # Merge kwargs with defaults
        gen_params = {
            "num_frames": self.num_frames,
            "height": self.height,
            "width": self.width,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
        }
        gen_params.update(generation_kwargs)

        try:
            if self.pipeline is None:
                self.load_model()

            logger.info(f"Generating video for prompt: {prompt[:100]}...")
            logger.info(f"Parameters: {gen_params}")

            # Set seed for reproducibility
            generator = torch.Generator(device=self.device).manual_seed(seed)

            # Generate video frames
            output = self.pipeline(
                prompt=prompt,
                generator=generator,
                **gen_params
            )

            # Export to video file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # LTX-Video outputs frames as a tensor or list
            # Use diffusers export utility
            from diffusers.utils import export_to_video
            
            # Handle different output formats
            if hasattr(output, 'frames'):
                frames = output.frames[0]  # First sample
            elif hasattr(output, 'videos'):
                frames = output.videos[0]
            else:
                frames = output[0]
            
            export_to_video(
                frames,
                str(output_path),
                fps=self.fps
            )

            duration = time.time() - start_time
            logger.info(f"Video generated successfully in {duration:.2f}s: {output_path}")

            return GenerationManifest(
                prompt_id="",  # To be filled by caller
                model=self.model_id,
                seed=seed,
                timestamp=timestamp,
                params=gen_params,
                video_path=str(output_path),
                success=True,
                error=None,
                duration_seconds=duration,
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Generation failed after {duration:.2f}s: {e}")

            return GenerationManifest(
                prompt_id="",
                model=self.model_id,
                seed=seed,
                timestamp=timestamp,
                params=gen_params,
                video_path=str(output_path),
                success=False,
                error=str(e),
                duration_seconds=duration,
            )
