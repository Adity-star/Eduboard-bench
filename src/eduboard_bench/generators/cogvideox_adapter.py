"""
CogVideoX-2B adapter using Hugging Face diffusers pipeline.

Memory requirements:
- CogVideoX-2B: ~12GB VRAM with fp16 inference
- Apache 2.0 license

References:
- Model card: https://huggingface.co/THUDM/CogVideoX-2b
- Diffusers docs: https://huggingface.co/docs/diffusers/api/pipelines/cogvideox
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import logging
import time
import torch

from .base_adapter import ModelAdapter, GenerationManifest

logger = logging.getLogger(__name__)


class CogVideoXAdapter(ModelAdapter):
    """
    Adapter for CogVideoX-2B via diffusers.CogVideoXPipeline.
    """

    def __init__(
        self,
        model_id: str = "THUDM/CogVideoX-2b",
        device: str = "cuda",
        dtype: str = "fp16",
        enable_cpu_offload: bool = True,
        num_frames: int = 49,  # CogVideoX default
        height: int = 480,
        width: int = 720,
        num_inference_steps: int = 50,
        guidance_scale: float = 6.0,
        fps: int = 8,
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
        """Load CogVideoX pipeline with memory-efficient settings."""
        try:
            from diffusers import CogVideoXPipeline
            import torch

            logger.info(f"Loading CogVideoX from {self.model_id}")

            # Map dtype string to torch dtype
            torch_dtype = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "fp32": torch.float32,
            }[self.dtype]

            # Load pipeline
            self.pipeline = CogVideoXPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype,
            )

            # Enable memory optimizations
            if self.enable_cpu_offload and self.device == "cuda":
                logger.info("Enabling CPU offload for CogVideoX")
                self.pipeline.enable_model_cpu_offload()
            else:
                self.pipeline = self.pipeline.to(self.device)

            # Enable VAE tiling to reduce VRAM usage
            self.pipeline.vae.enable_tiling()

            # Enable sliced attention if available
            if hasattr(self.pipeline, "enable_attention_slicing"):
                self.pipeline.enable_attention_slicing()

            # Load LoRA weights if set
            lora_weights = getattr(self, "_lora_weights", None)
            if lora_weights:
                logger.info(f"Loading LoRA weights from {lora_weights}")
                try:
                    from peft import PeftModel
                    self.pipeline.transformer = PeftModel.from_pretrained(
                        self.pipeline.transformer,
                        lora_weights,
                    )
                    logger.info("LoRA weights loaded successfully")
                except Exception as e:
                    logger.error(f"Failed to load LoRA weights: {e}")
                    raise

            logger.info("CogVideoX pipeline loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load CogVideoX: {e}")
            raise

    def generate(
        self,
        prompt: str,
        output_path: Path,
        seed: int = 42,
        **generation_kwargs
    ) -> GenerationManifest:
        """
        Generate a video using CogVideoX.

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
            
            # CogVideoX outputs frames as a list of PIL images
            # We need to export them to video
            from diffusers.utils import export_to_video
            export_to_video(
                output.frames[0],  # First sample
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
