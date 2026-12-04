"""Replicate-hosted video generation provider.

Requires the ``replicate`` Python package and a valid REPLICATE_API_TOKEN
environment variable (or token passed at construction time).

Install the optional dependency::

    pip install replicate>=0.25

Usage::

    from eduboard_bench.generation.providers.replicate import ReplicateVideoGenerator

    gen = ReplicateVideoGenerator(model="stability-ai/stable-video-diffusion")
    result = gen.generate(prompt_record, output_directory)
"""

import os
import time
from pathlib import Path
from typing import Union

from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord


class ReplicateVideoGenerator(BaseVideoGenerator):
    """Video generator using Replicate-hosted models.

    Attributes:
        provider_name: ``"replicate"``
        model_name: Replicate model identifier, e.g.
            ``"stability-ai/stable-video-diffusion"``.
    """

    provider_name = "replicate"
    model_name = "stability-ai/stable-video-diffusion"

    def __init__(
        self,
        model: str = "stability-ai/stable-video-diffusion",
        api_token: str | None = None,
        poll_interval: float = 5.0,
        timeout: float = 300.0,
    ) -> None:
        """
        Args:
            model: Replicate model slug (``owner/model`` or
                ``owner/model:version``).
            api_token: Replicate API token.  If ``None``, the token is read
                from the ``REPLICATE_API_TOKEN`` environment variable.
            poll_interval: Seconds between status polls (default 5).
            timeout: Maximum seconds to wait for a prediction (default 300).
        """

        self.model_name = model
        self.api_token = api_token or os.getenv("REPLICATE_API_TOKEN")
        self.poll_interval = poll_interval
        self.timeout = timeout

        if not self.api_token:
            raise ValueError(
                "REPLICATE_API_TOKEN is required to use ReplicateVideoGenerator. "
                "Set the environment variable or pass api_token= at construction."
            )

    def generate(
        self,
        prompt: PromptRecord,
        output_directory: Union[str, Path],
    ) -> GenerationResult:
        """Generate a video by running a Replicate prediction.

        The prediction is polled until it succeeds, fails, or times out.
        The first URL in the output is downloaded and saved as an MP4.

        Args:
            prompt: The benchmark prompt record.
            output_directory: Directory where the MP4 is saved.

        Returns:
            A :class:`~eduboard_bench.generation.base.GenerationResult`
            with ``success=True`` on a successful download.
        """

        try:
            import replicate  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "The 'replicate' package is required for ReplicateVideoGenerator. "
                "Install it with: pip install replicate>=0.25"
            ) from exc

        import urllib.request

        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"{prompt.id}.mp4"

        try:
            client = replicate.Client(api_token=self.api_token)

            prediction = client.predictions.create(
                model=self.model_name,
                input={
                    "prompt": prompt.prompt,
                    "duration": prompt.duration_seconds,
                },
            )

            deadline = time.monotonic() + self.timeout

            while time.monotonic() < deadline:
                prediction.reload()
                if prediction.status == "succeeded":
                    break
                if prediction.status in {"failed", "canceled"}:
                    return GenerationResult(
                        video_path=video_path,
                        model_name=self.model_name,
                        providers=self.provider_name,
                        prompt_id=prompt.id,
                        duration_seconds=prompt.duration_seconds,
                        success=False,
                        error_message=f"Replicate prediction {prediction.status}: {prediction.error}",
                    )
                time.sleep(self.poll_interval)
            else:
                return GenerationResult(
                    video_path=video_path,
                    model_name=self.model_name,
                    providers=self.provider_name,
                    prompt_id=prompt.id,
                    duration_seconds=prompt.duration_seconds,
                    success=False,
                    error_message=f"Replicate prediction timed out after {self.timeout}s.",
                )

            # Download the first output URL
            output_urls = prediction.output
            if not output_urls:
                return GenerationResult(
                    video_path=video_path,
                    model_name=self.model_name,
                    providers=self.provider_name,
                    prompt_id=prompt.id,
                    duration_seconds=prompt.duration_seconds,
                    success=False,
                    error_message="Replicate returned no output URLs.",
                )

            first_url = output_urls[0] if isinstance(output_urls, list) else str(output_urls)
            urllib.request.urlretrieve(first_url, video_path)  # noqa: S310

            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=True,
            )

        except Exception as error:
            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=False,
                error_message=str(error),
            )
