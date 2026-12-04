"""Kling AI video generation provider stub.

To use this provider you need:
- A Kling API key set in the ``KLING_API_KEY`` environment variable.
- The Kling Python SDK or REST client installed.

See docs/model_adapters.md for the full integration guide.
"""

import os
from pathlib import Path
from typing import Union

from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord


class KlingVideoGenerator(BaseVideoGenerator):
    """Video generator using the Kling AI API.

    Not yet implemented. Instantiating this class and calling
    :meth:`generate` raises :class:`NotImplementedError` with setup
    instructions.
    """

    provider_name = "kling"
    model_name = "kling-v1"

    def __init__(
        self,
        model: str = "kling-v1",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("KLING_API_KEY")

    def generate(
        self,
        prompt: PromptRecord,
        output_directory: Union[str, Path],
    ) -> GenerationResult:
        raise NotImplementedError(
            "KlingVideoGenerator is not yet implemented. "
            "To use it you need KLING_API_KEY and the Kling Python SDK. "
            "See docs/model_adapters.md for the integration guide."
        )
