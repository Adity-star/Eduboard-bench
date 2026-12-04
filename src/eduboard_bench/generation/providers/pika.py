"""Pika Labs video generation provider stub.

To use this provider you need:
- A Pika API key set in the ``PIKA_API_KEY`` environment variable.
- The Pika Python SDK installed.

See docs/model_adapters.md for the full integration guide.
"""

import os
from pathlib import Path
from typing import Union

from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord


class PikaVideoGenerator(BaseVideoGenerator):
    """Video generator using the Pika Labs API.

    Not yet implemented. Instantiating this class and calling
    :meth:`generate` raises :class:`NotImplementedError` with setup
    instructions.
    """

    provider_name = "pika"
    model_name = "pika-1.0"

    def __init__(
        self,
        model: str = "pika-1.0",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("PIKA_API_KEY")

    def generate(
        self,
        prompt: PromptRecord,
        output_directory: Union[str, Path],
    ) -> GenerationResult:
        raise NotImplementedError(
            "PikaVideoGenerator is not yet implemented. "
            "To use it you need PIKA_API_KEY and the Pika Labs Python SDK. "
            "See docs/model_adapters.md for the integration guide."
        )
