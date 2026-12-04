"""Runway Gen-2/Gen-3 video generation provider stub.

To use this provider you need:
- A Runway API key set in the ``RUNWAY_API_KEY`` environment variable.
- The ``runwayml`` Python SDK installed.

See docs/model_adapters.md for the full integration guide.
"""

import os
from pathlib import Path
from typing import Union

from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord


class RunwayVideoGenerator(BaseVideoGenerator):
    """Video generator using Runway Gen-2/Gen-3 API.

    Not yet implemented. Instantiating this class raises
    :class:`NotImplementedError` with setup instructions.
    """

    provider_name = "runway"
    model_name = "gen3a_turbo"

    def __init__(
        self,
        model: str = "gen3a_turbo",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("RUNWAY_API_KEY")

    def generate(
        self,
        prompt: PromptRecord,
        output_directory: Union[str, Path],
    ) -> GenerationResult:
        raise NotImplementedError(
            "RunwayVideoGenerator is not yet implemented. "
            "To use it you need RUNWAY_API_KEY and the runwayml SDK. "
            "See docs/model_adapters.md for the integration guide."
        )
