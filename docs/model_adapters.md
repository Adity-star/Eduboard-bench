# EduBoard-Bench: Adding a Video Generation Provider

## Overview

All video generation providers implement the `BaseVideoGenerator` abstract class and are registered in `generation/registry.py`. The evaluation pipeline is provider-agnostic: it only calls `generator.generate(prompt, output_dir)` and handles the returned `GenerationResult`.

---

## Interface

### `BaseVideoGenerator`

```python
# src/eduboard_bench/generation/base.py

class BaseVideoGenerator(ABC):
    provider_name: str   # short key, e.g. "dummy", "replicate"
    model_name: str      # model identifier string

    @abstractmethod
    def generate(
        self,
        prompt: PromptRecord,
        output_directory: PathLike,
    ) -> GenerationResult:
        """Generate one video for one benchmark prompt."""
```

### `GenerationResult`

```python
class GenerationResult(BaseModel):
    video_path: Path
    model_name: str
    providers: str
    prompt_id: str
    duration_seconds: int
    success: bool
    error_message: str | None = None
```

The `success` field must be `False` on any failure. Never raise from `generate()` — return a failed result instead, so the pipeline can continue with the remaining prompts.

---

## Reference Implementation: DummyVideoGenerator

The dummy provider is in `src/eduboard_bench/generation/providers/dummy.py`. It creates a synthetic whiteboard-style video using OpenCV without any network calls, so the full pipeline can be tested offline.

Key points from the dummy implementation:
- Sets `provider_name = "dummy"` and `model_name = "dummy-whiteboard-v1"`.
- Saves video to `output_directory / f"{prompt.id}.mp4"`.
- Uses `prompt.duration_seconds` and `prompt.expected_text` to generate frames.
- Returns `GenerationResult(success=True, ...)` on completion.
- Returns `GenerationResult(success=False, error_message=str(e), ...)` on exception.

---

## Implemented Providers

### Replicate (`replicate`)

**File:** `src/eduboard_bench/generation/providers/replicate.py`  
**Credential:** `REPLICATE_API_TOKEN` environment variable  
**Install:** `pip install replicate>=0.25`  

```python
from eduboard_bench.generation.providers.replicate import ReplicateVideoGenerator

gen = ReplicateVideoGenerator(model="stability-ai/stable-video-diffusion")
result = gen.generate(prompt_record, output_directory)
```

The provider polls for prediction completion (default 300s timeout, 5s interval) and downloads the first output URL.

---

## Provider Stubs

Three providers are stubbed and ready for implementation. They raise `NotImplementedError` when `generate()` is called.

### Runway (`runway`)

**File:** `src/eduboard_bench/generation/providers/runway.py`  
**Credential:** `RUNWAY_API_KEY`  
**SDK:** `runwayml` (or REST API)

### Kling (`kling`)

**File:** `src/eduboard_bench/generation/providers/kling.py`  
**Credential:** `KLING_API_KEY`  
**SDK:** Kling Python SDK or REST API

### Pika (`pika`)

**File:** `src/eduboard_bench/generation/providers/pika.py`  
**Credential:** `PIKA_API_KEY`  
**SDK:** Pika Labs SDK

---

## Adding a New Provider

1. **Create the file:** `src/eduboard_bench/generation/providers/<name>.py`

2. **Implement the class:**

```python
import os
from pathlib import Path
from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord

class MyProviderGenerator(BaseVideoGenerator):
    provider_name = "myprovider"
    model_name = "my-model-v1"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("MY_PROVIDER_API_KEY")
        if not self.api_key:
            raise ValueError("MY_PROVIDER_API_KEY is required.")

    def generate(self, prompt: PromptRecord, output_directory: Path) -> GenerationResult:
        output_dir = Path(output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"{prompt.id}.mp4"

        try:
            # ... call the API, download the result ...
            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=True,
            )
        except Exception as e:
            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=False,
                error_message=str(e),
            )
```

3. **Register it** in `src/eduboard_bench/generation/registry.py`:

```python
from .providers.myprovider import MyProviderGenerator

GENERATORS: dict[str, type[BaseVideoGenerator]] = {
    "dummy": DummyVideoGenerator,
    "myprovider": MyProviderGenerator,
    # ...
}
```

4. **Test it** with the dummy pipeline first:
```bash
eduboard-bench generate --provider myprovider --limit 1
```

---

## Notes

- The `generate()` method receives the full `PromptRecord`, but should only use `prompt.prompt`, `prompt.duration_seconds`, `prompt.id`, and `prompt.teaching_format`. Never pass ground-truth fields to the generation API.
- If the provider does not support a specific `teaching_format`, log a warning and proceed with the best available mode.
- Large videos should be streamed to disk rather than held in memory.
