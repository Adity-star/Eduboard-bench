"""YAML configuration loader for EduBoard-Bench.

Provides :class:`BenchmarkConfig` and two loader functions:

- :func:`load_config` — load from an explicit path.
- :func:`get_default_config` — load from the repository's
  ``config/default.yaml``.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# Project root is three levels above this file:
#   src/eduboard_bench/config.py  →  src/eduboard_bench  →  src  →  root
PROJECT_ROOT = Path(__file__).parent.parent.parent


class GenerationConfig(BaseModel):
    provider: str = "dummy"
    model: str = "dummy-whiteboard-v1"
    duration_seconds: int = 20
    fps: int = 12
    resolution: str = "1024x576"


class EvaluationConfig(BaseModel):
    ocr_engine: str = "tesseract"
    text_similarity_threshold: float = 0.8
    temporal_window_seconds: int = 2
    judge_model: str = "none"


class ReportConfig(BaseModel):
    output_csv: str = "outputs/reports/metrics.csv"
    output_markdown: str = "outputs/reports/report.md"


class BenchmarkConfig(BaseModel):
    # Top-level project keys
    project_name: str = "eduboard-bench"
    project_version: str = "0.1.0"

    # Benchmark section
    prompt_files: list[str] = Field(default_factory=list)
    max_prompts: int = 50
    output_dir: str = "outputs"

    # Nested configs
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)


def _flatten(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten the YAML structure into BenchmarkConfig field names."""

    flat: dict[str, Any] = {}

    project = raw.get("project", {})
    flat["project_name"] = project.get("name", "eduboard-bench")
    flat["project_version"] = project.get("version", "0.1.0")

    benchmark = raw.get("benchmark", {})
    flat["prompt_files"] = benchmark.get("prompt_files", [])
    flat["max_prompts"] = benchmark.get("max_prompts", 50)
    flat["output_dir"] = benchmark.get("output_dir", "outputs")

    generation = raw.get("generation", {})
    flat["generation"] = GenerationConfig(**generation) if generation else GenerationConfig()

    evaluation = raw.get("evaluation", {})
    flat["evaluation"] = EvaluationConfig(**evaluation) if evaluation else EvaluationConfig()

    report = raw.get("report", {})
    flat["report"] = ReportConfig(**report) if report else ReportConfig()

    return flat


def load_config(path: str | Path | None = None) -> "BenchmarkConfig":
    """Load a :class:`BenchmarkConfig` from a YAML file.

    Args:
        path: Path to the YAML config file. When ``None``, falls back to
            ``config/default.yaml`` relative to the project root.

    Returns:
        A validated :class:`BenchmarkConfig` instance.

    Raises:
        FileNotFoundError: When the config file does not exist.
    """

    if path is None:
        resolved = PROJECT_ROOT / "config" / "default.yaml"
    else:
        resolved = Path(path)

    if not resolved.exists():
        raise FileNotFoundError(
            f"Config file not found: {resolved}. "
            "Ensure config/default.yaml exists in the project root."
        )

    with resolved.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return BenchmarkConfig(**_flatten(raw))


def get_default_config() -> "BenchmarkConfig":
    """Return the default :class:`BenchmarkConfig` from the repository.

    Loads ``config/default.yaml`` relative to :data:`PROJECT_ROOT`.
    """

    return load_config(PROJECT_ROOT / "config" / "default.yaml")
