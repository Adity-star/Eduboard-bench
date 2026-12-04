"""Tests for the config module."""

import pytest
from pathlib import Path

from eduboard_bench.config import load_config, get_default_config, BenchmarkConfig


def test_load_config_returns_benchmark_config():
    cfg = get_default_config()
    assert isinstance(cfg, BenchmarkConfig)


def test_project_name_is_correct():
    cfg = get_default_config()
    assert cfg.project_name == "eduboard-bench"


def test_prompt_files_are_set():
    cfg = get_default_config()
    assert len(cfg.prompt_files) > 0


def test_prompt_files_reference_new_names():
    cfg = get_default_config()
    # Must reference the new prompt file names, not the old math.jsonl
    file_names = [Path(p).name for p in cfg.prompt_files]
    assert "mathematics.json" in file_names
    assert "math.jsonl" not in file_names


def test_generation_provider_default():
    cfg = get_default_config()
    assert cfg.generation.provider == "dummy"


def test_missing_file_raises_file_not_found_error(tmp_path):
    missing = tmp_path / "nonexistent.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)


def test_explicit_path_loads_correctly():
    # Load from an explicit valid path
    repo_root = Path(__file__).parent.parent
    cfg = load_config(repo_root / "config" / "default.yaml")
    assert cfg.project_name == "eduboard-bench"


def test_evaluation_threshold_in_range():
    cfg = get_default_config()
    t = cfg.evaluation.text_similarity_threshold
    assert 0.0 < t <= 1.0
