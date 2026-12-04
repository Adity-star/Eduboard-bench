"""Tests that all 30 benchmark prompts validate against the schema."""

import json
import pytest
from pathlib import Path

from eduboard_bench.prompts import load_prompt_files
from eduboard_bench.schemas import PromptRecord

REPO_ROOT = Path(__file__).parent.parent
MATH_FILE = REPO_ROOT / "data" / "prompts" / "mathematics.json"
PHYSICS_FILE = REPO_ROOT / "data" / "prompts" / "physics.json"
ENGLISH_FILE = REPO_ROOT / "data" / "prompts" / "english_language.json"


def test_all_prompt_files_exist():
    for f in [MATH_FILE, PHYSICS_FILE, ENGLISH_FILE]:
        assert f.exists(), f"Missing prompt file: {f}"


def test_total_prompt_count():
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    assert len(dataset.records) == 30


def test_all_ids_unique():
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    assert len(dataset.ids) == len(dataset.records), "Duplicate prompt IDs found"


def test_mathematics_has_12_prompts():
    with MATH_FILE.open(encoding="utf-8") as fh:
        data = json.load(fh)
    assert len(data) == 12


def test_physics_has_10_prompts():
    with PHYSICS_FILE.open(encoding="utf-8") as fh:
        data = json.load(fh)
    assert len(data) == 10


def test_english_has_8_prompts():
    with ENGLISH_FILE.open(encoding="utf-8") as fh:
        data = json.load(fh)
    assert len(data) == 8


def test_all_prompts_have_required_fields():
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    for record in dataset.records:
        assert record.id, f"Missing id"
        assert record.subject, f"Missing subject in {record.id}"
        assert record.prompt, f"Missing prompt text in {record.id}"
        assert len(record.expected_text) > 0, f"No expected_text in {record.id}"
        assert len(record.expected_steps) > 0, f"No expected_steps in {record.id}"


def test_all_subjects_are_valid():
    valid_subjects = {"mathematics", "physics", "english"}
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    for record in dataset.records:
        assert record.subject in valid_subjects, (
            f"Invalid subject '{record.subject}' in {record.id}"
        )


def test_all_tracks_are_v1():
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    for record in dataset.records:
        assert record.track == "v1", f"Wrong track in {record.id}: {record.track}"


def test_splits_are_valid():
    valid_splits = {"dev", "validation", "test"}
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    for record in dataset.records:
        assert record.split in valid_splits, (
            f"Invalid split '{record.split}' in {record.id}"
        )


def test_dev_split_is_largest():
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    from collections import Counter
    split_counts = Counter(r.split for r in dataset.records)
    assert split_counts["dev"] >= split_counts["validation"]
    assert split_counts["dev"] >= split_counts["test"]


def test_annotation_files_are_consistent():
    """Annotation file IDs must match prompt file IDs."""
    dataset = load_prompt_files([str(MATH_FILE), str(PHYSICS_FILE), str(ENGLISH_FILE)])
    prompt_ids = {r.id for r in dataset.records}

    for annotation_file in [
        REPO_ROOT / "data" / "annotations" / "expected_text.jsonl",
        REPO_ROOT / "data" / "annotations" / "expected_steps.jsonl",
        REPO_ROOT / "data" / "annotations" / "stroke_order.jsonl",
    ]:
        import json as _json
        annotation_ids = set()
        with annotation_file.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    obj = _json.loads(line)
                    annotation_ids.add(obj["prompt_id"])

        assert annotation_ids == prompt_ids, (
            f"Mismatch in {annotation_file.name}: "
            f"extra={annotation_ids - prompt_ids}, "
            f"missing={prompt_ids - annotation_ids}"
        )
