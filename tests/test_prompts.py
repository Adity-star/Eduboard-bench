import json
from pathlib import Path

import pytest

from eduboard_bench.prompts import load_prompt_file, load_prompt_files
from eduboard_bench.schemas import PromptRecord


def make_valid_prompt() -> dict:
    return {
        "id": "math_test_001",
        "subject": "mathematics",
        "grade": "class_8",
        "prompt": "Explain how to solve 2x + 3 = 11 on a whiteboard.",
        "expected_text": ["2x + 3 = 11", "x = 4"],
        "expected_steps": [
            "Write equation",
            "Subtract 3 from both sides",
            "Divide by 2",
        ],
        "expected_draw_order": ["equation", "solution"],
        "duration_seconds": 20,
        "evaluation_focus": [
            "text_rendering",
            "temporal_consistency",
            "stroke_order",
        ],
    }


def test_valid_prompt_loads(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    file = tmp_path / "prompts.jsonl"

    file.write_text(
        json.dumps(prompt, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    records = load_prompt_file(file)

    assert len(records) == 1
    assert records[0].id == "math_test_001"
    assert records[0].subject == "mathematics"
    assert records[0].duration_seconds == 20


def test_duplicate_evaluation_focus_is_removed(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    prompt["evaluation_focus"] = [
        "text_rendering",
        "text_rendering",
        "stroke_order",
    ]

    file = tmp_path / "duplicate_focus.jsonl"
    file.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

    records = load_prompt_file(file)

    assert records[0].evaluation_focus == [
        "text_rendering",
        "stroke_order",
    ]


def test_invalid_evaluation_focus_fails(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    prompt["id"] = "math_test_002"
    prompt["evaluation_focus"] = ["invalid_metric"]

    file = tmp_path / "invalid_focus.jsonl"
    file.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_prompt_file(file)


def test_short_prompt_fails(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    prompt["id"] = "math_test_003"
    prompt["prompt"] = "too short"

    file = tmp_path / "short_prompt.jsonl"
    file.write_text(json.dumps(prompt) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_prompt_file(file)


def test_duplicate_ids_fail(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    file = tmp_path / "duplicate_ids.jsonl"

    file.write_text(
        json.dumps(prompt) + "\n" + json.dumps(prompt) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_prompt_files([file])


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    prompt = make_valid_prompt()
    file = tmp_path / "blank_lines.jsonl"

    file.write_text(
        "\n" + json.dumps(prompt) + "\n\n",
        encoding="utf-8",
    )

    records = load_prompt_file(file)

    assert len(records) == 1