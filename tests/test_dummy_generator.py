from pathlib import Path

import cv2
import pytest

from eduboard_bench.generation.providers.dummy import DummyVideoGenerator
from eduboard_bench.prompts import load_prompt_file
from eduboard_bench.schemas import PromptRecord


def make_prompt() -> PromptRecord:
    return PromptRecord(
        id="math_dummy_test_001",
        subject="mathematics",
        grade="class_8",
        prompt="Explain how to solve 2x + 3 = 11 on a whiteboard.",
        expected_text=["2x + 3 = 11", "x = 4"],
        expected_steps=[
            "Write equation",
            "Subtract 3 from both sides",
            "Divide by 2",
        ],
        expected_draw_order=["equation", "solution"],
        duration_seconds=5,
        evaluation_focus=["text_rendering", "temporal_consistency"],
    )


def test_dummy_generator_creates_video(tmp_path: Path) -> None:
    generator = DummyVideoGenerator(width=640, height=360, fps=6)
    prompt = make_prompt()

    result = generator.generate(
        prompt=prompt,
        output_directory=tmp_path,
    )

    assert result.success is True
    assert result.video_path.exists()
    assert result.video_path.stat().st_size > 0

    capture = cv2.VideoCapture(str(result.video_path))

    assert capture.isOpened()

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    assert frame_count >= 1