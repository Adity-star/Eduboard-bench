from pathlib import Path

import cv2
import numpy as np

from ..base import BaseVideoGenerator, GenerationResult
from ...schemas import PromptRecord


class DummyVideoGenerator(BaseVideoGenerator):
    """Creates a simple offline whiteboard-style test video.

    This generator does not use AI. It creates a deterministic MP4
    so the benchmark pipeline can be tested end to end.
    """

    provider_name = "dummy"
    model_name = "dummy-whiteboard-v1"

    def __init__(
        self,
        width: int = 1024,
        height: int = 576,
        fps: int = 12,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps

    def generate(
        self,
        prompt: PromptRecord,
        output_directory: Path,
    ) -> GenerationResult:
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        video_path = output_directory / f"{prompt.id}.mp4"

        try:
            self._write_video(prompt, video_path)

            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=True,
                
            )

        except Exception as error:
            print("VIDEO GENERATION ERROR:", repr(error))
            return GenerationResult(
                video_path=video_path,
                model_name=self.model_name,
                providers=self.provider_name,
                prompt_id=prompt.id,
                duration_seconds=prompt.duration_seconds,
                success=False,
                error_message=str(error),
            )

    def _write_video(self, prompt: PromptRecord, video_path: Path) -> None:
        total_frames = max(1, prompt.duration_seconds * self.fps)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(video_path),
            fourcc,
            self.fps,
            (self.width, self.height),
        )

        if not writer.isOpened():
            raise RuntimeError(
                "OpenCV VideoWriter could not open the output video. "
                "Install OpenCV with FFmpeg support or use AVI output."
            )

        try:
            for frame_index in range(total_frames):
                frame = self._create_frame(prompt, frame_index, total_frames)
                writer.write(frame)
        finally:
            writer.release()

    def _create_frame(
        self,
        prompt: PromptRecord,
        frame_index: int,
        total_frames: int,
    ) -> np.ndarray:
        frame = np.full((self.height, self.width, 3), 245, dtype=np.uint8)

        # Whiteboard border.
        cv2.rectangle(
            frame,
            (20, 20),
            (self.width - 20, self.height - 20),
            (70, 70, 70),
            3,
        )

        # Progress bar.
        progress = int((frame_index / total_frames) * (self.width - 80))
        cv2.rectangle(
            frame,
            (40, self.height - 70),
            (40 + progress, self.height - 55),
            (40, 120, 40),
            -1,
        )

        # Prompt ID.
        cv2.putText(
            frame,
            prompt.id,
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

        # Show expected steps progressively.
        step_index = min(
            len(prompt.expected_steps) - 1,
            int((frame_index / total_frames) * len(prompt.expected_steps)),
        )

        if prompt.expected_steps:
            step_text = prompt.expected_steps[step_index]
            cv2.putText(
                frame,
                step_text[:60],
                (40, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )

        # Show one expected text item for OCR testing.
        if prompt.expected_text:
            text_index = min(
                len(prompt.expected_text) - 1,
                int((frame_index / total_frames) * len(prompt.expected_text)),
            )

            expected_text = prompt.expected_text[text_index]

            cv2.putText(
                frame,
                expected_text[:55],
                (40, 230),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

        return frame