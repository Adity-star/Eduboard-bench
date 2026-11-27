from pathlib import Path
from typing import Union

import cv2

PathLike = Union[str, Path]


def extract_frames(
    video_path: PathLike,
    output_directory: PathLike,
    frame_interval: int = 6,
) -> list[Path]:
    """Extract selected frames from a video.

    Args:
        video_path: Path to the source MP4/AVI.
        output_directory: Directory where PNG frames are saved.
        frame_interval: Save every Nth frame. For example, 6 means
            one frame every six video frames.

    Returns:
        Sorted list of saved frame image paths.
    """

    video_path = Path(video_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    saved_frames: list[Path] = []
    frame_index = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % frame_interval == 0:
                frame_path = (
                    output_directory
                    / f"frame_{frame_index:04d}.png"
                )

                cv2.imwrite(str(frame_path), frame)
                saved_frames.append(frame_path)

            frame_index += 1

    finally:
        capture.release()

    if not saved_frames:
        raise RuntimeError(f"No frames could be extracted from: {video_path}")

    return saved_frames