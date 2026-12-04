"""
Build a synthetic ground-truth fine-tuning dataset for EduBoard-Bench.

Renders programmatic whiteboard videos using cv2 + PIL, one per prompt.
Each video shows teaching steps appearing stroke-by-stroke on a white canvas,
with proper spacing and optional Devanagari text via Noto Sans Devanagari.

Outputs:
    data/finetune/videos/          — MP4 files, one per prompt
    data/finetune/metadata.jsonl   — {video_path, caption, prompt_id, steps}

Font licensing:
    English: PIL default (DejaVu Sans, included with Pillow) — SIL OFL
    Devanagari: Noto Sans Devanagari — SIL Open Font License 1.1
    Download: https://fonts.google.com/noto/specimen/Noto+Sans+Devanagari
    Both licenses permit free use, modification, and redistribution.

Usage:
    # English only (no font download needed):
    python scripts/build_finetune_set.py --limit 10

    # With Devanagari support (download font first):
    python scripts/build_finetune_set.py --devanagari-font path/to/NotoSansDevanagari-Regular.ttf

    # Full dataset from all three prompt files:
    python scripts/build_finetune_set.py \\
        --files data/prompts/maths.json data/prompts/english.json data/prompts/physics.json

Colab / Kaggle quick start:
    !wget -q -O /tmp/NotoSansDevanagari.ttf \\
        https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf
    !python scripts/build_finetune_set.py --devanagari-font /tmp/NotoSansDevanagari.ttf
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# PIL is required; it ships with Pillow (already a core dependency)
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 720, 480
FPS = 8
BACKGROUND = (255, 255, 255)   # white
TEXT_COLOR = (20, 20, 20)       # near-black
HEADING_COLOR = (10, 80, 160)   # dark blue for titles
LINE_COLOR = (180, 180, 180)    # light grey rule
MARGIN_X = 40
MARGIN_Y = 40
LINE_HEIGHT = 44
FONT_SIZE_BODY = 28
FONT_SIZE_HEADING = 32
FONT_SIZE_SMALL = 22
HOLD_FRAMES = 16   # frames a completed step stays visible before next step


DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/physics.json",
    "data/prompts/english.json",
]
OUTPUT_DIR = Path("data/finetune")


# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

def load_font(size: int, path: Optional[str] = None) -> ImageFont.FreeTypeFont:
    """Load a TrueType font; fall back to PIL default if path is absent."""
    if path and Path(path).exists():
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    # PIL default — DejaVu Sans bundled with most Pillow installs
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Frame rendering
# ---------------------------------------------------------------------------

def blank_frame() -> np.ndarray:
    """Return a white BGR frame."""
    return np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render_whiteboard_frame(
    prompt_id: str,
    title: str,
    visible_steps: list[str],
    current_step_idx: int,
    font_body: ImageFont.FreeTypeFont,
    font_heading: ImageFont.FreeTypeFont,
    font_small: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """
    Render one frame showing:
      - heading (prompt_id / title)
      - all previously completed steps in grey
      - the current step in bold black
    """
    img = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(img)

    # Top rule
    draw.rectangle([(0, 0), (WIDTH, 6)], fill=HEADING_COLOR)

    # Heading
    y = MARGIN_Y
    draw.text((MARGIN_X, y), title, font=font_heading, fill=HEADING_COLOR)
    y += LINE_HEIGHT + 8
    draw.line([(MARGIN_X, y), (WIDTH - MARGIN_X, y)], fill=LINE_COLOR, width=1)
    y += 12

    # Steps
    for idx, step in enumerate(visible_steps):
        is_current = idx == current_step_idx
        prefix = "▶ " if is_current else "✓ "
        color = TEXT_COLOR if is_current else (140, 140, 140)
        font = font_body if is_current else font_small
        draw.text((MARGIN_X, y), prefix + step, font=font, fill=color)
        y += LINE_HEIGHT
        if y > HEIGHT - MARGIN_Y:
            break  # clip if too many steps

    # Prompt ID watermark (bottom right, tiny)
    draw.text(
        (WIDTH - MARGIN_X - 200, HEIGHT - 24),
        prompt_id,
        font=font_small,
        fill=(200, 200, 200),
    )

    return pil_to_bgr(img)


def render_equation_frame(
    prompt_id: str,
    title: str,
    equations: list[str],
    highlight_idx: int,
    font_body: ImageFont.FreeTypeFont,
    font_heading: ImageFont.FreeTypeFont,
    font_small: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """
    Render an equation-focused frame with larger text and proper spacing.
    Used for math prompts with expected_equations.
    """
    img = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(img)

    draw.rectangle([(0, 0), (WIDTH, 6)], fill=(160, 60, 10))
    y = MARGIN_Y
    draw.text((MARGIN_X, y), title, font=font_heading, fill=(160, 60, 10))
    y += LINE_HEIGHT + 8
    draw.line([(MARGIN_X, y), (WIDTH - MARGIN_X, y)], fill=LINE_COLOR, width=1)
    y += 20

    # Large centred equations
    eq_font_size = FONT_SIZE_BODY + 8
    try:
        eq_font = ImageFont.truetype(font_body.path, eq_font_size)
    except Exception:
        eq_font = font_body

    for idx, eq in enumerate(equations):
        is_current = idx == highlight_idx
        color = (160, 60, 10) if is_current else (160, 160, 160)
        # Center horizontally
        bbox = draw.textbbox((0, 0), eq, font=eq_font)
        text_w = bbox[2] - bbox[0]
        x = max(MARGIN_X, (WIDTH - text_w) // 2)
        draw.text((x, y), eq, font=eq_font, fill=color)
        if is_current:
            draw.line(
                [(x, y + eq_font_size + 4), (x + text_w, y + eq_font_size + 4)],
                fill=color, width=2
            )
        y += eq_font_size + 20
        if y > HEIGHT - MARGIN_Y:
            break

    draw.text(
        (WIDTH - MARGIN_X - 200, HEIGHT - 24),
        prompt_id,
        font=font_small,
        fill=(200, 200, 200),
    )
    return pil_to_bgr(img)


# ---------------------------------------------------------------------------
# Video generation
# ---------------------------------------------------------------------------

INTRO_FRAMES = 8    # blank white before steps start
STEP_FRAMES = 12    # frames to hold while writing a step
FADE_FRAMES = 4     # brief pause between steps


def generate_video(
    prompt_id: str,
    prompt_text: str,
    expected_steps: list[str],
    expected_equations: list[str],
    output_path: Path,
    font_path: Optional[str] = None,
) -> dict:
    """
    Generate one ground-truth whiteboard video.

    Returns metadata dict for the JSONL manifest.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Truncate title for display
    title = prompt_text[:72] + ("..." if len(prompt_text) > 72 else "")

    # Load fonts
    font_body = load_font(FONT_SIZE_BODY, font_path)
    font_heading = load_font(FONT_SIZE_HEADING, font_path)
    font_small = load_font(FONT_SIZE_SMALL, font_path)

    # OpenCV video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, FPS, (WIDTH, HEIGHT))

    frames_written = 0

    # --- Intro: blank white ---
    blank = blank_frame()
    for _ in range(INTRO_FRAMES):
        writer.write(blank)
        frames_written += 1

    # --- Steps: each step appears then stays ---
    visible = []
    for step_idx, step in enumerate(expected_steps):
        visible.append(step)

        # Write step (stroke-by-stroke effect: re-render with new step highlighted)
        for _ in range(STEP_FRAMES):
            frame = render_whiteboard_frame(
                prompt_id, title, visible, step_idx,
                font_body, font_heading, font_small
            )
            writer.write(frame)
            frames_written += 1

        # Brief pause between steps
        for _ in range(FADE_FRAMES):
            frame = render_whiteboard_frame(
                prompt_id, title, visible, -1,
                font_body, font_heading, font_small
            )
            writer.write(frame)
            frames_written += 1

    # --- Equations (if any): show each equation in turn ---
    if expected_equations:
        for eq_idx, _ in enumerate(expected_equations):
            for _ in range(STEP_FRAMES):
                frame = render_equation_frame(
                    prompt_id, title, expected_equations, eq_idx,
                    font_body, font_heading, font_small
                )
                writer.write(frame)
                frames_written += 1

    # --- Hold the final state ---
    for _ in range(HOLD_FRAMES):
        writer.write(frame if frames_written > INTRO_FRAMES else blank)
        frames_written += 1

    writer.release()

    return {
        "prompt_id": prompt_id,
        "video_path": str(output_path),
        "caption": prompt_text,
        "steps": expected_steps,
        "equations": expected_equations,
        "frames": frames_written,
        "fps": FPS,
        "resolution": f"{WIDTH}x{HEIGHT}",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build synthetic ground-truth fine-tuning videos."
    )
    parser.add_argument(
        "--files", nargs="+", default=DEFAULT_PROMPT_FILES,
        help="Prompt JSON files."
    )
    parser.add_argument(
        "--output-dir", default=str(OUTPUT_DIR),
        help="Root output directory (videos go in <output-dir>/videos/)."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Maximum number of videos to generate."
    )
    parser.add_argument(
        "--devanagari-font", default=None,
        dest="devanagari_font",
        help=(
            "Path to NotoSansDevanagari-Regular.ttf. "
            "Download free from fonts.google.com/noto — SIL OFL license."
        ),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip videos that already exist."
    )
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from eduboard_bench.prompts import load_prompt_files

    try:
        dataset = load_prompt_files(args.files)
    except Exception as e:
        print(f"Failed to load prompts: {e}", file=sys.stderr)
        sys.exit(1)

    records = dataset.records
    if args.limit:
        records = records[:args.limit]

    out_root = Path(args.output_dir)
    video_dir = out_root / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "metadata.jsonl"

    # Font note
    if args.devanagari_font and Path(args.devanagari_font).exists():
        print(f"Using font: {args.devanagari_font}")
        print("License: Noto Sans Devanagari — SIL Open Font License 1.1 (free for all use)")
    else:
        print("No Devanagari font specified — using PIL default (DejaVu Sans, SIL OFL)")
        print("For Devanagari support, download: https://fonts.google.com/noto/specimen/Noto+Sans+Devanagari")

    generated = skipped = failed = 0

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, record in enumerate(records, 1):
            out_path = video_dir / f"{record.id}.mp4"

            if args.resume and out_path.exists():
                print(f"  [{i}/{len(records)}] skip {record.id} (exists)")
                skipped += 1
                continue

            print(f"  [{i}/{len(records)}] rendering {record.id}...")

            try:
                meta = generate_video(
                    prompt_id=record.id,
                    prompt_text=record.prompt,
                    expected_steps=record.expected_steps,
                    expected_equations=list(record.expected_equations),
                    output_path=out_path,
                    font_path=args.devanagari_font,
                )
                mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
                generated += 1
                print(f"    → {out_path} ({meta['frames']} frames)")
            except Exception as e:
                import traceback
                print(f"    ✗ failed: {e}")
                traceback.print_exc()
                failed += 1

    print(f"\nDone: {generated} generated, {skipped} skipped, {failed} failed")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
