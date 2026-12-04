"""
Human annotation tool for EduBoard-Bench.

Launches a Gradio UI that lets a human rater watch each generated video
and score it on four dimensions (0-2 each):

  readable  – text on screen is legible and correctly spelled
  stable    – text stays on screen without flickering or disappearing
  complete  – all expected teaching steps are present
  logical   – steps appear in a sensible teaching sequence

Ratings are appended to data/human_labels.jsonl one line per video.
If a video has already been rated it is skipped (shown as already done).

Run:
    pip install gradio
    python scripts/annotate.py --videos-dir outputs/videos --files data/prompts/maths.json

For Colab:
    python scripts/annotate.py --videos-dir outputs/videos/cogvideox-2b \
        --files data/prompts/mathematics.json --share
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/physics.json",
    "data/prompts/english.json",
]

LABEL_PATH = Path("data/human_labels.jsonl")


def load_already_annotated(label_path: Path) -> set[str]:
    """Return set of prompt_ids already in the label file."""
    done: set[str] = set()
    if not label_path.exists():
        return done
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["prompt_id"])
                except (KeyError, json.JSONDecodeError):
                    pass
    return done


def append_label(label_path: Path, record: dict) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_ui(videos: list[dict], label_path: Path, share: bool = False):
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Run: pip install gradio", file=sys.stderr)
        sys.exit(1)

    already_done = load_already_annotated(label_path)

    # Filter to pending only; keep originals for reference
    pending = [v for v in videos if v["prompt_id"] not in already_done]
    all_ids = [v["prompt_id"] for v in videos]

    state = {"index": 0, "pending": pending}

    # ------------------------------------------------------------------ #
    # Build status table shown at top
    # ------------------------------------------------------------------ #
    def status_html():
        done = load_already_annotated(label_path)
        rows = ""
        for v in videos:
            pid = v["prompt_id"]
            check = "✅" if pid in done else "⬜"
            rows += f"<tr><td>{check}</td><td>{pid}</td><td>{v['subject']}</td></tr>"
        return (
            f"<table><thead><tr><th></th><th>Prompt ID</th><th>Subject</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    def load_video_at(idx: int):
        done = load_already_annotated(label_path)
        pending_now = [v for v in videos if v["prompt_id"] not in done]
        if not pending_now:
            return (
                None,
                "## ✅ All videos annotated!",
                "",
                1, 1, 1, 1,
                "",
                f"Done: {len(done)}/{len(videos)}",
                status_html(),
            )
        idx = max(0, min(idx, len(pending_now) - 1))
        v = pending_now[idx]
        heading = (
            f"### [{idx + 1}/{len(pending_now)} pending]  `{v['prompt_id']}`\n\n"
            f"**Subject:** {v['subject']}  |  **Grade:** {v['grade']}\n\n"
            f"**Prompt:** {v['prompt']}\n\n"
            f"**Expected text:** {', '.join(v['expected_text'])}\n\n"
            f"**Expected steps:** {'; '.join(v['expected_steps'])}"
        )
        progress = f"{len(done)}/{len(videos)} annotated"
        return (
            v["video_path"],
            heading,
            v["prompt_id"],
            1, 1, 1, 1,  # slider defaults
            "",           # notes default
            progress,
            status_html(),
        )

    def save_and_next(
        prompt_id, readable, stable, complete, logical, notes, current_idx
    ):
        if not prompt_id:
            return load_video_at(current_idx)
        record = {
            "prompt_id": prompt_id,
            "readable": int(readable),
            "stable": int(stable),
            "complete": int(complete),
            "logical": int(logical),
            "notes": notes.strip(),
            "annotator": "human",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        append_label(label_path, record)
        # Reload from same index (the saved one is now gone from pending)
        return load_video_at(int(current_idx))

    def prev_video(current_idx):
        return load_video_at(int(current_idx) - 1)

    def next_video(current_idx):
        return load_video_at(int(current_idx) + 1)

    # ------------------------------------------------------------------ #
    # Gradio layout
    # ------------------------------------------------------------------ #
    with gr.Blocks(title="EduBoard-Bench Annotator") as demo:
        gr.Markdown("# EduBoard-Bench — Human Annotation Tool")
        gr.Markdown(
            "Rate each video on four dimensions **0 = poor, 1 = acceptable, 2 = good**. "
            "Ratings are saved immediately to `data/human_labels.jsonl`."
        )

        with gr.Row():
            with gr.Column(scale=3):
                video_player = gr.Video(label="Video", interactive=False)
                prompt_info = gr.Markdown("*Loading...*")
                prompt_id_state = gr.Textbox(visible=False)
                current_idx_state = gr.Number(value=0, visible=False, precision=0)

            with gr.Column(scale=2):
                gr.Markdown("### Scores  (0 = poor · 1 = acceptable · 2 = good)")

                readable_slider = gr.Slider(
                    minimum=0, maximum=2, step=1, value=1,
                    label="Readable — text is legible and correctly spelled",
                )
                stable_slider = gr.Slider(
                    minimum=0, maximum=2, step=1, value=1,
                    label="Stable — text stays on screen without flickering",
                )
                complete_slider = gr.Slider(
                    minimum=0, maximum=2, step=1, value=1,
                    label="Complete — all expected teaching steps are present",
                )
                logical_slider = gr.Slider(
                    minimum=0, maximum=2, step=1, value=1,
                    label="Logical — steps appear in a sensible teaching order",
                )
                notes_box = gr.Textbox(
                    label="Notes (optional — describe specific failures)",
                    lines=3,
                    placeholder="e.g. 'x=4 missing', 'fraction bars not drawn', 'steps out of order'",
                )

                with gr.Row():
                    prev_btn = gr.Button("← Previous", variant="secondary")
                    save_btn = gr.Button("💾 Save & Next →", variant="primary")

                progress_text = gr.Markdown("0/0 annotated")

        gr.Markdown("---")
        status_table = gr.HTML(status_html())

        outputs = [
            video_player, prompt_info, prompt_id_state,
            readable_slider, stable_slider, complete_slider, logical_slider,
            notes_box, progress_text, status_table,
        ]

        # Load first video on startup
        demo.load(
            fn=lambda: load_video_at(0),
            outputs=outputs,
        )

        save_btn.click(
            fn=save_and_next,
            inputs=[
                prompt_id_state,
                readable_slider, stable_slider, complete_slider, logical_slider,
                notes_box, current_idx_state,
            ],
            outputs=outputs,
        )

        prev_btn.click(
            fn=prev_video,
            inputs=[current_idx_state],
            outputs=outputs,
        )

        next_btn_skip = gr.Button("Skip (no save) →", variant="secondary", size="sm")
        next_btn_skip.click(
            fn=next_video,
            inputs=[current_idx_state],
            outputs=outputs,
        )

    demo.launch(share=share, inbrowser=not share)


def main():
    parser = argparse.ArgumentParser(
        description="Human annotation UI for EduBoard-Bench videos."
    )
    parser.add_argument(
        "--videos-dir",
        default="outputs/videos",
        help="Directory containing generated .mp4 files.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_PROMPT_FILES,
        help="Prompt JSON files.",
    )
    parser.add_argument(
        "--labels",
        default=str(LABEL_PATH),
        help="Output JSONL file for human labels.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link (useful for Colab).",
    )
    args = parser.parse_args()

    from eduboard_bench.prompts import load_prompt_files

    try:
        dataset = load_prompt_files(args.files)
    except Exception as e:
        print(f"Failed to load prompts: {e}", file=sys.stderr)
        sys.exit(1)

    videos_dir = Path(args.videos_dir)
    label_path = Path(args.labels)

    # Build list of videos that physically exist
    videos = []
    for record in dataset.records:
        video_path = videos_dir / f"{record.id}.mp4"
        if video_path.exists():
            videos.append({
                "prompt_id": record.id,
                "subject": record.subject,
                "grade": record.grade,
                "prompt": record.prompt,
                "expected_text": record.expected_text,
                "expected_steps": record.expected_steps,
                "video_path": str(video_path),
            })

    if not videos:
        print(
            f"No .mp4 files found in {videos_dir}.\n"
            "Generate videos first with: python scripts/run_benchmark.py --provider dummy",
            file=sys.stderr,
        )
        sys.exit(1)

    already_done = load_already_annotated(label_path)
    pending = len(videos) - len(already_done & {v["prompt_id"] for v in videos})
    print(f"Found {len(videos)} videos ({pending} pending annotation)")
    print(f"Labels will be saved to: {label_path}")

    build_ui(videos, label_path, share=args.share)


if __name__ == "__main__":
    main()
