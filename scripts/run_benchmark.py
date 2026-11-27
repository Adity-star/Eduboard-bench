import argparse
import json
import sys
from pathlib import Path

from eduboard_bench.generation.registry import get_generator
from eduboard_bench.prompts import load_prompt_files

DEFAULT_PROMPT_FILES = [
    "data/prompts/maths.json",
    # "data/prompts/science.json",
    # "data/prompts/english.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate benchmark videos for EduBoard-Bench prompts."
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_PROMPT_FILES,
        help="Prompt JSONL files to use.",
    )

    parser.add_argument(
        "--provider",
        default="dummy",
        help="Video-generation provider.",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Model name override.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/videos",
        help="Directory where generated videos are saved.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of prompts to process.",
    )

    parser.add_argument(
        "--prompt-ids",
        nargs="+",
        default=None,
        help="Generate videos only for these prompt IDs.",
    )

    args = parser.parse_args()

    try:
        dataset = load_prompt_files(args.files)
    except Exception as error:
        print(f"Failed to load prompts: {error}")
        sys.exit(1)

    records = dataset.records

    if args.prompt_ids:
        requested_ids = set(args.prompt_ids)
        records = [record for record in records if record.id in requested_ids]

    if args.limit is not None:
        records = records[: args.limit]

    if not records:
        print("No prompts selected.")
        sys.exit(1)

    output_directory = Path(args.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    generator = get_generator(args.provider)

    if args.model:
        generator.model_name = args.model

    manifest_path = output_directory / "manifest.jsonl"

    print(f"Generating {len(records)} videos using {generator.provider_name}...")

    success_count = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for index, record in enumerate(records, start=1):
            print(
                f"[{index}/{len(records)}] Generating {record.id}..."
            )

            result = generator.generate(
                prompt=record,
                output_directory=output_directory,
            )

            manifest.write(result.model_dump_json() + "\n")

            if result.success:
                success_count += 1
                print(f"  Saved: {result.video_path}")
            else:
                print(f"  Failed: {result.error_message}")

    print(
        f"Completed: {success_count}/{len(records)} videos generated successfully."
    )


if __name__ == "__main__":
    main()