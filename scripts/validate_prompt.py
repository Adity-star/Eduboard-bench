import argparse
import sys
from pathlib import Path

from eduboard_bench.prompts import load_prompt_files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--files",
        nargs="+",
        default=[
            "data/prompts/maths.json",
            "data/prompts/science.json",
            "data/prompts/english.json",
        ],
    )

    args = parser.parse_args()

    try:
        dataset = load_prompt_files(args.files)
    except Exception as error:
        print(f"Validation failed: {error}")
        sys.exit(1)

    print(f"Validated {len(dataset.records)} prompts.")
    print("Unique IDs:", len(dataset.ids))


if __name__ == "__main__":
    main()