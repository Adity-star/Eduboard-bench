
import json
from pathlib import Path

from .schemas import PromptDataset, PromptRecord


def load_prompt_file(path: str | Path) -> list[PromptRecord]:
    path = Path(path)
    records: list[PromptRecord] = []

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Prompt file is empty: {path}")

    content = path.read_text(encoding="utf-8").strip()

    try:
        # Support standard JSON arrays
        if content.startswith("["):
            raw_records = json.loads(content)

        # Support single JSON objects
        elif content.startswith("{") and content.endswith("}"):
            try:
                raw_records = json.loads(content)

                if isinstance(raw_records, dict):
                    raw_records = [raw_records]

            except json.JSONDecodeError:
                # Support JSONL
                raw_records = [
                    json.loads(line)
                    for line in content.splitlines()
                    if line.strip()
                ]

        else:
            # Support JSONL
            raw_records = [
                json.loads(line)
                for line in content.splitlines()
                if line.strip()
            ]

        if not isinstance(raw_records, list):
            raw_records = [raw_records]

        for index, raw in enumerate(raw_records, start=1):
            try:
                records.append(PromptRecord.model_validate(raw))
            except Exception as error:
                raise ValueError(
                    f"Invalid prompt at {path}:record {index}: {error}"
                ) from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path}: {error}"
        ) from error

    return records


def load_prompt_files(paths: list[str | Path]) -> PromptDataset:
    all_records: list[PromptRecord] = []

    for path in paths:
        all_records.extend(load_prompt_file(path))

    dataset = PromptDataset(records=all_records)
    dataset.validate_unique_ids()

    return dataset
