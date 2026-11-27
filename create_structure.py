
from pathlib import Path

# Project directory structure
structure = {
    "src/eduboard_bench": [
        "__init__.py",
        "cli.py",
        "config.py",
        "schemas.py",
        "prompts.py",
    ],
    "src/eduboard_bench/generation": [
        "__init__.py",
        "base.py",
        "registry.py",
    ],
    "src/eduboard_bench/generation/providers": [
        "__init__.py",
        "dummy.py",
        "replicate.py",
    ],
    "src/eduboard_bench/evaluation": [
        "__init__.py",
        "text_accuracy.py",
        "temporal_consistency.py",
        "instruction_following.py",
        "stroke_order.py",
        "aggregate.py",
    ],
    "src/eduboard_bench/media": [
        "__init__.py",
        "frames.py",
        "ocr.py",
    ],
    "src/eduboard_bench/reporting": [
        "__init__.py",
        "metrics_table.py",
        "report.py",
    ],
}


def create_project_structure():
    for directory, files in structure.items():
        path = Path(directory)

        # Create directory and parent directories
        path.mkdir(parents=True, exist_ok=True)

        # Create Python files
        for filename in files:
            file_path = path / filename

            if not file_path.exists():
                file_path.touch()
                print(f"Created: {file_path}")
            else:
                print(f"Already exists: {file_path}")

    print("\nProject structure created successfully!")


if __name__ == "__main__":
    create_project_structure()
