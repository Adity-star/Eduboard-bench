"""
Validate EduBoard-Bench prompt files.

Checks:
  - All prompts parse against the PromptRecord schema
  - No duplicate IDs across files
  - Every record has non-empty expected_text
  - Difficulty distribution (warns if any level is absent)
  - Split distribution (warns if dev/validation/test are unbalanced)
  - failure_mode_tags present on all records (warns if missing)
  - Subject distribution table

Usage:
    python scripts/validate_prompt.py
    python scripts/validate_prompt.py --files data/prompts/maths.json
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

DEFAULT_FILES = [
    "data/prompts/maths.json",
    "data/prompts/english.json",
    "data/prompts/physics.json",
]

EXPECTED_DIFFICULTIES = {"foundational", "easy", "intermediate", "advanced"}
EXPECTED_SPLITS = {"dev", "validation", "test"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate EduBoard-Bench prompt files."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=DEFAULT_FILES,
        help="Prompt JSON files to validate.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with error on warnings (not just schema failures).",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Import here so path errors surface cleanly
    # ------------------------------------------------------------------ #
    try:
        from eduboard_bench.prompts import load_prompt_files
    except ImportError as e:
        print(f"Import error: {e}\nRun: pip install -e .", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Load and schema-validate
    # ------------------------------------------------------------------ #
    errors: list[str] = []
    warnings: list[str] = []

    try:
        dataset = load_prompt_files(args.files)
    except Exception as e:
        print(f"FAIL — schema validation error:\n  {e}", file=sys.stderr)
        sys.exit(1)

    records = dataset.records
    print(f"Loaded {len(records)} prompts from {len(args.files)} file(s).\n")

    # ------------------------------------------------------------------ #
    # Duplicate ID check (load_prompt_files already does this, but be explicit)
    # ------------------------------------------------------------------ #
    id_counts = Counter(r.id for r in records)
    for pid, count in id_counts.items():
        if count > 1:
            errors.append(f"Duplicate ID: '{pid}' appears {count} times")

    # ------------------------------------------------------------------ #
    # Non-empty expected_text
    # ------------------------------------------------------------------ #
    for r in records:
        if not r.expected_text:
            errors.append(f"{r.id}: expected_text is empty")

    # ------------------------------------------------------------------ #
    # failure_mode_tags present
    # ------------------------------------------------------------------ #
    missing_tags = [r.id for r in records if not r.failure_mode_tags]
    if missing_tags:
        warnings.append(
            f"{len(missing_tags)} prompt(s) have no failure_mode_tags: "
            + ", ".join(missing_tags[:5])
            + (" ..." if len(missing_tags) > 5 else "")
        )

    # ------------------------------------------------------------------ #
    # Difficulty distribution
    # ------------------------------------------------------------------ #
    diff_counts = Counter(r.difficulty for r in records)
    missing_diff = EXPECTED_DIFFICULTIES - set(diff_counts.keys())
    if missing_diff:
        warnings.append(
            f"Missing difficulty levels: {', '.join(sorted(missing_diff))}"
        )

    # ------------------------------------------------------------------ #
    # Split distribution
    # ------------------------------------------------------------------ #
    split_counts = Counter(r.split for r in records)
    missing_splits = EXPECTED_SPLITS - set(split_counts.keys())
    if missing_splits:
        warnings.append(
            f"Missing splits: {', '.join(sorted(missing_splits))}"
        )
    total = len(records)
    for split in EXPECTED_SPLITS:
        pct = split_counts.get(split, 0) / total * 100
        if pct < 10:
            warnings.append(
                f"Split '{split}' has only {split_counts.get(split, 0)} prompts "
                f"({pct:.0f}% of total — consider adding more)"
            )

    # ------------------------------------------------------------------ #
    # Subject distribution
    # ------------------------------------------------------------------ #
    subject_counts = Counter(r.subject for r in records)
    grade_counts = Counter(r.grade for r in records)

    # ------------------------------------------------------------------ #
    # Print report
    # ------------------------------------------------------------------ #
    print("── Difficulty distribution ───────────────────────")
    for diff in ["foundational", "easy", "intermediate", "advanced"]:
        bar = "█" * diff_counts.get(diff, 0)
        print(f"  {diff:<14} {diff_counts.get(diff, 0):>3}  {bar}")

    print("\n── Split distribution ────────────────────────────")
    for split in ["dev", "validation", "test"]:
        bar = "█" * split_counts.get(split, 0)
        print(f"  {split:<12} {split_counts.get(split, 0):>3}  {bar}")

    print("\n── Subject distribution ──────────────────────────")
    for subj, count in sorted(subject_counts.items()):
        bar = "█" * count
        print(f"  {subj:<15} {count:>3}  {bar}")

    print("\n── Grade distribution ────────────────────────────")
    for grade, count in sorted(grade_counts.items()):
        print(f"  {grade:<20} {count:>3}")

    # ------------------------------------------------------------------ #
    # Errors and warnings
    # ------------------------------------------------------------------ #
    if errors:
        print(f"\n── ERRORS ({len(errors)}) ──────────────────────────────")
        for e in errors:
            print(f"  ✗ {e}")
        sys.exit(1)

    if warnings:
        print(f"\n── WARNINGS ({len(warnings)}) ─────────────────────────")
        for w in warnings:
            print(f"  ⚠  {w}")
        if args.strict:
            sys.exit(1)

    if not errors and not warnings:
        print("\n✓ All checks passed.")
    else:
        print(f"\n✓ Schema valid. {len(warnings)} warning(s) above.")


if __name__ == "__main__":
    main()
