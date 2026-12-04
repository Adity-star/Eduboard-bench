"""
Merge results.json files from multiple evaluation shards into one.

Usage:
    python scripts/aggregate_shards.py \\
        --shard-dirs outputs/reports/cogvideox-2b/shard_* \\
        --output outputs/reports/cogvideox-2b/results.json

The script deduplicates by prompt_id (first occurrence wins) and sorts
the output by prompt_id for reproducibility.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge shard results.json files into a single results.json."
    )
    parser.add_argument(
        "--shard-dirs",
        nargs="+",
        required=True,
        help="Shard output directories, each containing a results.json.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the merged results.json.",
    )
    args = parser.parse_args()

    seen: set[str] = set()
    merged: list[dict] = []
    missing: list[str] = []

    for d in sorted(args.shard_dirs):
        path = Path(d) / "results.json"
        if not path.exists():
            missing.append(str(path))
            continue
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, dict):
            records = [records]
        added = 0
        for r in records:
            pid = r.get("prompt_id", "")
            if pid and pid not in seen:
                seen.add(pid)
                merged.append(r)
                added += 1
        print(f"  {path}: {added} records loaded ({len(records) - added} duplicates skipped)")

    if missing:
        print(f"Warning: {len(missing)} shard(s) missing results.json:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)

    if not merged:
        print("No records found — nothing to write.", file=sys.stderr)
        sys.exit(1)

    merged.sort(key=lambda r: r.get("prompt_id", ""))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"\nMerged {len(merged)} records from {len(args.shard_dirs) - len(missing)} shard(s)")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
