"""
Validate automated metrics against human judgments.

Loads:
  - data/human_labels.jsonl  (from annotate.py)
  - outputs/reports/*/results.json  (from evaluate_videos.py)

Computes Spearman ρ between each automated metric and each human dimension,
with 1000-bootstrap 95% confidence intervals.

Writes:
  - docs/metric_validation.md   (human-readable report)
  - docs/metric_validation.json (machine-readable, for downstream use)

Usage:
    python scripts/validate_metrics.py
    python scripts/validate_metrics.py --results outputs/reports/cogvideox-2b/results.json
    python scripts/validate_metrics.py --labels data/human_labels.jsonl --min-pairs 5
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

AUTOMATED_METRICS = [
    "text_accuracy",
    "temporal_consistency",
    "instruction_following",
    "stroke_order",
    "mathematical_correctness",
    "aggregate_score",
]

HUMAN_DIMENSIONS = [
    "readable",
    "stable",
    "complete",
    "logical",
]

# Which human dimension is the primary comparator for each automated metric
EXPECTED_ALIGNMENT = {
    "text_accuracy":            "readable",
    "temporal_consistency":     "stable",
    "instruction_following":    "complete",
    "stroke_order":             "logical",
    "mathematical_correctness": "complete",
    "aggregate_score":          "complete",   # human "complete" is closest to overall
}


def load_human_labels(path: Path) -> dict[str, dict]:
    """Return {prompt_id: label_record}. Last annotation wins."""
    labels: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rec = json.loads(line)
                    labels[rec["prompt_id"]] = rec
                except (KeyError, json.JSONDecodeError):
                    pass
    return labels


def load_automated_results(path: Path) -> dict[str, dict]:
    """Return {prompt_id: metric_scores} from results.json."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # results.json is a list of records
    if isinstance(raw, list):
        return {r["prompt_id"]: r for r in raw}
    # Also handle single dict
    return {raw["prompt_id"]: raw}


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation between x and y."""
    n = len(x)
    if n < 2:
        return float("nan")

    def rank(seq):
        sorted_idx = sorted(range(n), key=lambda i: seq[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n and seq[sorted_idx[j]] == seq[sorted_idx[i]]:
                j += 1
            avg = (i + j - 1) / 2.0 + 1
            for k in range(i, j):
                ranks[sorted_idx[k]] = avg
            i = j
        return ranks

    rx = rank(x)
    ry = rank(y)
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    den_x = sum((rx[i] - mean_rx) ** 2 for i in range(n)) ** 0.5
    den_y = sum((ry[i] - mean_ry) ** 2 for i in range(n)) ** 0.5
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def bootstrap_ci(
    x: list[float],
    y: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """
    1000-bootstrap 95% CI for Spearman ρ.
    Returns (lower_2.5%, upper_97.5%).
    """
    import random
    rng = random.Random(seed)
    n = len(x)
    if n < 3:
        return (float("nan"), float("nan"))

    boot_rhos = []
    for _ in range(n_boot):
        indices = [rng.randint(0, n - 1) for _ in range(n)]
        bx = [x[i] for i in indices]
        by = [y[i] for i in indices]
        rho = spearman_rho(bx, by)
        if rho == rho:  # exclude nan
            boot_rhos.append(rho)

    if len(boot_rhos) < 10:
        return (float("nan"), float("nan"))

    boot_rhos.sort()
    lo_idx = max(0, int(0.025 * len(boot_rhos)))
    hi_idx = min(len(boot_rhos) - 1, int(0.975 * len(boot_rhos)))
    return (boot_rhos[lo_idx], boot_rhos[hi_idx])


def interpret(rho: float) -> str:
    """Plain-language interpretation of a Spearman ρ value."""
    if rho != rho:  # nan
        return "insufficient data"
    abs_rho = abs(rho)
    if abs_rho >= 0.7:
        strength = "strong"
    elif abs_rho >= 0.4:
        strength = "moderate"
    elif abs_rho >= 0.2:
        strength = "weak"
    else:
        strength = "negligible"
    direction = "positive" if rho >= 0 else "negative"
    return f"{strength} {direction}"


def build_report(
    results: list[dict],
    label_path: Path,
    output_md: Path,
    output_json: Path,
    n_boot: int = 1000,
    min_pairs: int = 3,
) -> None:
    # ------------------------------------------------------------------ #
    # Align automated scores with human labels
    # ------------------------------------------------------------------ #
    pairs: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
    for auto_m in AUTOMATED_METRICS:
        for human_d in HUMAN_DIMENSIONS:
            pairs[(auto_m, human_d)] = ([], [])

    n_matched = 0
    n_missing_auto = 0
    n_missing_human = 0

    for rec in results:
        pid = rec["prompt_id"]
        if pid not in label_path_cache:
            n_missing_human += 1
            continue

        label = label_path_cache[pid]
        matched_any = False

        for auto_m in AUTOMATED_METRICS:
            auto_val = rec.get(auto_m)
            if auto_val is None:
                # null means metric not applicable for this video — not a missing record
                continue
            for human_d in HUMAN_DIMENSIONS:
                human_val = label.get(human_d)
                if human_val is None:
                    continue
                pairs[(auto_m, human_d)][0].append(float(auto_val))
                pairs[(auto_m, human_d)][1].append(float(human_val))
                matched_any = True

        if matched_any:
            n_matched += 1
        else:
            n_missing_auto += 1

    # ------------------------------------------------------------------ #
    # Compute correlations
    # ------------------------------------------------------------------ #
    correlation_table: list[dict] = []
    for (auto_m, human_d), (xs, ys) in pairs.items():
        n = len(xs)
        if n < min_pairs:
            rho = float("nan")
            lo = hi = float("nan")
            note = f"only {n} pairs (need ≥{min_pairs})"
        else:
            rho = spearman_rho(xs, ys)
            lo, hi = bootstrap_ci(xs, ys, n_boot=n_boot)
            note = ""

        is_primary = EXPECTED_ALIGNMENT.get(auto_m) == human_d

        correlation_table.append({
            "automated_metric": auto_m,
            "human_dimension": human_d,
            "n_pairs": n,
            "spearman_rho": round(rho, 3) if rho == rho else None,
            "ci_lower": round(lo, 3) if lo == lo else None,
            "ci_upper": round(hi, 3) if hi == hi else None,
            "interpretation": interpret(rho),
            "is_primary_alignment": is_primary,
            "note": note,
        })

    # ------------------------------------------------------------------ #
    # Write JSON
    # ------------------------------------------------------------------ #
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_videos_with_labels": n_matched,
                "n_missing_human_labels": n_missing_human,
                "n_missing_auto_scores": n_missing_auto,
                "n_bootstrap": n_boot,
                "min_pairs": min_pairs,
                "correlations": correlation_table,
            },
            f,
            indent=2,
        )

    # ------------------------------------------------------------------ #
    # Write Markdown — primary alignments table first, then full matrix
    # ------------------------------------------------------------------ #
    primary = [r for r in correlation_table if r["is_primary_alignment"]]
    all_rows = sorted(correlation_table, key=lambda r: r["automated_metric"])

    def rho_cell(r: dict) -> str:
        if r["spearman_rho"] is None:
            return "n/a"
        rho = r["spearman_rho"]
        lo = r["ci_lower"]
        hi = r["ci_upper"]
        if lo is not None and hi is not None:
            return f"{rho:+.3f} [{lo:.2f}, {hi:.2f}]"
        return f"{rho:+.3f}"

    output_md.parent.mkdir(parents=True, exist_ok=True)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write("# EduBoard-Bench — Metric Validation Report\n\n")
        f.write(
            f"**Videos evaluated:** {n_matched}  |  "
            f"**Bootstrap iterations:** {n_boot}  |  "
            f"**CI level:** 95%\n\n"
        )

        if n_matched < min_pairs:
            f.write(
                f"> ⚠️  Only {n_matched} video(s) have both automated scores and human "
                f"labels. Correlations are not meaningful below {min_pairs} pairs. "
                f"Annotate more videos with `python scripts/annotate.py` and re-run.\n\n"
            )

        # Primary alignment table
        f.write("## Primary Metric Alignments\n\n")
        f.write(
            "Each automated metric is paired with the human dimension it is "
            "designed to measure.\n\n"
        )
        f.write(
            "| Automated Metric | Human Dimension | n | "
            "Spearman ρ | 95% CI | Interpretation |\n"
        )
        f.write(
            "|------------------|-----------------|---|"
            "-----------|--------|----------------|\n"
        )
        for r in primary:
            rho_str = rho_cell(r)
            note = f" ⚠️ {r['note']}" if r["note"] else ""
            f.write(
                f"| `{r['automated_metric']}` | `{r['human_dimension']}` "
                f"| {r['n_pairs']} | {rho_str} | "
                f"| {r['interpretation']}{note} |\n"
            )

        # Full correlation matrix
        f.write("\n## Full Correlation Matrix\n\n")
        f.write(
            "Spearman ρ between every automated metric and every human dimension "
            "(95% bootstrap CI in brackets).\n\n"
        )

        # Header row
        header = "| Automated Metric | " + " | ".join(HUMAN_DIMENSIONS) + " |"
        sep = "|------------------|" + "|".join(["------"] * len(HUMAN_DIMENSIONS)) + "|"
        f.write(header + "\n" + sep + "\n")

        for auto_m in AUTOMATED_METRICS:
            row_cells = []
            for human_d in HUMAN_DIMENSIONS:
                r = next(
                    x for x in correlation_table
                    if x["automated_metric"] == auto_m and x["human_dimension"] == human_d
                )
                row_cells.append(rho_cell(r))
            f.write(f"| `{auto_m}` | " + " | ".join(row_cells) + " |\n")

        # Findings section
        f.write("\n## Findings\n\n")

        # Identify strong/weak primary correlations
        strong = [r for r in primary if r["spearman_rho"] is not None and abs(r["spearman_rho"]) >= 0.4]
        weak = [r for r in primary if r["spearman_rho"] is not None and abs(r["spearman_rho"]) < 0.2]
        insufficient = [r for r in primary if r["spearman_rho"] is None]

        if strong:
            names = ", ".join(f"`{r['automated_metric']}`" for r in strong)
            f.write(f"**Metrics with moderate-to-strong human alignment:** {names}\n\n")
        if weak:
            names = ", ".join(f"`{r['automated_metric']}`" for r in weak)
            f.write(
                f"**Metrics with weak or negligible alignment (consider revising):** {names}\n\n"
            )
        if insufficient:
            names = ", ".join(f"`{r['automated_metric']}`" for r in insufficient)
            f.write(
                f"**Metrics with insufficient data:** {names}  "
                f"— annotate more videos and re-run.\n\n"
            )

        f.write("### Interpretation guide\n\n")
        f.write("| ρ range | Interpretation |\n|---------|----------------|\n")
        f.write("| ≥ 0.7   | Strong alignment — metric tracks human judgment reliably |\n")
        f.write("| 0.4–0.7 | Moderate — useful signal, some systematic errors |\n")
        f.write("| 0.2–0.4 | Weak — metric captures the dimension partially |\n")
        f.write("| < 0.2   | Negligible — metric does not track this human dimension |\n")
        f.write("| negative | Metric moves opposite to human judgment — investigate |\n\n")

        f.write("### Limitations\n\n")
        f.write(
            f"- Results based on {n_matched} video(s). "
            "Correlations below n=10 are illustrative only.\n"
        )
        f.write(
            "- Human labels come from a single annotator. "
            "Inter-annotator agreement is not yet measured.\n"
        )
        f.write(
            "- DummyJudge is a heuristic, not an LLM. "
            "Re-run with `--judge gemini` for real instruction-following and stroke-order scores.\n"
        )
        f.write(
            "- OCR accuracy depends on video resolution and Tesseract version. "
            "Low-resolution videos inflate false negatives.\n"
        )

    print(f"Saved: {output_md}")
    print(f"Saved: {output_json}")

    # Print primary results to stdout
    print("\nPrimary metric alignments:")
    print(f"{'Metric':<30} {'Human dim':<12} {'n':>4} {'ρ':>8}  {'CI':>18}  Interpretation")
    print("-" * 85)
    for r in primary:
        rho = r["spearman_rho"]
        rho_str = f"{rho:+.3f}" if rho is not None else "  n/a"
        lo, hi = r["ci_lower"], r["ci_upper"]
        if lo is not None and hi is not None:
            ci_str = f"[{lo:.2f}, {hi:.2f}]"
        elif rho is not None:
            ci_str = "CI unavailable"
        else:
            ci_str = "insufficient data"
        print(
            f"{r['automated_metric']:<30} {r['human_dimension']:<12} "
            f"{r['n_pairs']:>4} {rho_str:>8}  {ci_str:>18}  {r['interpretation']}"
        )


# Module-level cache for label lookup (populated in main)
label_path_cache: dict[str, dict] = {}


def main():
    parser = argparse.ArgumentParser(
        description="Validate automated metrics against human labels."
    )
    parser.add_argument(
        "--labels",
        default="data/human_labels.jsonl",
        help="Human label JSONL file from annotate.py.",
    )
    parser.add_argument(
        "--results",
        default=None,
        help=(
            "Path to results.json from evaluate_videos.py. "
            "If not given, searches outputs/reports/*/results.json."
        ),
    )
    parser.add_argument(
        "--output-md",
        default="docs/metric_validation.md",
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--output-json",
        default="docs/metric_validation.json",
        help="Output JSON data path.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap iterations for CI (default: 1000).",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=3,
        help="Minimum paired observations to compute a correlation.",
    )
    args = parser.parse_args()

    # Load human labels
    label_path = Path(args.labels)
    if not label_path.exists():
        print(
            f"Label file not found: {label_path}\n"
            "Run annotate.py first: python scripts/annotate.py",
            file=sys.stderr,
        )
        sys.exit(1)

    global label_path_cache
    label_path_cache = load_human_labels(label_path)
    print(f"Loaded {len(label_path_cache)} human label(s) from {label_path}")

    # Load automated results
    if args.results:
        result_paths = [Path(args.results)]
    else:
        result_paths = sorted(Path("outputs/reports").glob("*/results.json"))

    if not result_paths:
        print(
            "No results.json found. Run evaluate_videos.py first:\n"
            "  python scripts/evaluate_videos.py --videos-dir outputs/videos --reports-dir outputs/reports",
            file=sys.stderr,
        )
        sys.exit(1)

    all_results: list[dict] = []
    for rp in result_paths:
        try:
            auto = load_automated_results(rp)
            all_results.extend(auto.values())
            print(f"Loaded {len(auto)} automated result(s) from {rp}")
        except Exception as e:
            print(f"Warning: could not load {rp}: {e}", file=sys.stderr)

    if not all_results:
        print("No automated results loaded.", file=sys.stderr)
        sys.exit(1)

    build_report(
        results=all_results,
        label_path=label_path,
        output_md=Path(args.output_md),
        output_json=Path(args.output_json),
        n_boot=args.n_boot,
        min_pairs=args.min_pairs,
    )


if __name__ == "__main__":
    main()
