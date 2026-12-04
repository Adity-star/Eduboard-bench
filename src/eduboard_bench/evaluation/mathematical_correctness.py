"""Subject-matter correctness evaluation for mathematics.

Checks whether equations appearing in the video match the expected
equations algebraically (via SymPy) and whether the expected derivation
steps are evidenced in any frame (via text similarity).
"""

from statistics import mean
from typing import Any

from ..mathematics.sympy_checker import check_algebraic_equivalence
from ..types import MetricResult, omitted, scored
from ..utils.text import best_similarity


def evaluate_mathematical_correctness(
    frame_results: list[dict[str, Any]],
    expected_equations: list[str],
    expected_steps: list[str],
    similarity_threshold: float = 0.85,
) -> MetricResult:
    """Score the mathematical correctness of a generated video.

    For each expected equation the evaluator first tries algebraic
    equivalence via SymPy, then falls back to string similarity when
    SymPy cannot parse the OCR output.  For derivation steps it uses
    similarity matching only.

    Args:
        frame_results: Per-frame dicts with a ``recognized_text`` key.
        expected_equations: LaTeX-free equation strings, e.g. ``"x = 4"``.
        expected_steps: Derivation or explanation steps expected in the
            video.
        similarity_threshold: Minimum similarity score for a step to be
            counted as found (default 0.85).

    Returns:
        A :class:`MetricResult` scored in [0, 1].
    """

    if not expected_equations and not expected_steps:
        return omitted(
            "mathematical_correctness",
            "not_applicable",
            "No expected equations or steps were provided.",
        )

    if not frame_results:
        return omitted(
            "mathematical_correctness",
            "failed",
            "No frame results were available for evaluation.",
        )

    frame_texts = [
        str(frame.get("recognized_text", "")) for frame in frame_results
    ]

    # ------------------------------------------------------------------ #
    # Equation correctness
    # ------------------------------------------------------------------ #

    eq_details: list[dict[str, Any]] = []
    equation_score: float | None = None

    if expected_equations:
        eq_matched = 0
        for eq in expected_equations:
            # Try algebraic equivalence against every frame text token
            algebraic_match = False
            best_sim = 0.0

            for frame_text in frame_texts:
                # Split frame text into candidate tokens (by newline/semicolon)
                candidates = [
                    part.strip()
                    for part in frame_text.replace(";", "\n").splitlines()
                    if part.strip()
                ]
                for candidate in candidates:
                    if check_algebraic_equivalence(candidate, eq):
                        algebraic_match = True
                        break
                    best_sim = max(best_sim, best_similarity(frame_text, eq))
                if algebraic_match:
                    break

            matched = algebraic_match or best_sim >= similarity_threshold
            if matched:
                eq_matched += 1

            eq_details.append(
                {
                    "equation": eq,
                    "algebraic_match": algebraic_match,
                    "best_similarity": round(best_sim, 4),
                    "matched": matched,
                }
            )

        equation_score = eq_matched / len(expected_equations)

    # ------------------------------------------------------------------ #
    # Step correctness (presence-based)
    # ------------------------------------------------------------------ #

    step_details: list[dict[str, Any]] = []
    step_score: float | None = None

    if expected_steps:
        step_matched = 0
        for step in expected_steps:
            max_sim = max(
                best_similarity(frame_text, step) for frame_text in frame_texts
            )
            found = max_sim >= similarity_threshold
            if found:
                step_matched += 1
            step_details.append(
                {
                    "step": step,
                    "max_similarity": round(max_sim, 4),
                    "found": found,
                }
            )
        step_score = step_matched / len(expected_steps)

    # ------------------------------------------------------------------ #
    # Combined score
    # ------------------------------------------------------------------ #

    available_scores = [s for s in [equation_score, step_score] if s is not None]
    combined = mean(available_scores)

    unmatched_equations = [d["equation"] for d in eq_details if not d["matched"]]

    return scored(
        "mathematical_correctness",
        combined,
        equation_score=round(equation_score, 4) if equation_score is not None else None,
        step_score=round(step_score, 4) if step_score is not None else None,
        unmatched_equations=unmatched_equations,
        equation_details=eq_details,
        step_details=step_details,
    )
