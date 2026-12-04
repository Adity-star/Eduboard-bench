"""Inter-annotator agreement metrics.

Provides Cohen's kappa and mean absolute agreement for two annotators
rating the same items on the same integer scale.
"""


def cohen_kappa(ratings_a: list[int], ratings_b: list[int]) -> float:
    """Compute Cohen's kappa for two annotators.

    Uses the standard formula:

        κ = (p_o − p_e) / (1 − p_e)

    where ``p_o`` is the observed agreement and ``p_e`` is the expected
    agreement under independence.

    Args:
        ratings_a: Ratings from the first annotator (integers).
        ratings_b: Ratings from the second annotator (integers).

    Returns:
        Cohen's kappa in [−1, 1].  A value of 1.0 indicates perfect
        agreement; 0.0 indicates agreement no better than chance.

    Raises:
        ValueError: When the lists have different lengths or are empty.
    """

    if len(ratings_a) != len(ratings_b):
        raise ValueError(
            f"Rating lists must have the same length, got "
            f"{len(ratings_a)} and {len(ratings_b)}."
        )
    if not ratings_a:
        raise ValueError("Rating lists must not be empty.")

    n = len(ratings_a)
    categories = sorted(set(ratings_a) | set(ratings_b))

    # Observed agreement
    p_o = sum(a == b for a, b in zip(ratings_a, ratings_b)) / n

    # Expected agreement
    p_e = 0.0
    for cat in categories:
        freq_a = ratings_a.count(cat) / n
        freq_b = ratings_b.count(cat) / n
        p_e += freq_a * freq_b

    if p_e >= 1.0:
        # All ratings agree perfectly — kappa is defined as 1.0 in this edge case
        return 1.0

    return (p_o - p_e) / (1.0 - p_e)


def mean_absolute_agreement(ratings_a: list[int], ratings_b: list[int]) -> float:
    """Mean absolute difference between two annotators' ratings.

    Lower is better.  A value of 0.0 indicates perfect agreement.

    Args:
        ratings_a: Ratings from the first annotator.
        ratings_b: Ratings from the second annotator.

    Returns:
        Mean absolute difference (non-negative float).

    Raises:
        ValueError: When the lists have different lengths or are empty.
    """

    if len(ratings_a) != len(ratings_b):
        raise ValueError(
            f"Rating lists must have the same length, got "
            f"{len(ratings_a)} and {len(ratings_b)}."
        )
    if not ratings_a:
        raise ValueError("Rating lists must not be empty.")

    return sum(abs(a - b) for a, b in zip(ratings_a, ratings_b)) / len(ratings_a)
