"""Statistical measures, independent of X-rays and models."""
import numpy as np


def auroc(score, positive) -> float:
    """P(score of a positive > score of a negative), ties counting half.

    Missing scores are left out. NaN if either group is then empty.
    """
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    known = ~np.isnan(score)
    pos, neg = score[known & positive], score[known & ~positive]
    if not len(pos) or not len(neg):
        return float("nan")
    difference = pos[:, None] - neg[None, :]
    return float((difference > 0).mean() + 0.5 * (difference == 0).mean())
