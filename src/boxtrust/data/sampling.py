"""Reproducible choice of pilot images."""
import numpy as np
import pandas as pd

from boxtrust.findings import FINDINGS, NO_FINDING


def select_pilot(votes: pd.DataFrame, per_finding: int, n_normal: int, seed: int) -> pd.DataFrame:
    """Sample enriched in abnormal images, plus images that all three readers called normal.

    The rarest finding is filled first. An image can count towards several findings, so the
    total can be smaller than len(FINDINGS) * per_finding. The order is shuffled, so an
    interrupted run is still a balanced sample.
    """
    rng = np.random.default_rng(seed)
    majority = {f: sorted(votes.index[votes[f] >= 2]) for f in FINDINGS}
    chosen, picked = [], set()
    for finding in sorted(FINDINGS, key=lambda f: len(majority[f])):
        already = sum(1 for i in picked if votes.at[i, finding] >= 2)
        pool = [i for i in majority[finding] if i not in picked]
        for image_id in rng.permutation(pool)[: max(0, per_finding - already)]:
            picked.add(image_id)
            chosen.append({"image_id": image_id, "selected_for": finding})
    normal = sorted(votes.index[votes[NO_FINDING] == 3])
    chosen += [{"image_id": i, "selected_for": NO_FINDING} for i in rng.permutation(normal)[:n_normal]]
    sample = pd.DataFrame(chosen, columns=["image_id", "selected_for"])
    return sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
