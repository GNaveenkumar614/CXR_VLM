"""How well do the readers agree with each other on box position? The human reference for every IoU."""
import numpy as np
import pandas as pd

from boxtrust.data.labels import BOX_COLUMNS
from boxtrust.findings import FINDINGS
from boxtrust.geometry import mean_pairwise_overlap, width_overlap


def reader_agreement_table(labels: pd.DataFrame) -> pd.DataFrame:
    """Per finding, over images where at least two readers drew boxes.

    Low IoU with high width overlap for cardiomegaly means that readers draw the heart with
    different heights, which supports reporting both scores. Needs the labels only: overlap
    does not depend on the unit, so pixel coordinates are fine.
    """
    rows = []
    boxed = labels[labels["class_name"].isin(FINDINGS) & labels["x_min"].notna()]
    for (finding, _), image in boxed.groupby(["class_name", "image_id"]):
        readers = [r[BOX_COLUMNS].to_numpy(float).tolist() for _, r in image.groupby("rad_id")]
        if len(readers) >= 2:
            rows.append((finding, mean_pairwise_overlap(readers), mean_pairwise_overlap(readers, width_overlap)))
    table = pd.DataFrame(rows, columns=["finding", "iou", "width_overlap"]).groupby("finding")
    return pd.DataFrame({
        "images": table.size(),
        "median_iou": table["iou"].median(),
        "share_iou_below_half": table["iou"].agg(lambda s: float(np.mean(s < 0.5))),
        "median_width_overlap": table["width_overlap"].median()}).reindex(FINDINGS)
