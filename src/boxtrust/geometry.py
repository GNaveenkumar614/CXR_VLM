"""Box geometry.

A box is (x_min, y_min, x_max, y_max), normalised to [0, 1] of the full image, origin top-left.
A finding may have several boxes, so overlap is always measured between two lists of boxes.
"""
from itertools import combinations

import numpy as np

Box = tuple[float, float, float, float]


def centre_crop_to_full(box: Box, width: int, height: int) -> Box:
    """Map a box from the central square of an image to the full image."""
    side = min(width, height)
    offset_x, offset_y = (width - side) / 2, (height - side) / 2
    x0, y0, x1, y1 = box
    return ((x0 * side + offset_x) / width, (y0 * side + offset_y) / height,
            (x1 * side + offset_x) / width, (y1 * side + offset_y) / height)


def union_iou(a: list[Box], b: list[Box]) -> float:
    """Exact IoU between the area covered by a and the area covered by b.

    Overlapping boxes within one list are not counted twice. Works in any shared unit.
    """
    if not len(a) or not len(b):
        return 0.0
    every = np.asarray(list(a) + list(b), float)
    xs, ys = np.unique(every[:, [0, 2]]), np.unique(every[:, [1, 3]])
    cell_area = np.diff(xs)[:, None] * np.diff(ys)[None, :]

    def covered(boxes):
        mask = np.zeros(cell_area.shape, bool)
        for x0, y0, x1, y1 in boxes:
            in_x = (xs[:-1] >= x0) & (xs[1:] <= x1)
            in_y = (ys[:-1] >= y0) & (ys[1:] <= y1)
            mask |= in_x[:, None] & in_y[None, :]
        return mask

    mask_a, mask_b = covered(a), covered(b)
    union = cell_area[mask_a | mask_b].sum()
    return float(cell_area[mask_a & mask_b].sum() / union) if union > 0 else 0.0


def width_overlap(a: list[Box], b: list[Box]) -> float:
    """IoU of the left-right extents only.

    Used next to IoU for cardiomegaly, which is judged by heart width: a flat box and a
    whole-heart box can both be right.
    """
    def flatten(boxes):
        return [(x0, 0.0, x1, 1.0) for x0, _, x1, _ in boxes]

    return union_iou(flatten(a), flatten(b))


def mean_overlap(boxes: list[Box], others: list[list[Box]], overlap=union_iou) -> float:
    """Average overlap of one set of boxes with each of several others. NaN if there is nothing to compare."""
    return float(np.mean([overlap(boxes, other) for other in others])) if boxes and others else float("nan")


def mean_pairwise_overlap(sets: list[list[Box]], overlap=union_iou) -> float:
    """Average overlap between all pairs, for example between readers. NaN with fewer than two sets."""
    pairs = [overlap(a, b) for a, b in combinations(sets, 2)]
    return float(np.mean(pairs)) if pairs else float("nan")
