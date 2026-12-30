import numpy as np
import pytest

from boxtrust.geometry import (
    centre_crop_to_full,
    mean_overlap,
    mean_pairwise_overlap,
    union_iou,
    width_overlap,
)

LEFT_HALF = [(0, 0, .5, 1)]


@pytest.mark.parametrize("width,height,square", [
    (200, 100, (.25, 0, .75, 1)), (100, 200, (0, .25, 1, .75)), (90, 90, (0, 0, 1, 1))])
def test_centre_crop_to_full(width, height, square):
    assert centre_crop_to_full((0, 0, 1, 1), width, height) == pytest.approx(square)
    assert centre_crop_to_full((.5, .5, .5, .5), width, height) == pytest.approx((.5,) * 4)


def test_union_iou_hand_values():
    assert union_iou(LEFT_HALF, LEFT_HALF) == pytest.approx(1)
    assert union_iou(LEFT_HALF, [(.5, 0, 1, 1)]) == 0
    assert union_iou(LEFT_HALF, [(.25, 0, .75, 1)]) == pytest.approx(1 / 3)
    assert union_iou(LEFT_HALF * 2, LEFT_HALF) == pytest.approx(1)  # duplicates are not counted twice
    assert union_iou([(0, 0, .5, .5), (.5, .5, 1, 1)], [(0, 0, 1, 1)]) == pytest.approx(.5)
    assert union_iou([], LEFT_HALF) == 0


def test_union_iou_matches_pixel_counting():
    rng = np.random.default_rng(0)
    for _ in range(20):
        box_sets, masks = [], []
        for _ in range(2):
            corners = np.sort(rng.integers(0, 41, (3, 2, 2)), axis=1)
            boxes = [(x0, y0, x1, y1) for (x0, y0), (x1, y1) in corners if x1 > x0 and y1 > y0]
            mask = np.zeros((40, 40), bool)
            for x0, y0, x1, y1 in boxes:
                mask[x0:x1, y0:y1] = True
            box_sets.append(boxes)
            masks.append(mask)
        expected = (masks[0] & masks[1]).sum() / max(1, (masks[0] | masks[1]).sum())
        assert union_iou(*box_sets) == pytest.approx(expected)


def test_width_overlap_ignores_height():
    whole_heart, flat = [(0, 0, 1000, 800)], [(0, 300, 1000, 500)]
    assert union_iou(whole_heart, flat) == pytest.approx(.25)
    assert width_overlap(whole_heart, flat) == pytest.approx(1)
    assert width_overlap(whole_heart, [(500, 0, 1500, 800)]) == pytest.approx(1 / 3)


def test_mean_overlaps():
    right_half = [(.5, 0, 1, 1)]
    assert mean_overlap(LEFT_HALF, [LEFT_HALF, right_half]) == pytest.approx(.5)
    assert mean_pairwise_overlap([LEFT_HALF, LEFT_HALF, right_half]) == pytest.approx(1 / 3)
    assert np.isnan(mean_overlap([], [LEFT_HALF])) and np.isnan(mean_overlap(LEFT_HALF, []))
    assert np.isnan(mean_pairwise_overlap([LEFT_HALF]))
