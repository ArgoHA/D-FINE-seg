"""Pin the export parity metrics: what each one catches that the others miss."""

import math

import torch

from dfine_seg.dl.export import _box_iou_matched, _cosine, _max_abs_diff

SCORES = torch.tensor([[0.95, 0.8, 0.4, 0.1]])
LABELS = torch.tensor([[0, 1, 0, 1]])
BOXES = torch.tensor([[[0, 0, 10, 10], [20, 20, 40, 40], [5, 5, 9, 9], [50, 50, 60, 60]]]).float()
REF = (LABELS, BOXES, SCORES)


def test_max_abs_diff_sees_a_uniform_rescale_that_cosine_misses():
    halved = SCORES * 0.5
    assert _cosine(SCORES, halved) > 0.9999  # cosine is scale-invariant
    assert _max_abs_diff(SCORES, halved) > 0.4
    assert _max_abs_diff(SCORES, SCORES.flip(-1)) == 0  # sorted: output order does not matter


def test_box_iou_matched_is_order_free_and_sees_box_and_label_errors():
    perm = [3, 1, 0, 2]
    assert _box_iou_matched(REF, LABELS[:, perm], BOXES[:, perm]) == 1.0
    shifted = BOXES.clone()
    shifted[0, 0] += 5  # first confident box moved by half its size
    assert _box_iou_matched(REF, LABELS, shifted) < 0.7
    swapped = LABELS.clone()
    swapped[0, :2] = swapped[0, :2].flip(0)  # right boxes, wrong classes
    assert _box_iou_matched(REF, swapped, BOXES) < 0.1


def test_box_iou_matched_is_nan_without_a_confident_box():
    low = (LABELS, BOXES, SCORES * 0.4)  # every score under 0.5
    assert math.isnan(_box_iou_matched(low, LABELS, BOXES))
