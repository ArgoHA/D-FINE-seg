"""`Visualizer` - the public drawing entry point (`from dfine_seg import Visualizer`).

Synthetic arrays only: no weights, no model build. What is pinned here is the contract the
API promises - construction off a wrapper, one call for every task, and the guards that turn
the two easy mistakes (a result list, a 4-channel stack) into readable errors.
"""

import numpy as np
import pytest
import torch

from dfine_seg import Visualizer
from dfine_seg.viz import classes_from_model, overlay_sem_seg


class _Wrapper:
    """Stand-in for a wrapper from `load_model`; graph artifacts have no `n_outputs`."""

    def __init__(self, names=None, n_outputs=None, sem_seg=False):
        self.names = names
        if n_outputs is not None:
            self.n_outputs = n_outputs
        self.sem_seg = sem_seg


def _img(h=64, w=64):
    return np.full((h, w, 3), 40, dtype=np.uint8)


def _boxes(labels=(0,)):
    return {
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]] * len(labels)),
        "scores": torch.tensor([0.9] * len(labels)),
        "labels": torch.tensor(list(labels), dtype=torch.int64),
    }


# ── construction ────────────────────────────────────────────────────────
def test_classes_from_model_prefers_the_larger_source():
    assert classes_from_model(_Wrapper({0: "a", 1: "b"}, n_outputs=80)) == (80, {0: "a", 1: "b"})
    assert classes_from_model(_Wrapper({0: "a", 3: "d"})) == (4, {0: "a", 3: "d"})  # names only
    assert classes_from_model(_Wrapper()) == (0, {})  # nothing knowable


def test_init_reads_the_model():
    vis = Visualizer(_Wrapper({0: "cat", 1: "dog"}, n_outputs=2))
    assert vis.n_classes == 2
    assert vis.class_names == {0: "cat", 1: "dog"}


def test_init_falls_back_to_coco_when_nothing_is_knowable():
    assert Visualizer(_Wrapper()).n_classes == 80


def test_sem_seg_tensor_count_is_not_a_class_count():
    # sem_seg wrappers set n_outputs=1 for their single fused-argmax tensor; the palette must
    # not collapse to one colour, so the count falls back to names / the Visualizer default.
    assert classes_from_model(_Wrapper(n_outputs=1, sem_seg=True)) == (0, {})
    assert Visualizer(_Wrapper(n_outputs=1, sem_seg=True)).n_classes == 80
    assert classes_from_model(_Wrapper({0: "road"}, n_outputs=1, sem_seg=True)) == (1, {0: "road"})


def test_sem_seg_wrapper_does_not_collapse_the_palette():
    img, vis = _img(), Visualizer(_Wrapper(n_outputs=1, sem_seg=True))
    label_map = np.zeros((64, 64), dtype=np.uint8)
    label_map[:, 32:] = 1  # class 1 would render black on a one-colour palette
    out = vis(img, {"sem_seg": torch.from_numpy(label_map)})
    assert not np.array_equal(out[:, :32], out[:, 32:])


def test_init_accepts_an_int_and_the_legacy_keywords():
    assert Visualizer(3).n_classes == 3
    vis = Visualizer(n_classes=2, class_names={0: "a", 1: "b"})  # every in-repo call site
    assert (vis.n_classes, vis.class_names[1]) == (2, "b")


def test_colors_start_blue_and_end_violet():
    colors = Visualizer(5).colors  # BGR
    b, g, r = colors[0]
    assert b > g > r  # logo blue
    assert colors[3][2] > max(colors[3][:2])  # red before the wrap
    b, g, r = colors[-1]
    assert b > r > g  # violet
    assert Visualizer(1).colors[0] == colors[0]  # one class is blue, not the red end


# ── boxes / masks ───────────────────────────────────────────────────────
def test_draw_returns_a_copy():
    img, vis = _img(), Visualizer(1)
    out = vis(img, _boxes())
    assert out is not img and not np.array_equal(out, img)
    assert img.max() == 40  # input untouched
    assert out.shape == img.shape and out.dtype == np.uint8


def test_empty_result_is_an_unchanged_copy():
    img = _img()
    out = Visualizer(1)(img, {"boxes": [], "scores": [], "labels": []})
    assert out is not img and np.array_equal(out, img)


def test_masks_are_drawn():
    img = _img()
    res = _boxes()
    res["masks"] = torch.zeros(1, 64, 64)
    res["masks"][0, 50:60, 50:60] = 1.0  # outside the box, so only the mask can paint it
    out = Visualizer(1)(img, res)
    assert not np.array_equal(out[50:60, 50:60], img[50:60, 50:60])


def test_minimize_skips_the_text():
    img, vis = _img(), Visualizer(1, class_names={0: "an intentionally long class name"})
    assert not np.array_equal(vis(img, _boxes()), vis(img, _boxes(), minimize=True))


# ── sem_seg ─────────────────────────────────────────────────────────────
def test_sem_seg_dispatch_leaves_ignore_pixels_alone():
    img = _img()
    label_map = np.full((64, 64), 255, dtype=np.uint8)  # ignore_index
    label_map[:32] = 1
    out = Visualizer(3)(img, {"sem_seg": torch.from_numpy(label_map)}, legend=False)
    assert not np.array_equal(out[:32], img[:32])
    assert np.array_equal(out[32:], img[32:])


def test_palette_is_built_once():
    vis = Visualizer(3)
    assert vis.palette is vis.palette and vis.palette.shape == (256, 3)


def _sem_seg_map(h=360, w=640):
    label_map = np.zeros((h, w), dtype=np.uint8)
    label_map[:, w // 2 :] = 2
    return label_map


def test_sem_seg_legend_is_drawn_top_left():
    img, vis, label_map = _img(360, 640), Visualizer(3), _sem_seg_map()
    plain = overlay_sem_seg(img, label_map, vis.palette)
    out = vis(img, {"sem_seg": torch.from_numpy(label_map)})
    changed = np.argwhere((out != plain).any(-1))
    assert len(changed) and changed.max(0).tolist() < [360 * 2 // 3, 640 // 3]  # a corner key
    assert np.array_equal(vis(img, {"sem_seg": label_map}, legend=False), plain)
    assert np.array_equal(vis(img, {"sem_seg": label_map}, minimize=True), plain)


def test_sem_seg_legend_skips_speckle():
    vis, label_map = Visualizer(3), _sem_seg_map()
    speckled = label_map.copy()
    speckled[200, 200] = 1  # one pixel of class 1: noise, not a class worth a legend row
    out = vis(_img(360, 640), {"sem_seg": speckled})
    assert np.array_equal(out[:150, :150], vis(_img(360, 640), {"sem_seg": label_map})[:150, :150])


@pytest.mark.parametrize("fill", [255, 1])  # all ignore: nothing to key; one class: one row
def test_sem_seg_legend_edge_maps(fill):
    img, vis = _img(360, 640), Visualizer(3)
    res = {"sem_seg": np.full((360, 640), fill, dtype=np.uint8)}
    assert np.array_equal(vis(img, res), vis(img, res, legend=False)) == (fill == 255)


# ── guards ──────────────────────────────────────────────────────────────
def test_a_result_list_names_the_fix():
    with pytest.raises(TypeError, match=r"model\(img\)\[0\]"):
        Visualizer(1)(_img(), [_boxes()])


def test_extra_channels_name_the_fix():
    stack = np.zeros((64, 64, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match=r"img\[:, :, :3\]"):
        Visualizer(1)(stack, _boxes())
