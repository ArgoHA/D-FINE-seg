"""Tiled (SAHI-style) training and inference: the tile grid, the per-task merge, `dfine tile`
(label cropping, the tiles folder training reads) and the Tiler on top of the inference
wrappers."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from dfine_seg.dl.utils import tiling_meta, train_data_path
from dfine_seg.etl.tile import crop_labels, cut_coco, cut_sem, cut_yolo
from dfine_seg.infer.tiler import Tiler, merge_tiles, tile_windows


@pytest.mark.parametrize(
    "h, w", [(1050, 1400), (1080, 1920), (640, 640), (641, 1281), (3000, 4000)]
)
@pytest.mark.parametrize("overlap", [0.0, 0.2, 0.5])
def test_grid_covers_image_with_equal_tiles_and_overlap(h, w, overlap):
    wins = np.array(tile_windows(h, w, (640, 640), overlap))
    assert (wins[:, 2] - wins[:, 0] == 640).all() and (wins[:, 3] - wins[:, 1] == 640).all()
    assert wins[:, :2].min() == 0 and wins[:, 2].max() == w and wins[:, 3].max() == h
    covered = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in wins:
        covered[y0:y1, x0:x1] = True
    assert covered.all()
    step = round(640 * (1 - overlap))
    for axis, side in ((0, w), (1, h)):  # fewest tiles sharing >= overlap, evenly spaced
        gaps = np.diff(sorted(set(wins[:, axis])))
        assert len(gaps) == -(-(side - 640) // step)
        assert (gaps <= step).all() and (len(gaps) < 2 or np.ptp(gaps) <= 1)


def test_grid_small_side_and_examples():
    assert tile_windows(500, 300, 640, 0.2) == [(0, 0, 300, 500)]  # one tile spanning the image
    # 1400 wide: step 512 -> 3 tiles, spread evenly to end at 1400
    assert [w[0] for w in tile_windows(640, 1400, 640, 0.2)] == [0, 380, 760]
    assert tile_windows(500, 1400, (640, 640), 0.2)[0] == (0, 0, 640, 500)


def _det(boxes, labels, scores, **extra):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "scores": torch.tensor(scores, dtype=torch.float32),
        **extra,
    }


def test_merge_detect_suppresses_cross_tile_duplicates_only():
    windows = [(0, 0, 100, 100), (80, 0, 180, 100)]  # inner edges: x=100 of tile 0, x=80 of 1
    # object at x 85..95 seen whole in both tiles; object at x 95..110 cut by tile 0's edge;
    # two neighbours at y 60..76 (x 82..96 in tile 0, x 88..96 in tile 1), one inside the other
    t0 = _det([[85, 10, 95, 20], [95, 30, 100, 40], [10, 10, 30, 30], [12, 12, 30, 30],
               [82, 60, 96, 76]], [0, 0, 0, 0, 0], [0.9, 0.95, 0.8, 0.7, 0.9])  # fmt: skip
    t1 = _det([[5, 10, 15, 20], [15, 30, 30, 40], [5, 10, 15, 20], [8, 64, 16, 72]],
              [0, 0, 1, 0], [0.8, 0.9, 0.5, 0.6])  # fmt: skip
    out = merge_tiles([t0, t1], windows, (100, 180))
    got = {(tuple(b.tolist()), int(lb)) for b, lb in zip(out["boxes"], out["labels"])}
    assert got == {
        ((85.0, 10.0, 95.0, 20.0), 0),  # tile 0 copy wins (0.9 > 0.8)
        ((95.0, 30.0, 110.0, 40.0), 0),  # the whole copy beats the higher-scoring cut one
        ((10.0, 10.0, 30.0, 30.0), 0),  # overlapping same-tile boxes: the model's own call
        ((12.0, 12.0, 30.0, 30.0), 0),
        ((85.0, 10.0, 95.0, 20.0), 1),  # another class at the same place stays
        ((82.0, 60.0, 96.0, 76.0), 0),  # whole neighbours from two tiles: IoU 0.29, both stay
        ((88.0, 64.0, 96.0, 72.0), 0),
    }


def test_merge_kpts_and_masks_follow_their_detection():
    windows = [(0, 0, 4, 4), (2, 0, 6, 4)]
    kp = torch.tensor([[[1.0, 1.0, 0.9, 0.9]]])
    m0, m1 = torch.ones((1, 4, 4), dtype=torch.uint8), torch.full((1, 4, 4), 2, dtype=torch.uint8)
    t0 = _det([[0, 0, 1, 1]], [0], [0.9], kpts=kp, masks=m0)
    t1 = _det([[1, 1, 2, 2]], [0], [0.8], kpts=kp.clone(), masks=m1)
    out = merge_tiles([t0, t1], windows, (4, 6))
    assert out["kpts"][:, 0, :2].tolist() == [[1.0, 1.0], [3.0, 1.0]]
    assert out["masks"].shape == (2, 4, 6)
    assert out["masks"][0, :, :4].eq(1).all() and out["masks"][0, :, 4:].eq(0).all()
    assert out["masks"][1, :, 2:].eq(2).all() and out["masks"][1, :, :2].eq(0).all()


def test_merge_empty_tiles():
    windows = [(0, 0, 4, 4), (2, 0, 6, 4)]
    out = merge_tiles([_det([], [], []), _det([], [], [])], windows, (4, 6))
    assert out["boxes"].shape == (0, 4) and "masks" not in out


def test_merge_sem_seg_cuts_overlap_at_midline():
    windows = tile_windows(10, 26, 10, 0.4)  # x starts 0, 5, 10, 16
    maps = [{"sem_seg": torch.full((10, 10), i, dtype=torch.uint8)} for i in range(len(windows))]
    out = merge_tiles(maps, windows, (10, 26))["sem_seg"]
    # overlaps [5, 10) -> cut at 7, [10, 15) -> 12, [16, 20) -> 18
    assert out[0].tolist() == [0] * 7 + [1] * 5 + [2] * 6 + [3] * 8
    assert (out == out[0]).all()


class _BrightSpots:
    """A fake wrapper that 'detects' the bright pixels of each image it gets."""

    max_batch_size = 2
    names = {0: "spot"}

    def __init__(self):
        self.calls = []

    def __call__(self, x, bgr=True, conf_thresh=None):
        batch = x if isinstance(x, list) else [x]  # a list of tile views, or one tile
        self.calls.append((len(batch), bgr, conf_thresh))
        out = []
        for t in batch:
            ys, xs = np.nonzero(t[..., 0])
            if len(xs) == 0:
                out.append(_det([], [], []))
                continue
            out.append(_det([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], [0], [0.9]))
        return out


def test_tiler_batches_shifts_and_forwards():
    """Tiles go to the model `max_batch_size` at a time, call kwargs pass through, duplicates in
    the overlap merge into one box per object in full-image pixels, and the wrapper's attributes
    read through the Tiler."""
    img = np.zeros((100, 250, 3), np.uint8)
    img[40:50, 90:100] = 255  # whole in tile 1 (x 75..175), cut by tile 0's edge at x 100
    img[10:20, 200:210] = 255
    model = _BrightSpots()
    tiler = Tiler(model, 100, 0.2)
    res = tiler(img, bgr=False, conf_thresh=0.3)[0]
    assert model.calls == [(2, False, 0.3), (1, False, 0.3)]  # 3 tiles, at most 2 per call
    assert sorted(res["boxes"].tolist()) == [[90, 40, 100, 50], [200, 10, 210, 20]]
    assert tiler.names == {0: "spot"} and tiler.batch == 2

    model.calls.clear()
    two = Tiler(model, 100, 0.2, batch=3)([img, img[30:90, 50:140]])  # the second: one tile
    assert [c[0] for c in model.calls] == [3, 1] and len(two) == 2
    assert two[1]["boxes"].tolist() == [[40, 10, 50, 20]]


def test_crop_labels_boxes_polygons_kpts():
    targets = np.float32([[0, 10, 10, 30, 30], [1, 90, 10, 140, 30], [2, 95, 50, 105, 60]])
    polys = [[], [np.float32([[90, 10], [140, 10], [140, 30], [90, 30]])], []]
    kpts = np.zeros((3, 1, 3), np.float32)
    kpts[:, 0] = [[20, 20, 2], [130, 20, 2], [100, 55, 1]]
    win = (0, 0, 100, 100)
    t, p, k, a = crop_labels(win, targets, polys, kpts, np.float32([1, 2, 3]))
    # box 2 keeps 5 of 10 px width (50% visible); box 1 keeps 10 of 50 (20%)
    assert t[:, 0].tolist() == [0, 1, 2] and a.tolist() == [1, 2, 3]
    assert t[1, 1:].tolist() == [90, 10, 100, 30]  # rebuilt from the clipped polygon
    assert len(p[1]) == 1 and p[1][0][:, 0].max() == 100
    assert k[1, 0].tolist() == [0, 0, 0]  # outside the tile -> v=0
    assert k[0, 0].tolist() == [20, 20, 2] and k[2, 0].tolist() == [100, 55, 1]

    t, p, k, _ = crop_labels((96, 0, 196, 100), targets, polys, kpts, None)
    # box 0 is outside; box 2 keeps 9 of 10 px; box 1 the polygon part x 96..140
    assert t[:, 0].tolist() == [1, 2] and t[0, 1:].tolist() == [0, 10, 44, 30]
    assert k[0, 0].tolist() == [34, 20, 2]

    t, *_ = crop_labels((0, 0, 91, 100), targets, polys, kpts, None)
    assert t[:, 0].tolist() == [0]  # box 1 keeps 1 of 50 px (< 10%): background in this tile


def test_tiler_one_tile_per_call_for_own_shape_letterbox_and_validates():
    """rect + keep_ratio letterboxes each tile to its own shape: the batched path can't stack
    them, so tiles go one per call unless `batch` says otherwise."""
    model = _BrightSpots()
    model.rect = model.keep_ratio = True
    assert Tiler(model, 100).batch == 1 and Tiler(model, 100, batch=4).batch == 4
    model.keep_ratio = False
    assert Tiler(model, 100).batch == 2
    for size, overlap in ((0, 0.2), (100, 1.0), (100, 20)):
        with pytest.raises(ValueError, match="overlap"):
            Tiler(model, size, overlap)


def test_tiling_config():
    """train.tiling -> the Tiler arguments the commands wrap their model with; off -> None."""
    cfg = OmegaConf.create({"train": {"tiling": {"size": 640, "overlap": 0.25}}})
    assert tiling_meta(cfg) == {"size": [640, 640], "overlap": 0.25}
    t = Tiler(_BrightSpots(), **tiling_meta(cfg))
    assert (t.size, t.overlap) == ([640, 640], 0.25)
    off = OmegaConf.create({"train": {"tiling": {"size": None, "overlap": 0.2}}})
    assert tiling_meta(off) is None
    with pytest.raises(ValueError, match="overlap"):
        tiling_meta(OmegaConf.create({"train": {"tiling": {"size": 64, "overlap": 1.0}}}))


def _det_cfg(tmp_path, task="detect"):
    return OmegaConf.create(
        {
            "task": task,
            "train": {
                "in_channels": 3,
                "keep_ratio": False,
                "use_one_class": False,
                "debug_img_path": str(tmp_path / "debug"),
                "label_to_name": {0: "a", 1: "b"},
                "tiling": {"size": None, "overlap": 0.25},
                "sem_seg": {"ignore_index": 255},
                "mosaic_augs": {
                    "mosaic_prob": 0.0,
                    "mosaic_scale": [0.5, 1.5],
                    "degrees": 0.0,
                    "translate": 0.2,
                    "shear": 2.0,
                },
                "augs": {"multiscale_prob": 0.0, "scale_jitter": None},
            },
        }
    )


def _source(tmp_path, labels: dict):
    """A 64x160 and a 40x50 random image, with YOLO label text per image stem."""
    rng = np.random.default_rng(0)
    src = tmp_path / "src"
    for d in ("images", "labels"):
        (src / d).mkdir(parents=True)
    for name, hw in (("a.png", (64, 160)), ("b.png", (40, 50))):
        cv2.imwrite(str(src / "images" / name), rng.integers(0, 255, (*hw, 3), np.uint8))
    for stem, text in labels.items():
        (src / "labels" / f"{stem}.txt").write_text(text)
    dst = tmp_path / "dst"
    for d in ("images", "labels"):
        (dst / d).mkdir(parents=True)
    return src, dst


def test_tile_cuts_images_losslessly_on_the_inference_grid(tmp_path):
    src, dst = _source(tmp_path, {})
    names = cut_yolo("a.png", src, dst, (64, 64), 0.25, None)
    assert names == ["a_0_0.png", "a_48_0.png", "a_96_0.png"]  # tile_windows: step 48
    full = cv2.imread(str(src / "images" / "a.png"))
    for name, x0 in zip(names, (0, 48, 96)):
        assert np.array_equal(cv2.imread(str(dst / "images" / name)), full[:, x0 : x0 + 64])
    assert cut_yolo("b.png", src, dst, (64, 64), 0.25, None) == ["b_0_0.png"]  # smaller: whole
    assert not any((dst / "labels").iterdir())  # no labels: background tiles, no files


@pytest.mark.parametrize("kind", ["detect", "segment", "kpts"])
def test_tile_writes_yolo_labels_as_crop_labels(tmp_path, kind):
    """Each tile's label file parses back to crop_labels of the full-image labels (what training
    on that tile sees), to the 6 decimals of the text format."""
    from dfine_seg.dl.dataset import parse_yolo_label_file, parse_yolo_pose_file

    line = {  # one object at x 90..120, y 20..40 of a.png (160x64)
        "detect": "1 0.65625 0.46875 0.1875 0.3125",
        "segment": "1 0.5625 0.3125 0.75 0.3125 0.75 0.625 0.5625 0.625",
        "kpts": "1 0.65625 0.46875 0.1875 0.3125 0.6875 0.5 2 0.59375 0.5 1",
    }[kind]
    kpt_shape = (2, 3) if kind == "kpts" else None
    src, dst = _source(tmp_path, {"a": line + "\n"})
    cut_yolo("a.png", src, dst, (64, 64), 0.25, kpt_shape)
    targets = np.float32([[1, 90, 20, 120, 40]])
    polys = (
        [[np.float32([[90, 20], [120, 20], [120, 40], [90, 40]])]] if kind == "segment" else [[]]
    )
    kpts = np.float32([[[110, 32, 2], [95, 32, 1]]]) if kpt_shape else None
    for x0, n in ((0, 0), (48, 1), (96, 1)):  # the first tile misses the object
        lab = dst / "labels" / f"a_{x0}_0.txt"
        t, p, k, _ = crop_labels((x0, 0, x0 + 64, 64), targets, polys, kpts, None)
        assert len(t) == n and lab.exists() == bool(n)
        if not n:
            continue
        if kpt_shape:
            boxes, kp = parse_yolo_pose_file(lab, kpt_shape)
            assert np.allclose(kp * np.float32([64, 64, 1]), k, atol=1e-3)
        else:
            boxes, parts = parse_yolo_label_file(lab)
            if kind == "segment":
                assert np.allclose(parts[0][0] * 64, p[0][0], atol=1e-3)
        xyxy = np.concatenate(
            [boxes[:, 1:3] - boxes[:, 3:5] / 2, boxes[:, 1:3] + boxes[:, 3:5] / 2], 1
        )
        assert boxes[0, 0] == 1 and np.allclose(xyxy * 64, t[:, 1:], atol=1e-3)


def test_tile_writes_coco_and_sem_seg(tmp_path):
    src, dst = _source(tmp_path, {})
    entry = {
        "file_name": "a.png",
        "targets": np.float32([[1, 90, 20, 120, 40]]),
        "polys_abs": [[np.float32([[90, 20], [120, 20], [120, 40], [90, 40]])]],
    }
    out = cut_coco(entry, src, dst, (64, 64), 0.25, cat_ids=[3, 7])
    assert [im["file_name"] for im, _ in out] == ["a_0_0.png", "a_48_0.png", "a_96_0.png"]
    assert out[0][1] == []
    ann = out[2][1][0]  # tile x 96..160 sees x 0..24 of the object
    assert ann["category_id"] == 7 and ann["bbox"] == [0.0, 20.0, 24.0, 20.0]
    assert ann["area"] == 480.0 and len(ann["segmentation"][0]) == 8

    mask = np.zeros((64, 160), np.uint8)
    mask[:, 100:] = 1
    cv2.imwrite(str(src / "labels" / "a.png"), mask)
    assert cut_sem("a.png", src, dst, (64, 64), 0.25)[2] == "a_96_0.png"
    tile = cv2.imread(str(dst / "labels" / "a_96_0.png"), cv2.IMREAD_GRAYSCALE)
    assert tile[0].tolist() == [0] * 4 + [1] * 60


def test_tile_coco_kpts_and_npy_inputs(tmp_path):
    """COCO keypoints move into tile pixels and keep the whole instance's area (the OKS scale);
    .npy inputs (RGB + extras) are cut into .npy tiles."""
    src, dst = _source(tmp_path, {})
    arr = np.random.default_rng(1).integers(0, 255, (64, 160, 4), np.uint8)
    np.save(src / "images" / "c.npy", arr)
    kp = np.float32([[[110, 30, 2], [92, 30, 1]]])
    entry = {"file_name": "c.npy", "targets": np.float32([[0, 90, 20, 120, 40]]),
             "polys_abs": [[]], "kpts_abs": kp, "areas": np.float32([999])}  # fmt: skip
    out = cut_coco(entry, src, dst, (64, 64), 0.25, cat_ids=[1, 2])
    assert [im["file_name"] for im, _ in out] == ["c_0_0.npy", "c_48_0.npy", "c_96_0.npy"]
    assert np.array_equal(np.load(dst / "images" / "c_96_0.npy"), arr[:, 96:])
    ann = out[2][1][0]  # tile x 96..160: the second point (x 92) is outside
    assert ann["area"] == 999 and ann["num_keypoints"] == 1
    assert ann["keypoints"] == [14.0, 30.0, 2.0, 0.0, 0.0, 0.0]


def test_tile_command_and_training_data_path(tmp_path):
    """`dfine tile` writes <data_path>/tiles_<h>x<w> (replacing a previous cut); training reads it
    while train.tiling is set and refuses a missing or differently cut folder."""
    from dfine_seg.dl.dataset import CustomDataset
    from dfine_seg.etl.tile import main

    src, _ = _source(tmp_path, {"a": "1 0.65625 0.46875 0.1875 0.3125\n"})
    pd.DataFrame(["a.png"]).to_csv(src / "train.csv", header=False, index=False)
    pd.DataFrame(["b.png"]).to_csv(src / "val.csv", header=False, index=False)
    cfg = _det_cfg(tmp_path)
    cfg.train.data_path, cfg.train.num_workers, cfg.train.coco_dataset = str(src), 0, False
    cfg.train.kpts = {"shape": [1, 3]}
    assert train_data_path(cfg) == src  # tiling off: the dataset itself
    cfg.train.tiling.size = 64
    with pytest.raises(FileNotFoundError, match="dfine tile"):
        train_data_path(cfg)
    main(cfg)
    tiles = src / "tiles_64x64"
    assert train_data_path(cfg) == tiles
    assert json.loads((tiles / "tiles.json").read_text())["tiles"] == {"train": 3, "val": 1}
    assert pd.read_csv(tiles / "train.csv", header=None)[0].tolist()[1] == "a_48_0.png"
    ds = CustomDataset((64, 64), tiles, pd.read_csv(tiles / "train.csv", header=None), False,
                       "val", cfg)  # fmt: skip
    assert len(ds) == 3 and ds[2][1].tolist() == [1]  # an ordinary dataset of tiles

    (tiles / "stale.png").touch()
    main(cfg)  # a re-cut replaces the folder
    assert not (tiles / "stale.png").exists()
    cfg.train.tiling.overlap = 0.5
    with pytest.raises(ValueError, match="re-run"):
        train_data_path(cfg)
    (tiles / "tiles.json").unlink()  # a cut that stopped midway: unusable, but ours to replace
    with pytest.raises(FileNotFoundError):
        train_data_path(cfg)
    main(cfg)
    assert train_data_path(cfg) == tiles
    for marker in ("tiles.json", ".dfine_tile"):
        (tiles / marker).unlink()
    with pytest.raises(FileExistsError):  # no marker: not ours to delete
        main(cfg)


def test_image_cache_matches_decoding(tmp_path):
    """train.cache_images: samples equal the decoding path; images and masks are decoded once into
    .npy under <data>/.image_cache, memory-mapped after, rebuilt when the source is newer."""
    import os

    from dfine_seg.dl.dataset import CustomDataset, SemSegDataset, cached_read

    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.png"), rng.integers(0, 255, (64, 160, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "labels" / "a.png"), rng.integers(0, 2, (64, 160), np.uint8))
    (tmp_path / "labels" / "a.txt").write_text("1 0.6875 0.46875 0.125 0.3125\n")
    split = pd.DataFrame(["a.png"])
    for task, make, size in [("detect", CustomDataset, 32), ("sem_seg", SemSegDataset, 64)]:
        cfg = _det_cfg(tmp_path, task=task)
        plain = make((size, size), tmp_path, split, False, "val", cfg)
        cfg.train.cache_images = True
        cached = make((size, size), tmp_path, split, False, "val", cfg)
        assert cached.image_cache and not plain.image_cache
        for _ in range(2):  # first pass writes the cache, second reads it
            for a, b in zip(plain[0], cached[0]):
                assert torch.equal(a, b) if torch.is_tensor(a) else a == b
    npy = tmp_path / ".image_cache" / "images" / "a.png.npy"
    assert npy.exists() and (tmp_path / ".image_cache" / "labels" / "a.png.npy").exists()

    calls = []
    read = lambda p: calls.append(p) or np.ones((2, 2), np.uint8)  # noqa: E731
    src = tmp_path / "images" / "a.png"
    assert isinstance(cached_read(src, tmp_path, read), np.memmap) and not calls
    os.utime(src, (npy.stat().st_mtime + 10,) * 2)  # source replaced after the cache was written
    assert cached_read(src, tmp_path, read).sum() == 4 and calls == [src]
