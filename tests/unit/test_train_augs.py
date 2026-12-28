"""Opt-in training augs: photometric and the multiscale range.

Each knob is off by default and must then leave the pipeline unchanged. The epoch schedule
goes through shared-memory flags, which persistent dataloader workers must see.
"""

import random

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from dfine_seg.dl.dataset import CustomDataset, Loader, multiscale_size
from dfine_seg.dl.train import close_augs
from dfine_seg.dl.utils import seed_worker

H, W = 60, 80
BOXES = {"a": (10, 10, 30, 40), "b": (40, 20, 70, 50)}  # abs xyxy, one object per image


def _cfg(root, task="kpts", mosaic=0.0, **augs):
    return OmegaConf.create(
        {
            "task": task,
            "train": {
                "in_channels": 3,
                "keep_ratio": False,
                "use_one_class": False,
                "coco_dataset": False,
                "debug_img_path": str(root / "debug"),
                "label_to_name": {0: "obj"},
                "kpts": {"shape": [2, 3], "flip_idx": [1, 0]},
                "sem_seg": {"ignore_index": 255},
                "mosaic_augs": {
                    "mosaic_prob": mosaic,
                    "mosaic_scale": [0.5, 1.5],
                    "degrees": 0.0,
                    "translate": 0.2,
                    "shear": 2.0,
                },
                "augs": {
                    "rotation_degree": 0,
                    "rotation_p": 0,
                    "multiscale_prob": 0,
                    "scale_jitter": None,
                    "rotate_90": 0,
                    "left_right_flip": 0.5,
                    "up_down_flip": 0,
                    "to_gray": 0,
                    "blur": 0,
                    "gamma": 0,
                    "brightness": 0,
                    "noise": 0,
                    "coarse_dropout": 0,
                    **augs,
                },
            },
        }
    )


@pytest.fixture
def root(tmp_path):
    """a.jpg black, b.jpg white; each holds one object with two keypoints inside its box."""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for name, value in (("a", 0), ("b", 255)):
        cv2.imwrite(str(tmp_path / "images" / f"{name}.jpg"), np.full((H, W, 3), value, np.uint8))
        x1, y1, x2, y2 = BOXES[name]
        box = f"{(x1 + x2) / 2 / W} {(y1 + y2) / 2 / H} {(x2 - x1) / W} {(y2 - y1) / H}"
        pts = f"{(x1 + 2) / W} {(y1 + 2) / H} 2 {(x2 - 2) / W} {(y2 - 2) / H} 1"
        (tmp_path / "labels" / f"{name}.txt").write_text(f"0 {box} {pts}\n")
    pd.DataFrame(["a.jpg", "b.jpg"]).to_csv(tmp_path / "train.csv", header=False, index=False)
    pd.DataFrame(["a.jpg"]).to_csv(tmp_path / "val.csv", header=False, index=False)
    return tmp_path


def _dataset(root, cfg, size=(64, 64), names=("a.jpg", "b.jpg")):
    return CustomDataset(size, root, pd.DataFrame(list(names)), False, "train", cfg)


def _draw(ds, n=6, seed=0):
    random.seed(seed)
    for t in (ds.transform, ds.mosaic_transform):  # albumentations has its own RNG
        t.set_random_seed(seed)
    return [ds[i % len(ds)] for i in range(n)]


def test_workers_draw_different_augs_and_follow_the_seed(root):
    ds = _dataset(root, _cfg(root), names=("a.jpg",) * 32)

    def flips(seed):
        torch.manual_seed(seed)
        loader = torch.utils.data.DataLoader(
            ds, num_workers=2, worker_init_fn=seed_worker, collate_fn=lambda b: b[0][2][0, 0].item()
        )
        return [round(x, 3) for x in loader]

    first = flips(0)
    assert len(set(first)) == 2  # flipped and not flipped
    assert first[::2] != first[1::2]  # worker 0 vs worker 1
    assert first == flips(0) and first != flips(1)


# ── off = unchanged ──────────────────────────────────────────────────────


def test_defaults_match_a_config_without_the_new_keys(root):
    """Old configs (no new keys) and the template defaults must give identical samples."""
    new_keys = {"photometric": 0.0}
    old = _draw(_dataset(root, _cfg(root, mosaic=0.5)))
    new = _draw(_dataset(root, _cfg(root, mosaic=0.5, multiscale_range=None, **new_keys)))
    for o, n in zip(old, new):
        for a, b in zip(o, n):
            if isinstance(a, torch.Tensor):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    ds = _dataset(root, _cfg(root, **new_keys))
    assert not any(isinstance(t, A.ColorJitter) for t in ds.transform.transforms)
    assert not any(isinstance(t, A.ColorJitter) for t in ds.mosaic_transform.transforms)


# ── photometric ──────────────────────────────────────────────────────────


def test_photometric_reaches_mosaic_and_single_samples(root):
    ds = _dataset(root, _cfg(root, photometric=0.5))
    for t in (ds.transform, ds.mosaic_transform):
        jitter = [x for x in t.transforms if isinstance(x, A.ColorJitter)]
        assert len(jitter) == 1 and jitter[0].p == 0.5
    with pytest.raises(ValueError, match="3-channel"):
        cfg = _cfg(root, photometric=0.5)
        cfg.train.in_channels = 4
        _dataset(root, cfg)


# ── multiscale range ─────────────────────────────────────────────────────


def test_multiscale_size():
    assert multiscale_size(640, 640, 800) == (800, 800)
    assert multiscale_size(640, 640, 480) == (480, 480)
    assert multiscale_size(480, 640, 800) == (608, 800)  # long side exact, short side ~ aspect


def _loader(root, img_size=(64, 64), **augs):
    return Loader(root, img_size, batch_size=2, num_workers=0, cfg=_cfg(root, **augs))


def test_multiscale_range_resizes_batch_with_targets(root):
    loader = _loader(root, img_size=(640, 640), multiscale_prob=1.0, multiscale_range=[480, 800])
    ds = loader._make_dataset("train")
    batch = [ds[0], ds[1]]
    sizes = set()
    for _ in range(60):
        images, targets, _ = loader.train_collate_fn(batch)
        assert images.shape[2] == images.shape[3]
        sizes.add(images.shape[2])
        for t, item in zip(targets, batch):  # normalized targets need no rescale
            torch.testing.assert_close(t["boxes"], item[2])
            torch.testing.assert_close(t["kpts"], item[7])
    assert sizes == set(range(480, 801, 32))


@pytest.mark.parametrize("bad", [[500, 800], [800, 480], [0, 64]])
def test_multiscale_range_validated(root, bad):
    with pytest.raises(ValueError, match="multiscale_range"):
        _loader(root, multiscale_range=bad)


# ── epoch schedule through shared memory ─────────────────────────────────


def test_close_augs_schedule(root):
    loader = _loader(root, mosaic=0.5, multiscale_prob=0.5)
    ds = loader._make_dataset("train")
    close_augs(ds, loader, epoch=7, epochs=10, no_mosaic_epochs=2)
    assert (ds.mosaic_prob, loader.multiscale_prob) == pytest.approx((0.5, 0.5))
    close_augs(ds, loader, epoch=8, epochs=10, no_mosaic_epochs=2)
    assert (ds.mosaic_prob, loader.multiscale_prob) == (0.0, 0.0)
    # mosaic off from the start: multiscale still closes for the clean epochs
    loader = _loader(root, multiscale_prob=0.5)
    close_augs(loader._make_dataset("train"), loader, epoch=8, epochs=10, no_mosaic_epochs=2)
    assert loader.multiscale_prob == 0.0


def test_persistent_workers_see_closed_multiscale(root):
    cfg = _cfg(root, multiscale_prob=1.0, multiscale_range=[96, 128])
    loader = Loader(root, (64, 64), batch_size=2, num_workers=1, cfg=cfg)
    train_loader = loader.build_dataloaders()[0]
    assert train_loader.persistent_workers

    def sizes():
        return {images.shape[-1] for images, _, _ in train_loader}

    assert sizes() <= {96, 128}
    close_augs(train_loader.dataset, loader, 2, 2, no_mosaic_epochs=1)
    assert sizes() == {64}
