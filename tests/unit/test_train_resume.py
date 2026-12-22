"""train.resume: a run stopped mid-epoch and resumed ends exactly like an uninterrupted one.

Exact on CPU with num_workers=0 and only the augs that draw from python `random` (mosaic,
multiscale): albumentations seeds its own RNG from the OS, so its augs stay off here.
"""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from dfine_seg.dl import train as train_mod
from dfine_seg.dl.resuming import RESUME_FILE
from dfine_seg.dl.train import Trainer, _run_training, training_optimizer
from dfine_seg.model.dfine import build_model


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = np.random.default_rng(0)
    names = []
    for i in range(8):
        img = rng.integers(0, 80, (64, 64, 3), dtype=np.uint8)
        x1, y1 = rng.integers(4, 30, 2)
        img[y1 : y1 + 24, x1 : x1 + 24] = 220
        cv2.imwrite(str(root / "images" / f"{i}.jpg"), img)
        box = f"{(x1 + 12) / 64} {(y1 + 12) / 64} {24 / 64} {24 / 64}"
        (root / "labels" / f"{i}.txt").write_text(f"0 {box}\n")
        names.append(f"{i}.jpg")
    pd.DataFrame(names[:6]).to_csv(root / "train.csv", header=False, index=False)
    pd.DataFrame(names[6:]).to_csv(root / "val.csv", header=False, index=False)
    return root


def _cfg(tmp_path, data, run, *overrides):
    from hydra import compose, initialize_config_dir

    from dfine_seg.config.resolve import DEFAULT_CONFIG

    no_albumentations = [
        f"train.augs.{k}=0"
        for k in ("rotation_p", "left_right_flip", "to_gray", "blur", "gamma", "brightness")
    ] + ["train.augs.noise=0"]
    with initialize_config_dir(config_dir=str(DEFAULT_CONFIG.parent), version_base=None):
        cfg = compose(
            config_name=DEFAULT_CONFIG.stem,
            overrides=[
                f"train.root={tmp_path}",
                f"train.data_path={data}",
                f"train.path_to_save={tmp_path / run}",
                "model_name=n",
                "train.device=cpu",
                "train.amp_enabled=False",
                "train.pretrained_model_path=null",
                "train.img_size=[320,320]",  # Nano needs >= 300 encoder tokens (num_queries)
                "train.batch_size=2",
                "train.b_accum_steps=2",  # 3 batches: one full window + a trailing partial step
                "train.epochs=4",
                "train.num_workers=0",
                "train.to_visualize_eval=False",
                "train.debug_img_processing=False",
                "train.mosaic_augs.mosaic_prob=0.5",
                "train.mosaic_augs.no_mosaic_epochs=1",  # closes after epoch 3, after the resume
                "train.augs.multiscale_prob=0.5",
                "train.augs.multiscale_range=[288,352]",
                *no_albumentations,
                *overrides,
            ],
        )
    cfg.train.label_to_name = {0: "obj"}
    return cfg


def _history(run):
    rows = [json.loads(r) for r in (run / "history.jsonl").read_text().splitlines()]
    return [(r["epoch"], r["lr"], r["train_loss"], r["val"], r["mosaic_prob"]) for r in rows]


def _weights(path):
    return torch.load(path, weights_only=True)["model"]


@pytest.mark.parametrize("aux", ["adan", "adamw"])
@pytest.mark.parametrize("size", ["n", "l"])  # l/x keep the backbone groups on AdamW
def test_optimizer_state_loads_weights_only(tmp_path, data, size, aux):
    cfg = _cfg(tmp_path, data, "run", f"model_name={size}", f"train.aux_optimizer={aux}")
    model = build_model(size, 1, False, "cpu", img_size=[320, 320])
    torch.save(training_optimizer(model, cfg).state_dict(), tmp_path / "opt.pt")
    torch.load(tmp_path / "opt.pt", weights_only=True)


@pytest.mark.slow  # three short CPU trainings (~25 s)
def test_resumed_run_matches_uninterrupted(tmp_path, data, monkeypatch):
    full = tmp_path / "full"
    _run_training(Trainer(_cfg(tmp_path, data, "full")))
    assert not (full / RESUME_FILE).exists()  # a finished run has nothing to resume

    # stop during epoch 3's validation: resume.pt holds epoch 2
    stopped = tmp_path / "stopped"
    trainer = Trainer(_cfg(tmp_path, data, "stopped"))
    evaluate, calls = trainer.evaluate, []

    def evaluate_until_epoch_3(**kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return evaluate(**kwargs)

    trainer.evaluate = evaluate_until_epoch_3
    _run_training(trainer)
    assert torch.load(stopped / RESUME_FILE, weights_only=True)["epoch"] == 2

    with pytest.raises(ValueError, match=r"train\.epochs: 4 -> 5"):
        Trainer(_cfg(tmp_path, data, "elsewhere", f"train.resume={stopped}", "train.epochs=5"))

    resumed = Trainer(_cfg(tmp_path, data, "elsewhere", f"train.resume={stopped}"))
    assert resumed.path_to_save == stopped
    monkeypatch.setattr(train_mod, "auto_batch_size", lambda *a: pytest.fail("batch probe ran"))
    _run_training(resumed)

    assert _history(stopped) == _history(full)
    assert not (stopped / RESUME_FILE).exists()
    for name in ("last.pt", "model.pt"):
        a, b = _weights(full / name), _weights(stopped / name)
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a), name
