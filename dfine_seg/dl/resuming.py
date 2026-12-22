"""train.resume: continue a stopped run from its last finished epoch.

`Trainer` calls `Resume(cfg)` at setup, `restore()` before the epoch loop and `save()` after each
epoch. Everything else about resuming lives here.
"""

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import wandb
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from dfine_seg.model.dist_utils import all_gather_object, is_main_process

RESUME_FILE = "resume.pt"
# train.* keys a resumed run may change: paths and runtime knobs that leave the training
# trajectory alone. Any other difference from the stopped run is an error.
RESUME_FREE_KEYS = {
    "resume",
    "path_to_save",
    "path_to_test_data",
    "debug_img_path",
    "eval_preds_path",
    "bench_img_path",
    "infer_path",
    "use_wandb",
    "num_workers",
    "cache_images",
    "to_visualize_eval",
    "debug_img_processing",
    "mask_batch_size",
    "max_walltime_min",
    "kd.teacher_batch",
}


def _flatten(node: Dict, prefix: str = "") -> Dict:
    out = {}
    for k, v in node.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def run_config(cfg: DictConfig) -> Dict:
    """The resolved settings a resumed run must share with the stopped one."""
    train = _flatten(OmegaConf.to_container(cfg.train, resolve=True))
    out = {f"train.{k}": v for k, v in train.items() if k not in RESUME_FREE_KEYS}
    return {"model_name": cfg.model_name, "task": cfg.task, **out}


def check_config(saved: Dict, live: Dict) -> None:
    unset = "<unset>"
    diff = [
        f"{k}: {saved.get(k, unset)} -> {live.get(k, unset)}"
        for k in sorted(saved.keys() | live.keys())
        if saved.get(k, unset) != live.get(k, unset)
    ]
    if diff:
        raise ValueError(
            "train.resume continues the stopped run with its own settings, but the config "
            "differs (stopped -> now):\n  " + "\n  ".join(diff)
        )


def rng_state(device: torch.device) -> Dict:
    name, keys, *rest = np.random.get_state()
    state = {
        "torch": torch.get_rng_state(),
        # as a tensor: torch.load(weights_only=True) rejects numpy arrays
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), *rest),
        "python": random.getstate(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def set_rng_state(state: Dict, device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), *rest))
    random.setstate(state["python"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def _stateful(trainer) -> Dict:
    """Trainer objects saved and restored through state_dict()."""
    model = trainer.model
    objects = {
        "model": model.module if isinstance(model, DDP) else model,
        "ema": trainer.ema_model.model if trainer.ema_model else None,
        "optimizer": trainer.optimizer,
        "scheduler": trainer.scheduler,
        "scaler": trainer.scaler if trainer.amp_enabled else None,
    }
    return {k: v for k, v in objects.items() if v is not None}


class Resume:
    def __init__(self, cfg: DictConfig) -> None:
        """Load the stopped run's state and point cfg at its dir; no-op without train.resume."""
        self.state = None
        self.wandb_args = {}
        run_dir = cfg.train.get("resume")
        if not run_dir:
            self.config = run_config(cfg)
            if is_main_process():  # a fresh run in a reused dir must not leave the old state
                (Path(cfg.train.path_to_save) / RESUME_FILE).unlink(missing_ok=True)
            return

        path = Path(run_dir) / RESUME_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"train.resume: no {RESUME_FILE} in {run_dir} (written after each epoch but "
                "the last; a finished or early-stopped run has none)"
            )
        self.state = torch.load(path, map_location="cpu", weights_only=True)
        if cfg.train.batch_size == -1:  # auto: the batch the stopped run picked
            cfg.train.batch_size = self.state["config"]["train.batch_size"]
        self.config = run_config(cfg)
        check_config(self.state["config"], self.config)
        cfg.train.path_to_save = str(run_dir)
        if self.state["wandb_id"]:
            self.wandb_args = {"id": self.state["wandb_id"], "resume": "allow"}

    def restore(self, trainer) -> Tuple[int, float, int, int]:
        """Load the state into the trainer; returns start_epoch, best_metric, cur_iter, ema_iter."""
        state, self.state = self.state, None  # free the weights once loaded
        if len(state["rng"]) != trainer.world_size:
            raise ValueError(
                f"train.resume: the stopped run had {len(state['rng'])} processes, now "
                f"{trainer.world_size}"
            )
        if trainer.scheduler:
            saved, live = state["scheduler"]["total_steps"], trainer.scheduler.total_steps
            if saved != live:
                raise ValueError(
                    "train.resume: the train set changed since the stopped run (OneCycle total "
                    f"steps {saved} -> {live})"
                )
        for name, obj in _stateful(trainer).items():
            obj.load_state_dict(state[name])
        if state["sampler_rng"] is not None:
            trainer.train_sampler.generator.set_state(state["sampler_rng"])
        trainer.train_loader.dataset.mosaic_prob = state["mosaic_prob"]
        trainer.train_loader.dataset.ignore_background = state["ignore_background"]
        trainer.base_loader.multiscale_prob = state["multiscale_prob"]
        trainer.early_stopping_steps = state["early_stopping_steps"]

        epoch = state["epoch"]
        history = trainer.path_to_save / "history.jsonl"
        if trainer.is_main:
            if history.is_file():  # drop an epoch logged after resume.pt was written
                rows = history.read_text().splitlines()
                rows = [r for r in rows if json.loads(r)["epoch"] <= epoch]
                history.write_text("".join(f"{r}\n" for r in rows))
            logger.info(f"Resuming {trainer.path_to_save} after epoch {epoch}")
        set_rng_state(state["rng"][trainer.rank], trainer.device)  # last: nothing may draw after
        return epoch + 1, state["best_metric"], state["cur_iter"], state["ema_iter"]

    def save(self, trainer, epoch, best_metric, cur_iter, ema_iter) -> None:
        """Write resume.pt after `epoch`, or delete it when the run has ended."""
        rng = all_gather_object(rng_state(trainer.device))  # every rank's own seeds
        if not trainer.is_main:
            return
        path = trainer.path_to_save / RESUME_FILE
        early_stop = (
            trainer.early_stopping and trainer.early_stopping_steps >= trainer.early_stopping
        )
        if epoch == trainer.epochs or early_stop:
            path.unlink(missing_ok=True)
            return
        sampler_rng = getattr(trainer.train_sampler, "generator", None)  # rare-class sampler
        state = {
            **{name: obj.state_dict() for name, obj in _stateful(trainer).items()},
            "epoch": epoch,
            "config": {**self.config, "train.batch_size": trainer.cfg.train.batch_size},
            "best_metric": float(best_metric),
            "early_stopping_steps": trainer.early_stopping_steps,
            "cur_iter": cur_iter,
            "ema_iter": ema_iter,  # sets the EMA decay warm-up
            "mosaic_prob": trainer.train_loader.dataset.mosaic_prob,
            "ignore_background": trainer.train_loader.dataset.ignore_background,
            "multiscale_prob": trainer.base_loader.multiscale_prob,
            "rng": rng,
            "sampler_rng": sampler_rng.get_state() if sampler_rng is not None else None,
            "wandb_id": wandb.run.id if trainer.use_wandb and wandb.run else None,
        }
        tmp = path.with_suffix(".tmp")  # a kill mid-write keeps the previous epoch's file
        torch.save(state, tmp)
        tmp.replace(path)
