import gc
import math
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from shutil import rmtree
from typing import Dict, List, Tuple

import cv2
import hydra
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.amp import GradScaler, autocast
from torch.nn import SyncBatchNorm
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dfine_seg import __version__
from dfine_seg.api.ckpt import load_and_describe
from dfine_seg.config.resolve import CONFIG_NAME, config_dir
from dfine_seg.dl.dataset import Loader
from dfine_seg.dl.resuming import Resume
from dfine_seg.dl.utils import (
    append_history,
    auto_batch_size,
    calculate_remaining_time,
    cleanup_masks,
    encode_sample_masks_to_rle,
    get_vram_usage,
    kpts_meta,
    log_metrics_locally,
    num_kpts,
    poly_abs_to_mask,
    process_boxes,
    process_kpts,
    process_masks,
    save_metrics,
    set_seeds,
    train_data_path,
    visualize,
    visualize_sem_seg,
    wandb_logger,
)
from dfine_seg.dl.validator import KPT_MAX_DETS, SemSegValidator, Validator, top_per_class
from dfine_seg.model.dfine import (
    build_loss,
    build_model,
    build_optimizer,
    freeze_except_kpt,
    freeze_except_mask,
    frozen_batchnorms,
)
from dfine_seg.model.dist_utils import (
    broadcast_scalar,
    cleanup_distributed,
    gather_predictions,
    get_local_rank,
    get_rank,
    get_world_size,
    init_distributed_mode,
    is_dist_available_and_initialized,
    is_main_process,
    synchronize,
)
from dfine_seg.model.utils import save_checkpoint, unwrap_checkpoint


def ckpt_meta(cfg: DictConfig) -> Dict:
    """What a checkpoint cannot otherwise carry once it leaves its run directory: class
    names and the preprocessing it was trained with (the sidecar config stays behind).
    Plain python only - the loaders pass `weights_only=True`, which rejects OmegaConf.
    """
    meta = {
        "dfine_seg_version": __version__,
        "model_name": cfg.model_name,
        "task": cfg.task,
        "num_classes": len(cfg.train.label_to_name),
        "in_channels": int(cfg.train.in_channels),
        "label_to_name": {int(k): str(v) for k, v in cfg.train.label_to_name.items()},
        "img_size": [int(v) for v in cfg.train.img_size],
        "keep_ratio": bool(cfg.train.keep_ratio),
    }
    if cfg.task == "kpts":
        meta["kpts"] = kpts_meta(cfg)
    return meta


class ModelEMA:
    def __init__(self, student, ema_momentum):
        # unwrap DDP if needed
        if isinstance(student, DDP):
            student = student.module
        self.model = deepcopy(student).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.ema_scheduler = lambda x: ema_momentum * (1 - math.exp(-x / 2000))

    def update(self, iters, student):
        # unwrap DDP if needed
        if isinstance(student, DDP):
            student = student.module

        student = student.state_dict()
        with torch.no_grad():
            momentum = self.ema_scheduler(iters)
            for name, param in self.model.state_dict().items():
                if param.dtype.is_floating_point:
                    param *= momentum
                    param += (1.0 - momentum) * student[name].detach()


def amp_dtype(cfg):
    return torch.float16 if cfg.train.get("amp_dtype") == "float16" else torch.bfloat16


class KDTeacher:
    """Frozen teacher, outside the student's optimizer, EMA and checkpoint."""

    def __init__(self, cfg, device):
        kd = cfg.train.kd
        self.task = cfg.task
        self.device = device
        self.dtype = amp_dtype(cfg)
        self.amp_enabled = cfg.train.amp_enabled
        self.batch_size = kd.get("teacher_batch")
        if self.batch_size is not None and (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise ValueError("train.kd.teacher_batch must be a positive integer or null")
        sd, info = load_and_describe(kd.teacher)
        allowed = {
            "detect": ("detect", "segment"),
            "segment": ("segment",),
            "sem_seg": ("sem_seg",),
            "kpts": ("kpts",),
        }
        if info["task"] not in allowed[self.task]:
            raise ValueError(
                f"kd.teacher {kd.teacher}: task={info['task']} can't teach {self.task}"
            )
        if info["num_classes"] != len(cfg.train.label_to_name):
            raise ValueError(
                f"kd.teacher {kd.teacher}: {info['num_classes']} classes, student has "
                f"{len(cfg.train.label_to_name)}"
            )
        # teacher classes must equal student classes
        names = {int(k): str(v) for k, v in cfg.train.label_to_name.items()}
        if info["names"] is None:
            logger.warning(f"kd.teacher {kd.teacher}: no class names, can't verify class order")
        elif info["names"] != names:
            raise ValueError(f"kd.teacher {kd.teacher}: classes {info['names']}, student: {names}")
        if info["in_channels"] != cfg.train.in_channels:
            raise ValueError("KD teacher and student must have the same input channel count")
        img_size = kd.get("img_size") or info["img_size"]
        if img_size is None:
            raise ValueError(f"kd.teacher {kd.teacher}: img_size not in meta or sidecar config")
        self.img_size = tuple(int(v) for v in img_size)
        with torch.random.fork_rng(devices=[]):
            self.model = build_model(
                info["model_name"],
                info["num_classes"],
                info["task"] == "segment",
                str(device),
                img_size=list(self.img_size),
                in_channels=info["in_channels"],
                task=info["task"],
                num_kpts=info["num_kpts"],
                num_kpt_layers=info["num_kpt_layers"],
            )
        for key in ("decoder.anchors", "decoder.valid_mask"):
            sd.pop(key, None)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if unexpected or not set(missing) <= {"decoder.anchors", "decoder.valid_mask"}:
            raise ValueError(f"kd.teacher {kd.teacher}: missing {missing}, unexpected {unexpected}")
        if self.task == "sem_seg":
            self.model.decoder.return_quarter_logits = True
        else:
            self.model.decoder.kd_outputs = True
        self.model.eval().requires_grad_(False)
        logger.info(
            f"KD teacher: {info['model_name']} {info['task']} @ {self.img_size} from {kd.teacher}"
        )

    @torch.no_grad()
    def __call__(self, inputs, targets):
        chunk_size = self.batch_size or len(inputs)
        result = {}
        # Eval targets only gate the mask head. Preserve whole-batch gating even when
        # one chunk contains only background images, so every chunk has the same keys.
        mask_targets = targets
        if self.task == "segment" and any(
            torch.is_tensor(t.get("masks")) and t["masks"].numel() > 0 for t in targets
        ):
            mask_targets = None
        with autocast(self.device.type, dtype=self.dtype, enabled=self.amp_enabled):
            for start in range(0, len(inputs), chunk_size):
                x = inputs[start : start + chunk_size]
                if tuple(x.shape[-2:]) != self.img_size:
                    x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)
                if self.task == "sem_seg":
                    logits = self.model(x)["sem_seg_logits_q"]
                    # MaskDecoder upsamples the stride-8 feature by two, including nano.
                    size = tuple(2 * ((v + 7) // 8) for v in inputs.shape[-2:])
                    out = {
                        "sem_seg_logits_teacher": F.interpolate(
                            logits,
                            size=size,
                            mode="bilinear",
                            align_corners=False,
                        )
                    }
                    del logits
                else:
                    out = self.model(x, targets=mask_targets)
                for key, value in out.items():
                    if key in ("up", "reg_scale"):
                        result[key] = value
                    else:
                        if key not in result:
                            result[key] = value.new_empty((len(inputs), *value.shape[1:]))
                        result[key][start : start + len(x)].copy_(value)
                del x, out, value
        return result if self.task == "sem_seg" else {"kd_teacher": result}


def training_optimizer(model, cfg):
    return build_optimizer(
        model,
        lr=cfg.train.base_lr,
        backbone_lr=cfg.train.backbone_lr,
        betas=tuple(cfg.train.betas),  # plain type: resume.pt loads with weights_only
        weight_decay=cfg.train.weight_decay,
        base_lr=cfg.train.base_lr,
        use_muon=cfg.train.get("use_muon", False),
        muon_lr=cfg.train.base_lr * 10,
        aux_optimizer=cfg.train.get("aux_optimizer", "adamw"),
        respect_backbone_lr=cfg.model_name in ("l", "x"),
        adan_betas=tuple(cfg.train.get("adan_betas", (0.98, 0.92, 0.99))),
    )


def close_augs(train_ds, base_loader, epoch, epochs, no_mosaic_epochs) -> None:
    """End-of-epoch aug schedule: mosaic and multiscale stop for the last `no_mosaic_epochs`,
    so training ends on clean img_size samples."""
    if epoch < epochs - no_mosaic_epochs:
        return
    if train_ds.mosaic_prob:
        train_ds.close_mosaic()
    if base_loader.multiscale_prob:
        base_loader.multiscale_prob = 0.0
        logger.info("Closing multiscale")


def training_forward(model, loss_fn, teacher, inputs, targets, enabled, dtype):
    # Teacher temporaries are released before the student saves activations for backward.
    teacher_outputs = teacher(inputs, targets) if teacher is not None else {}
    with autocast(inputs.device.type, dtype=dtype, enabled=enabled):
        output = model(inputs, targets=targets)
    output.update(teacher_outputs)
    with autocast(inputs.device.type, enabled=False):
        return loss_fn(output, targets)


class Trainer:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg

        # Only consider distributed if config says DDP enabled AND process group was initialized
        self.distributed = (
            hasattr(cfg.train, "ddp")
            and cfg.train.ddp.enabled
            and is_dist_available_and_initialized()
        )
        if self.distributed and cfg.train.get("rare_class_sampling", False):
            raise ValueError("train.rare_class_sampling is not supported with DDP")
        self.resume = Resume(cfg)  # train.resume: may redirect path_to_save
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.is_main = self.rank == 0
        if self.distributed and torch.cuda.is_available():
            self.local_rank = get_local_rank()
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.local_rank = 0
            self.device = torch.device(cfg.train.device)

        self.conf_thresh = cfg.train.conf_thresh
        self.iou_thresh = cfg.train.iou_thresh
        self.epochs = cfg.train.epochs
        self.max_walltime_min = cfg.train.get("max_walltime_min", None)
        self.no_mosaic_epochs = cfg.train.mosaic_augs.no_mosaic_epochs
        self.ignore_background_epochs = cfg.train.ignore_background_epochs
        self.path_to_save = Path(cfg.train.path_to_save)
        self.to_visualize_eval = cfg.train.to_visualize_eval
        self.amp_enabled = cfg.train.amp_enabled
        # bfloat16 has fp32's dynamic range: immune to the fp16 overflow behind issue #64
        self.amp_dtype = amp_dtype(cfg)
        if self.amp_enabled and self.amp_dtype is torch.bfloat16 and self.device.type == "cuda":
            assert torch.cuda.is_bf16_supported(), (
                "bf16 AMP not supported on this GPU; set train.amp_dtype=float16"
            )
        self.clip_max_norm = cfg.train.clip_max_norm
        self.b_accum_steps = max(cfg.train.b_accum_steps, 1)
        self.keep_ratio = cfg.train.keep_ratio
        self.early_stopping = cfg.train.early_stopping
        self.use_wandb = cfg.train.use_wandb
        self.label_to_name = cfg.train.label_to_name
        self.num_labels = len(cfg.train.label_to_name)
        self.task = cfg.task  # detect/segment/sem_seg/kpts
        self.mask_batch_size = cfg.train.mask_batch_size
        enable_mask_head = self.task == "segment"
        self.num_kpts = num_kpts(cfg)
        self.kpts_meta = kpts_meta(cfg)  # None unless task=kpts
        self.ignore_index = int(cfg.train.sem_seg.ignore_index) if self.task == "sem_seg" else None

        self.debug_img_path = Path(self.cfg.train.debug_img_path)
        self.eval_preds_path = Path(self.cfg.train.eval_preds_path)
        self.decision_metrics = cfg.train.decision_metrics

        if self.task == "sem_seg":
            self.annotations_format = "PNG masks"
        else:
            self.annotations_format = "COCO" if cfg.train.coco_dataset else "YOLO"

        if self.is_main:
            self.init_dirs()

        if self.task == "sem_seg":
            self.decision_metrics = ["mIoU"]  # dense seg has no box metrics
        elif self.task == "kpts":
            # Threshold-free APs: rescoring shifts scores relative to conf_thresh, so f1 peaks in
            # the first epochs. Box AP guards detection, incl. objects without labeled points.
            self.decision_metrics = ["mAP_50_95_kpt", "mAP_50_95"]
        elif enable_mask_head:
            for i, metric in enumerate(self.decision_metrics):
                if metric == "mAP_50":
                    self.decision_metrics[i] = "mAP_50_mask"
                elif metric == "mAP_50_95":
                    self.decision_metrics[i] = "mAP_50_95_mask"
        if self.use_wandb and self.is_main:
            try:
                wandb.init(
                    project=cfg.project_name,
                    name=cfg.exp,
                    config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
                    settings=wandb.Settings(init_timeout=30),
                    **self.resume.wandb_args,
                )
            except Exception as e:
                logger.warning(f"wandb is not available ({e}); training will continue without it")
                self.use_wandb = False

        log_file = Path(cfg.train.path_to_save) / "train_log.txt"
        if (not self.distributed) or self.is_main:
            if not self.resume.state:
                log_file.unlink(missing_ok=True)
            logger.add(log_file, format="{message}", level="INFO", rotation="10 MB")
            logger.info(
                f"Experiment: {cfg.exp}, Task: {self.task}, Annotations: {self.annotations_format}"
            )

        seed = cfg.train.seed + self.rank if self.distributed else cfg.train.seed
        set_seeds(seed, cfg.train.cudnn_fixed)

        batch_size = cfg.train.batch_size
        if batch_size == -1:
            batch_size = auto_batch_size(cfg, self.device)
        cfg.train.batch_size = batch_size
        if self.is_main:
            OmegaConf.save(cfg, self.path_to_save / "config.yaml")

        self.data_path = train_data_path(cfg)  # under train.tiling: the tiles `dfine tile` cut
        self.base_loader = Loader(
            root_path=self.data_path,
            img_size=tuple(cfg.train.img_size),
            batch_size=batch_size,
            num_workers=cfg.train.num_workers,
            cfg=cfg,
            debug_img_processing=cfg.train.debug_img_processing,
        )
        self.train_loader, self.val_loader, self.test_loader = self.base_loader.build_dataloaders(
            distributed=self.distributed
        )
        self.train_sampler = getattr(self.base_loader, "train_sampler", None)
        if self.ignore_background_epochs:
            self.train_loader.dataset.ignore_background = True

        self.model = build_model(
            cfg.model_name,
            self.num_labels,
            enable_mask_head,
            str(self.device),
            img_size=cfg.train.img_size,
            in_channels=cfg.train.in_channels,
            pretrained_model_path=cfg.train.pretrained_model_path,
            pretrained_backbone=cfg.train.get("imagenet_backbone", False),
            task=self.task,
            num_kpts=self.num_kpts,
        )

        self.kd_teacher = None
        if bool(cfg.train.get("kd") and cfg.train.kd.get("teacher")):
            self.kd_teacher = KDTeacher(cfg, self.device)
            if self.task == "sem_seg":
                self.model.decoder.return_quarter_logits = True

        # unfreeze only the mask / keypoint head
        self.frozen_modules = []
        freeze_kpt = self.task == "kpts" and cfg.train.kpts.get("freeze_except_kpt", False)
        if cfg.train.get("freeze_except_mask", False):
            if not enable_mask_head:
                raise ValueError("train.freeze_except_mask requires task=segment")
            self.frozen_modules = freeze_except_mask(self.model)
        elif freeze_kpt:
            self.frozen_modules = freeze_except_kpt(self.model)
        if self.frozen_modules and self.is_main:
            n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            n_all = sum(p.numel() for p in self.model.parameters())
            logger.info(
                f"Frozen all but the {'keypoint' if freeze_kpt else 'mask'} head: "
                f"{n_train / 1e6:.2f}M / {n_all / 1e6:.2f}M "
                f"params trainable ({100 * n_train / n_all:.1f}%)"
            )

        if self.distributed:
            if torch.cuda.is_available():
                if cfg.train.batch_size < 4:  # SyncBatch is useful for small batches
                    self.model = SyncBatchNorm.convert_sync_batchnorm(self.model).to(self.device)
                    if self.frozen_modules:  # the conversion replaced the frozen BN layers
                        self.frozen_modules = frozen_batchnorms(self.model)
                self.model = DDP(
                    self.model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=False,
                )
            else:
                # CPU DDP fallback (unlikely, but safe)
                self.model = DDP(self.model)

        self.ema_model = None
        if self.cfg.train.use_ema:
            self.ema_model = ModelEMA(self.model, cfg.train.ema_momentum)
            if self.is_main:
                logger.info("EMA model will be evaluated and saved")

        self.loss_fn = build_loss(
            cfg.model_name,
            self.num_labels,
            label_smoothing=cfg.train.label_smoothing,
            enable_mask_head=enable_mask_head,
            task=self.task,
            ignore_index=self.ignore_index,
            class_weights=cfg.train.sem_seg.class_weights if self.task == "sem_seg" else None,
            kd=OmegaConf.to_container(cfg.train.kd) if self.kd_teacher is not None else None,
            kpts_meta=self.kpts_meta,
            img_size=tuple(cfg.train.img_size),
        )

        use_muon = cfg.train.get("use_muon", False)
        aux_optimizer = cfg.train.get("aux_optimizer", "adamw")
        # l/x: keep the backbone on its own low LR - the Muon path otherwise homogenizes it
        # to a base_lr-derived peak (~100-500x too high). n/s/m unchanged.
        respect_backbone_lr = cfg.model_name in ("l", "x")
        muon_lr = cfg.train.base_lr * 10  # Muon peak (pre-*2); enc/dec matrices tolerate higher LR
        self.optimizer = training_optimizer(self.model, cfg)

        self.scheduler = None
        if cfg.train.use_scheduler:
            max_lr = cfg.train.base_lr * 2
            if cfg.model_name in ["l", "x"] or enable_mask_head:  # per group max lr for big models
                max_lr = [
                    cfg.train.backbone_lr * 2,
                    cfg.train.backbone_lr * 2,
                    cfg.train.base_lr * 2,
                    cfg.train.base_lr * 2,
                ]
            if use_muon:  # aux groups keep base*2; Muon group (appended last) gets its own peak
                aux_peak = cfg.train.base_lr * 2
                if aux_optimizer == "adan":  # Adan needs a higher LR (its convention)
                    aux_peak *= cfg.train.get("adan_lr_mult", 5.0)
                if respect_backbone_lr:
                    bb_peak = cfg.train.backbone_lr * 2
                    max_lr = [bb_peak, bb_peak, aux_peak, aux_peak, muon_lr * 2]
                else:
                    max_lr = [aux_peak] * 4 + [muon_lr * 2]

            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=max_lr,
                epochs=cfg.train.epochs,
                steps_per_epoch=len(self.train_loader) // self.b_accum_steps,
                pct_start=cfg.train.cycler_pct_start,
                cycle_momentum=False,
            )

        if self.amp_enabled:
            # bf16 needs no loss scaling; disabled scaler makes scale/unscale/step passthrough
            self.scaler = GradScaler(enabled=self.amp_dtype == torch.float16)

    def init_dirs(self):
        for path in [self.debug_img_path, self.eval_preds_path]:
            if path.exists():
                rmtree(path)
            path.mkdir(exist_ok=True, parents=True)

        self.path_to_save.mkdir(exist_ok=True, parents=True)
        with open(self.path_to_save / "config.yaml", "w") as f:
            OmegaConf.save(config=self.cfg, f=f)

    @staticmethod
    def preds_postprocess(
        inputs: torch.Tensor,
        outputs: Dict[str, torch.Tensor],
        orig_sizes: torch.Tensor,
        num_labels: int,
        keep_ratio: bool,
        conf_thresh: float,
        num_top_queries: int = 300,
        use_focal_loss: bool = True,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        returns List with BS length. Each element is a dict {"labels", "boxes", "scores"}
        (+ "kpts" [N, K, 4] abs x, y, presence, visible for task=kpts, and "all_kpts" for
        the top KPT_MAX_DETS per class of the all_* arrays, at positions "all_kpts_idx" -
        COCO keypoint AP scores only those)
        """
        logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
        has_masks = ("pred_masks" in outputs) and (outputs["pred_masks"] is not None)
        pred_masks = outputs["pred_masks"] if has_masks else None  # [B,Q,Hm,Wm]
        B, Q = logits.shape[:2]

        # Map boxes back to original size
        boxes = process_boxes(
            boxes, inputs.shape[2:], orig_sizes, keep_ratio, inputs.device
        )  # B x TopQ x 4
        kpts = None
        if "pred_kpts" in outputs:
            kpts = process_kpts(outputs["pred_kpts"], inputs.shape[2:], orig_sizes, keep_ratio)

        # scores/labels and preliminary topK over all Q*C
        if use_focal_loss:
            scores_all = torch.sigmoid(logits)  # [B,Q,C]
            flat = scores_all.flatten(1)  # [B, Q*C]
            # pre-topk to avoid scanning all queries later
            K = min(num_top_queries, flat.shape[1])
            topk_scores, topk_idx = torch.topk(flat, K, dim=-1)  # [B,K]
            topk_labels = topk_idx - (topk_idx // num_labels) * num_labels  # [B,K]
            topk_qidx = topk_idx // num_labels  # [B,K]
        else:
            probs = torch.softmax(logits, dim=-1)[:, :, :-1]  # [B,Q,C-1]
            topk_scores, topk_labels = probs.max(dim=-1)  # [B,Q]
            # keep at most K queries per image by score
            K = min(num_top_queries, Q)
            topk_scores, order = torch.topk(topk_scores, K, dim=-1)  # [B,K]
            topk_labels = topk_labels.gather(1, order)  # [B,K]
            topk_qidx = order

        # inverted (crossed FDR edges) or zero-area boxes are not detections, for mAP either
        box_ok = (boxes[..., 2:] > boxes[..., :2]).all(-1)  # [B, Q]

        results = []
        for b in range(B):
            ok = box_ok[b, topk_qidx[b]]
            all_s, all_l, all_q = topk_scores[b][ok], topk_labels[b][ok], topk_qidx[b][ok]
            # Filter by conf thresh, but keep boxes for mAP calc
            keep = all_s >= conf_thresh

            sb = all_s[keep]
            lb = all_l[keep]
            qb = all_q[keep]
            # gather boxes once
            bb = boxes[b].gather(0, qb.unsqueeze(-1).repeat(1, 4))

            # gather all_boxes using topk query indices to match all_scores/all_labels ordering
            all_bb = boxes[b].gather(0, all_q.unsqueeze(-1).repeat(1, 4))

            out = {
                "labels": lb.detach().cpu(),
                "boxes": bb.detach().cpu(),
                "scores": sb.detach().cpu(),
                "all_boxes": all_bb.detach().cpu(),
                "all_scores": all_s.detach().cpu(),
                "all_labels": all_l.detach().cpu(),
            }
            if kpts is not None:
                out["kpts"] = kpts[b, qb].cpu()
                # COCO keypoint AP scores the top KPT_MAX_DETS per image *and class*; keep only
                # those rows (memory) and their positions in the all_* arrays
                sel = top_per_class(all_l, all_s, KPT_MAX_DETS)
                out["all_kpts"] = kpts[b, all_q[sel]].cpu()
                out["all_kpts_idx"] = sel.cpu()

            if has_masks and qb.numel() > 0:
                # gather only kept masks, cast to half to save mem during resizing
                mb = pred_masks[b, qb]
                mb = mb.to(dtype=torch.float16)  # reduce VRAM and RAM during resize
                # resize to original size (list with length 1)
                masks_list = process_masks(
                    mb.unsqueeze(0),
                    processed_size=inputs.shape[2:],
                    orig_sizes=orig_sizes[b].unsqueeze(0),
                    keep_ratio=keep_ratio,
                )

                # binarize masks
                out["masks"] = (
                    (masks_list[0].clamp(0, 1) >= conf_thresh).to(torch.uint8).detach().cpu()
                )  # [N, H, W]

                # clean up masks outside of the corresponding bbox
                out["masks"] = cleanup_masks(out["masks"], out["boxes"])

            results.append(out)
        return results

    @staticmethod
    def gt_postprocess(inputs, targets, orig_sizes, keep_ratio):
        results = []
        for idx, target in enumerate(targets):
            lab = target["labels"]
            box = process_boxes(
                target["boxes"][None],
                inputs[idx].shape[1:],
                orig_sizes[idx][None],
                keep_ratio,
                inputs.device,
            )
            result = dict(labels=lab.detach().cpu(), boxes=box.squeeze(0).detach().cpu())
            if target.get("kpts") is not None:
                kp = process_kpts(
                    target["kpts"][None],
                    inputs[idx].shape[1:],
                    orig_sizes[idx][None],
                    keep_ratio,
                )[0].cpu()
                kp[kp[..., 2] == 0, :2] = 0
                result["kpts"] = kp
                areas = target.get("areas")
                result["areas"] = areas.cpu() if areas is not None else None

            # Original res GT polys for eval
            H0 = int(orig_sizes[idx, 0].item())
            W0 = int(orig_sizes[idx, 1].item())
            polys = targets[idx].get("polys")

            if polys:
                gt_masks = np.stack([poly_abs_to_mask(parts, H0, W0) for parts in polys], axis=0)
                result["masks"] = torch.from_numpy(gt_masks).to(torch.uint8)
            else:
                result["masks"] = torch.zeros((0, H0, W0), dtype=torch.uint8)

            results.append(result)
        return results

    @torch.no_grad()
    def get_preds_and_gt(
        self, val_loader: DataLoader
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
        """
        Outputs gt and preds. Each is a List of dicts. 1 dict = 1 image.
        """
        all_gt, all_preds = [], []
        model = self.model
        if self.ema_model:
            model = self.ema_model.model

        model.eval()
        with torch.inference_mode():
            eval_iter = val_loader
            if self.is_main:
                eval_iter = tqdm(val_loader, desc="Evaluating", unit="batch", leave=False)

            for idx, (inputs, targets, img_paths) in enumerate(eval_iter):
                inputs = inputs.to(self.device)
                if self.amp_enabled:
                    with autocast(str(self.device), dtype=self.amp_dtype, cache_enabled=True):
                        raw_res = model(inputs)
                else:
                    raw_res = model(inputs)

                targets = [
                    {
                        k: (v.to(self.device) if (v is not None and hasattr(v, "to")) else v)
                        for k, v in t.items()
                    }
                    for t in targets
                ]
                orig_sizes = (
                    torch.stack([t["orig_size"] for t in targets], dim=0).float().to(self.device)
                )

                gt = self.gt_postprocess(inputs, targets, orig_sizes, self.keep_ratio)
                preds = self.preds_postprocess(
                    inputs, raw_res, orig_sizes, self.num_labels, self.keep_ratio, self.conf_thresh
                )

                if self.to_visualize_eval and idx <= 5:
                    visualize(
                        img_paths,
                        gt,
                        preds,
                        dataset_path=self.data_path / "images",
                        path_to_save=self.eval_preds_path,
                        label_to_name=self.label_to_name,
                        kpts_meta=self.kpts_meta,
                    )

                # collect all preds and gt for metrics
                for gt_instance, pred_instance in zip(gt, preds):
                    # Encode masks to RLE to save memory during validation
                    all_preds.append(encode_sample_masks_to_rle(pred_instance))
                    all_gt.append(encode_sample_masks_to_rle(gt_instance))

        return all_gt, all_preds

    @torch.no_grad()
    def evaluate_sem_seg(
        self, val_loader: DataLoader, path_to_save: Path, extended: bool, mode: str = None
    ) -> Dict[str, float]:
        """Streaming sem_seg eval: pixel confusion matrix at ORIGINAL resolution.

        Pred argmax is upsampled to the original size with NEAREST and compared
        against the original-res GT PNG re-read from labels/ (the batch-level
        resized GT is only used for the loss).
        """
        model = self.ema_model.model if self.ema_model else self.model
        model.eval()
        validator = SemSegValidator(self.num_labels, self.label_to_name, self.ignore_index)
        labels_dir = self.data_path / "labels"
        n_vis = 0

        eval_iter = val_loader
        if self.is_main:
            eval_iter = tqdm(val_loader, desc="Evaluating", unit="batch", leave=False)

        with torch.inference_mode():
            for inputs, targets, img_paths in eval_iter:
                if inputs is None:
                    continue
                inputs = inputs.to(self.device)
                if self.amp_enabled:
                    with autocast(str(self.device), dtype=self.amp_dtype, cache_enabled=True):
                        outputs = model(inputs)
                else:
                    outputs = model(inputs)
                preds = outputs["sem_seg_logits"].argmax(1)  # (B, h, w) at input res
                proc_h, proc_w = preds.shape[1], preds.shape[2]

                for b, img_path in enumerate(img_paths):
                    mask_path = labels_dir / f"{Path(img_path).stem}.png"
                    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if gt is None:
                        raise FileNotFoundError(f"Can't read GT mask {mask_path}")
                    gt_t = torch.from_numpy(gt).to(self.device)
                    H0, W0 = gt_t.shape
                    pred = preds[b]  # (h, w) at input res
                    if (
                        self.keep_ratio
                    ):  # crop letterbox pad before resizing to orig (matches wrappers)
                        gain = min(proc_h / H0, proc_w / W0)
                        padw = round((proc_w - W0 * gain) / 2 - 0.1)
                        padh = round((proc_h - H0 * gain) / 2 - 0.1)
                        pred = pred[
                            max(padh, 0) : proc_h - max(padh, 0),
                            max(padw, 0) : proc_w - max(padw, 0),
                        ]
                    pred_full = F.interpolate(
                        pred[None, None].float(), size=gt_t.shape, mode="nearest-exact"
                    )[0, 0].long()
                    validator.update(pred_full, gt_t)

                    if self.is_main and self.to_visualize_eval and n_vis < 20:
                        visualize_sem_seg(
                            img_path,
                            gt_map=gt,
                            pred_map=pred_full.cpu().numpy().astype(np.uint8),
                            dataset_path=self.data_path / "images",
                            path_to_save=self.eval_preds_path,
                            n_classes=self.num_labels,
                            ignore_index=self.ignore_index,
                        )
                        n_vis += 1

        if self.distributed:
            cm = validator.cm.to(self.device)
            torch.distributed.all_reduce(cm)
            validator.cm = cm.cpu()
            synchronize()

        metrics = None
        if self.is_main:
            metrics = validator.compute_metrics(extended=extended)
            if path_to_save:
                validator.save_plots(path_to_save / "plots" / mode)
        return metrics

    def evaluate(
        self,
        val_loader: DataLoader,
        conf_thresh: float,
        iou_thresh: float,
        path_to_save: Path,
        extended: bool,
        mode: str = None,
    ) -> Dict[str, float]:
        if self.task == "sem_seg":
            return self.evaluate_sem_seg(val_loader, path_to_save, extended, mode)

        # All ranks perform inference on their portion of the data
        local_gt, local_preds = self.get_preds_and_gt(val_loader=val_loader)

        # Gather predictions from all ranks to rank 0
        if self.distributed:
            all_preds, all_gt = gather_predictions(local_preds, local_gt)
            synchronize()  # Ensure all ranks are done before continuing
        else:
            all_gt, all_preds = local_gt, local_preds

        # Only rank 0 computes metrics
        metrics = None
        if self.is_main and all_preds is not None and all_gt is not None:
            with tqdm(total=0, desc="Computing metrics...", bar_format="{desc}", leave=False):
                validator = Validator(
                    all_gt,
                    all_preds,
                    conf_thresh=conf_thresh,
                    iou_thresh=iou_thresh,
                    label_to_name=self.label_to_name,
                    mask_batch_size=self.mask_batch_size,
                    kpts_meta=self.kpts_meta,
                )
                metrics = validator.compute_metrics(extended=extended)
            if path_to_save:  # val and test
                optimal_thresh = validator.save_plots(path_to_save / "plots" / mode)
                # store the f1-optimal conf threshold so bench can run at it (val row is used)
                if (
                    metrics is not None
                    and optimal_thresh is not None
                    and "extended_metrics" in metrics
                ):
                    metrics["extended_metrics"]["optimal_thresh"] = optimal_thresh

        # validator holds a deepcopy of preds; drop it before the caller moves on.
        del local_gt, local_preds
        if self.is_main and all_preds is not None and all_gt is not None:
            del validator, all_gt, all_preds
        gc.collect()

        # Synchronize before returning so all ranks wait for metrics computation
        if self.distributed:
            synchronize()
        return metrics

    def save_model(self, metrics, best_metric):
        self.save_weights("last.pt")

        decision_metric = np.mean(
            [metrics[name] for name in self.decision_metrics if name in metrics]
        )
        if decision_metric > best_metric:
            best_metric = decision_metric
            logger.info("Saving new best model🔥")
            self.save_weights("model.pt")
            self.early_stopping_steps = 0
        else:
            self.early_stopping_steps += 1
        return best_metric

    def save_weights(self, filename):
        model_to_save = self.model
        if self.ema_model:
            model_to_save = self.ema_model.model
        if isinstance(model_to_save, DDP):
            model_to_save = model_to_save.module
        self.path_to_save.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            self.path_to_save / filename, model_to_save.state_dict(), ckpt_meta(self.cfg)
        )

    def train(self) -> None:
        self.t_start = time.time()
        start_epoch = 1
        best_metric = 0
        cur_iter = 0
        ema_iter = 0
        self.early_stopping_steps = 0
        one_epoch_time = None
        history_path = self.path_to_save / "history.jsonl"
        if self.resume.state:
            start_epoch, best_metric, cur_iter, ema_iter = self.resume.restore(self)
        elif self.is_main:  # a same-day rerun reuses the run dir; don't mix two runs' epochs
            history_path.unlink(missing_ok=True)

        def optimizer_step(step_scheduler: bool):
            """
            Clip grads, optimizer step, scheduler step, zero grad, EMA model update
            """
            nonlocal ema_iter
            if self.amp_enabled:
                if self.clip_max_norm:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.clip_max_norm:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_max_norm)
                self.optimizer.step()

            if step_scheduler and self.scheduler:
                self.scheduler.step()
            self.optimizer.zero_grad()

            if self.ema_model:
                ema_iter += 1
                self.ema_model.update(ema_iter, self.model)

        def force_grad_sync() -> None:
            """Manually average param grads across DDP ranks. A trailing incomplete
            accumulation window has no boundary micro-step, so every backward in it
            ran under no_sync and DDP's own all-reduce never fired; sync before the
            final optimizer step, else ranks diverge."""
            # Coalesce into one collective: flatten all grads into a single buffer,
            # one all_reduce(AVG), then copy results back.
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            if not grads:
                return
            flat = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.AVG)
            for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
                g.copy_(synced)

        for epoch in range(start_epoch, self.epochs + 1):
            if self.distributed and self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            epoch_start_time = time.time()
            self.model.train()
            for m in self.frozen_modules:  # train() re-enables BN stat updates; undo it
                m.eval()
            self.loss_fn.train()
            losses = []

            data_iter = self.train_loader
            if self.is_main:
                data_iter = tqdm(self.train_loader, unit="batch")

            for batch_idx, (inputs, targets, _) in enumerate(data_iter):
                if self.is_main:
                    data_iter.set_description(f"Epoch {epoch}/{self.epochs}")

                if inputs is None:
                    continue
                cur_iter += 1

                inputs = inputs.to(self.device)
                targets = [
                    {
                        k: (v.to(self.device) if (v is not None and hasattr(v, "to")) else v)
                        for k, v in t.items()
                    }
                    for t in targets
                ]

                # Group 3 = the non-backbone params at base_lr; with Muon the last group is Muon's.
                lr = self.optimizer.param_groups[3]["lr"]

                # Forward teacher (if used), then self.model, then calc losses
                loss_dict = training_forward(
                    self.model,
                    self.loss_fn,
                    self.kd_teacher,
                    inputs,
                    targets,
                    enabled=self.amp_enabled,
                    dtype=self.amp_dtype,
                )
                loss = sum(loss_dict.values()) / self.b_accum_steps

                is_accum_boundary = (batch_idx + 1) % self.b_accum_steps == 0
                # Suppress DDP's per-backward all-reduce on non-final micro-steps;
                # the boundary backward syncs all accumulated grads in one shot.
                use_no_sync = self.distributed and self.b_accum_steps > 1 and not is_accum_boundary
                sync_cm = self.model.no_sync() if use_no_sync else nullcontext()

                with sync_cm:
                    if self.amp_enabled:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if is_accum_boundary:
                    optimizer_step(step_scheduler=True)

                losses.append(loss.item())

                if self.is_main:
                    data_iter.set_postfix(
                        loss=np.mean(losses) * self.b_accum_steps,
                        eta=calculate_remaining_time(
                            one_epoch_time,
                            epoch_start_time,
                            epoch,
                            self.epochs,
                            cur_iter,
                            len(self.train_loader),
                        ),
                        vram=f"{get_vram_usage()}%",
                    )

                del loss, loss_dict

            # Final update for leftover grads from an incomplete accumulation step.
            # has_grads guards an all-None trailing window (grads None post zero_grad).
            has_grads = any(p.grad is not None for p in self.model.parameters())
            if (batch_idx + 1) % self.b_accum_steps != 0 and has_grads:
                if self.distributed:
                    force_grad_sync()
                optimizer_step(step_scheduler=False)

            if self.use_wandb and self.is_main:
                wandb.log({"lr": lr, "epoch": epoch})

            # All ranks run evaluation (inference is distributed, metrics computed on rank 0)
            metrics = self.evaluate(
                val_loader=self.val_loader,
                conf_thresh=self.conf_thresh,
                iou_thresh=self.iou_thresh,
                extended=False,
                path_to_save=None,
            )

            # Only rank 0 saves and logs
            if self.is_main:
                prev_best = best_metric
                best_metric = self.save_model(metrics, best_metric)
                append_history(
                    history_path,
                    {
                        "epoch": epoch,
                        "val": metrics,
                        "train_loss": np.mean(losses) * self.b_accum_steps,
                        # end-of-epoch LR per param group
                        "lr": {g["name"]: g["lr"] for g in self.optimizer.param_groups},
                        "mosaic_prob": round(
                            float(self.train_loader.dataset.mosaic_prob), 4
                        ),  # float32
                        "best": bool(best_metric > prev_best),
                        "epoch_min": (time.time() - epoch_start_time) / 60,
                    },
                )
                save_metrics(
                    {},
                    metrics,
                    np.mean(losses) * self.b_accum_steps,
                    epoch,
                    path_to_save=None,
                    use_wandb=self.use_wandb,
                )

            # close_augs / ignore_background write shared-memory flags
            close_augs(
                self.train_loader.dataset,
                self.base_loader,
                epoch,
                self.epochs,
                self.no_mosaic_epochs,
            )

            if epoch == self.ignore_background_epochs:
                self.train_loader.dataset.ignore_background = False
                logger.info("Including background images")

            one_epoch_time = time.time() - epoch_start_time
            self.resume.save(self, epoch, best_metric, cur_iter, ema_iter)

            local_stop = False
            stop_reason = ""
            if (
                self.is_main
                and self.early_stopping
                and self.early_stopping_steps >= self.early_stopping
            ):
                local_stop = True
                stop_reason = "Early stopping"
            # research walltime cap: rank 0 decides, broadcast so all ranks break together
            if (
                self.is_main
                and self.max_walltime_min
                and (time.time() - self.t_start) / 60 >= self.max_walltime_min
            ):
                local_stop = True
                stop_reason = f"Walltime cap {self.max_walltime_min} min reached at epoch {epoch}"

            if self.distributed:
                stop_flag = bool(int(broadcast_scalar(int(local_stop), src=0)))
            else:
                stop_flag = local_stop

            if stop_flag:
                if self.is_main:
                    logger.info(stop_reason or "Stopping")
                break


def _run_training(trainer):
    try:
        trainer.train()
    except KeyboardInterrupt:
        if trainer.is_main:
            logger.warning("Training interrupted; saving last.pt, then validating best model.pt")
            trainer.save_weights("last.pt")


def _evaluate_checkpoint(cfg, trainer, ddp_enabled, started_at):
    logger.info("Evaluating model.pt...")
    model = build_model(
        cfg.model_name,
        len(cfg.train.label_to_name),
        cfg.task == "segment",
        cfg.train.device,
        img_size=cfg.train.img_size,
        in_channels=cfg.train.in_channels,
        task=cfg.task,
        num_kpts=num_kpts(cfg),
    )
    state = torch.load(trainer.path_to_save / "model.pt", weights_only=True)
    model.load_state_dict(unwrap_checkpoint(state)[0])
    if trainer.ema_model:
        trainer.ema_model.model = model
    else:
        trainer.model = model

    if ddp_enabled:
        base_loader = Loader(
            root_path=trainer.data_path,
            img_size=tuple(cfg.train.img_size),
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            cfg=cfg,
            debug_img_processing=cfg.train.debug_img_processing,
        )
        _, trainer.val_loader, trainer.test_loader = base_loader.build_dataloaders(
            distributed=False
        )
        trainer.distributed = False

    val_metrics = trainer.evaluate(
        val_loader=trainer.val_loader,
        conf_thresh=trainer.conf_thresh,
        iou_thresh=trainer.iou_thresh,
        path_to_save=trainer.path_to_save,
        extended=True,
        mode="val",
    )
    if trainer.use_wandb:
        wandb_logger(None, val_metrics, epoch=cfg.train.epochs + 1, mode="val")

    test_metrics = {}
    if trainer.test_loader:
        test_metrics = trainer.evaluate(
            val_loader=trainer.test_loader,
            conf_thresh=trainer.conf_thresh,
            iou_thresh=trainer.iou_thresh,
            path_to_save=trainer.path_to_save,
            extended=True,
            mode="test",
        )
        if trainer.use_wandb:
            wandb_logger(None, test_metrics, epoch=-1, mode="test")

    log_metrics_locally(
        all_metrics={"val": val_metrics, "test": test_metrics},
        path_to_save=trainer.path_to_save,
        epoch=0,
        extended=True,
    )
    logger.info(f"Full training time: {(time.time() - started_at) / 3600:.2f} hours")


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    ddp_enabled = hasattr(cfg.train, "ddp") and cfg.train.ddp.enabled
    if ddp_enabled:
        init_distributed_mode()

    try:
        trainer = Trainer(cfg)
        started_at = time.time()
        _run_training(trainer)
        if is_main_process():
            _evaluate_checkpoint(cfg, trainer, ddp_enabled, started_at)
    finally:
        if ddp_enabled:
            cleanup_distributed()


if __name__ == "__main__":
    main()
