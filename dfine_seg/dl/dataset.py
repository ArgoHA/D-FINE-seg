import json
import os
import random
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from loguru import logger
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

from dfine_seg.dl.utils import (
    KptCoarseDropout,
    KptHorizontalFlip,
    KptVerticalFlip,
    LetterboxRect,
    abs_xyxy_to_norm_xywh,
    clip_polygon_to_rect,
    get_mosaic_coordinate,
    get_transform_matrix,
    norm_poly_to_abs,
    norm_xywh_to_abs_xyxy,
    poly_abs_to_mask,
    random_affine,
    seed_worker,
    vis_one_box,
)
from dfine_seg.model.dist_utils import is_main_process
from dfine_seg.model.kpts import BOX_AREA_FACTOR
from dfine_seg.viz import draw_kpts, overlay_sem_seg, sem_seg_palette

# Label-map resizes sample pixel centers, like the image's INTER_LINEAR. Plain INTER_NEAREST takes
# the top-left pixel and shifts the labels by up to half an input pixel.
MASK_RESIZE = cv2.INTER_NEAREST_EXACT


def read_image_hwc(path) -> Optional[np.ndarray]:
    """Load an image as an HWC uint8 array.

    - ``.npy``: ``np.load`` (multi-channel data; project convention is RGB+extras).
    - everything else: default ``cv2.imread`` (BGR uint8, 3 channels - grayscale
      replicated, alpha dropped, uint16 quantized). Matches ``_read_image``'s
      3-channel branch so inference call sites and the training reader share
      the same source-of-truth.

    Returns ``None`` if the file can't be decoded. Grayscale results from
    ``.npy`` are promoted to HWC with a trailing axis so callers can rely on
    ``shape[2]``.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        try:
            img = np.load(str(path))
        except (FileNotFoundError, ValueError, OSError):
            return None
        if img.ndim == 2:
            img = img[..., None]
        return img
    return cv2.imread(str(path))


def read_image_rgb(path, in_channels: int) -> Optional[np.ndarray]:
    """Load an image as HWC with channels in RGB(+extras) order.

    Delegates to ``read_image_hwc`` (cv2 default for non-.npy, np.load for
    .npy) and applies the project conventions on top: cv2 sources need a
    BGR->RGB swap; ``.npy`` sources are stored RGB(+extras) and need none.

    Returns ``None`` if the file cannot be decoded.
    Raises ``ValueError`` when the channel count doesn't match in_channels."""
    image = read_image_hwc(path)
    if image is None:
        return None
    if Path(path).suffix.lower() != ".npy":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[2] != in_channels:
        raise ValueError(f"Expected {in_channels} channels at {path}, got {image.shape[2]}")
    return image


def parse_yolo_label_file(path: Path):
    """
    Supports both pure detection lines (5 cols) and YOLO-Seg lines (>=7 cols).
    Returns:
      boxes_norm: np.ndarray (N,5) -> [cls, xc, yc, w, h] in norm (float32)
      polys_norm: list of length N; entry i is that object's list of (K,2) normalized polygon
                  parts (float32). One YOLO line = one part, so entries hold 0 or 1 part.
    """
    boxes_norm = []
    polys_norm = []  # keep normalized here

    with open(path, "r") as f:
        for ln, raw in enumerate(f, 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cl = float(parts[0])

            nums = [float(x) for x in parts[1:]]  # variable length
            if len(nums) == 4:  # bbox annotations
                boxes_norm.append([cl, *nums[:4]])
                polys_norm.append([])  # no polygon
            elif len(nums) >= 6:  # segmentation annotations
                if len(nums) % 2 == 1:
                    nums = nums[:-1]
                    logger.warning(
                        f"Odd number of coordinates in segmentation annotation at {path}:{ln}: {s}. "
                        "Dropping the last value."
                    )
                poly = np.array(nums).reshape(-1, 2)  # (K, 2)
                polys_norm.append([poly])
                x_min, y_min = poly.min(axis=0)
                x_max, y_max = poly.max(axis=0)
                boxes_norm.append(
                    [cl, (x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min]
                )
            else:
                raise ValueError(f"Invalid label line (wrong number of values) {path}:{ln}: {s}")

    if len(boxes_norm) == 0:
        return np.zeros((0, 5), dtype=np.float32), []
    boxes_norm = np.asarray(boxes_norm, dtype=np.float32)
    return boxes_norm, polys_norm


def parse_yolo_pose_file(path: Path, kpt_shape) -> Tuple[np.ndarray, np.ndarray]:
    """YOLO-pose lines: `cls xc yc w h x1 y1 [v1] ... xK yK [vK]`, normalized.

    Returns:
      boxes_norm: (N, 5) [cls, xc, yc, w, h]
      kpts_norm: (N, K, 3) [x, y, v]; v: 0 unlabeled, 1 occluded, 2 visible. [K, 2] labels carry
                 no flags: (0, 0) is unlabeled, every other point is visible.
    """
    k, d = kpt_shape
    boxes, kpts = [], []
    with open(path, "r") as f:
        for ln, raw in enumerate(f, 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            nums = np.asarray(s.split(), dtype=np.float32)
            if len(nums) != 5 + k * d:
                raise ValueError(
                    f"{path}:{ln}: train.kpts.shape [{k}, {d}] expects {5 + k * d} values "
                    f"(class, box, {k}x{d} keypoints), got {len(nums)}"
                )
            kp = nums[5:].reshape(k, d)
            if d == 2:
                kp = np.concatenate([kp, np.where((kp == 0).all(1), 0, 2)[:, None]], 1)
            elif not np.isin(kp[:, 2], (0, 1, 2)).all():
                raise ValueError(f"{path}:{ln}: keypoint flags must be 0, 1 or 2")
            boxes.append(nums[:5])
            kpts.append(kp)

    if not boxes:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, k, 3), dtype=np.float32)
    kpts = np.stack(kpts).astype(np.float32)
    kpts[kpts[..., 2] == 0, :2] = 0
    return np.stack(boxes), kpts


def load_coco_split(json_path: Path, use_one_class: bool = False, num_kpts: int = 0):
    """
    Load a COCO-format JSON annotation file and pre-parse all annotations.

    Returns:
      entries: list of dicts, each with:
          'file_name': str
          'targets': np.ndarray (N, 5) [class_id, x1, y1, x2, y2] absolute
          'polys_abs': list of length N; entry i is that instance's list of (K, 2) absolute
                       polygon parts (a COCO instance may be split into several islands)
          'kpts_abs': (N, num_kpts, 3) [x, y, v] absolute (only if num_kpts)
          'areas': (N,) annotation areas, the OKS scale (only if num_kpts)
      cat_id_to_class_id: dict mapping COCO category_id -> 0-based contiguous class_id
    """
    with open(json_path, "r") as f:
        coco = json.load(f)

    categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
    cat_id_to_class_id = {c["id"]: i for i, c in enumerate(categories)}

    img_to_anns = defaultdict(list)
    for ann in coco.get("annotations", []):
        img_to_anns[ann["image_id"]].append(ann)

    entries = []
    escaped_box = []  # anns whose mask sticks out of ann['bbox'] - see warning below
    for img_info in coco.get("images", []):
        img_id = img_info["id"]
        file_name = img_info["file_name"]
        anns = img_to_anns.get(img_id, [])

        targets = []
        polys_abs = []
        kpts_abs = []
        areas = []

        for ann in anns:
            if ann.get("iscrowd", 0):
                continue

            cat_id = ann["category_id"]
            if cat_id not in cat_id_to_class_id:
                continue

            class_id = 0 if use_one_class else cat_id_to_class_id[cat_id]

            bx, by, bw, bh = ann["bbox"]
            targets.append([class_id, bx, by, bx + bw, by + bh])

            if num_kpts:
                # anns without "keypoints" (e.g. classes that have none) get all-unlabeled slots
                kp = np.asarray(ann.get("keypoints") or [0] * 3 * num_kpts, np.float32)
                if kp.size != 3 * num_kpts:
                    raise ValueError(
                        f"{json_path}: ann {ann.get('id')} has {kp.size // 3} keypoints, "
                        f"train.kpts.shape expects {num_kpts}"
                    )
                kpts_abs.append(kp.reshape(num_kpts, 3))
                areas.append(float(ann.get("area") or bw * bh * BOX_AREA_FACTOR))

            seg = ann.get("segmentation")
            if isinstance(seg, dict):
                raise ValueError(
                    f"{json_path}: ann {ann.get('id')} stores segmentation as RLE; only polygon "
                    "lists are supported (iscrowd anns are skipped before this point)."
                )
            # every part is kept: one instance can be split into several islands by occluders
            parts = []
            if isinstance(seg, list):
                parts = [np.array(p, dtype=np.float32).reshape(-1, 2) for p in seg if len(p) >= 6]
            polys_abs.append(parts)

            if parts:
                all_pts = np.concatenate(parts, axis=0)
                out = (all_pts.min(axis=0) < (bx - 1, by - 1)).any() or (
                    all_pts.max(axis=0) > (bx + bw + 1, by + bh + 1)
                ).any()
                if out:
                    escaped_box.append(ann.get("id"))

        if len(targets) == 0:
            targets_arr = np.zeros((0, 5), dtype=np.float32)
            polys_abs = []
        else:
            targets_arr = np.array(targets, dtype=np.float32)

        entry = {"file_name": file_name, "targets": targets_arr, "polys_abs": polys_abs}
        if num_kpts:
            entry["kpts_abs"] = (
                np.stack(kpts_abs) if kpts_abs else np.zeros((0, num_kpts, 3), np.float32)
            )
            entry["areas"] = np.asarray(areas, dtype=np.float32)
        entries.append(entry)

    if escaped_box and is_main_process():
        # inference crops each mask to its own box (cleanup_masks), so mask area outside
        # ann['bbox'] can never be predicted
        logger.warning(
            f"{json_path.name}: {len(escaped_box)} ann(s) have mask area outside ann['bbox'] "
            f"(ids: {escaped_box[:5]}{', …' if len(escaped_box) > 5 else ''}). That area is "
            "unreachable at inference - boxes should contain their segmentation."
        )

    return entries, cat_id_to_class_id


def kpt_config(cfg) -> Tuple[Tuple[int, int], List[int]]:
    """-> ((K, D), flip_idx) from train.kpts, validated against the reflection augs."""
    kc = cfg.train.kpts
    k, d = (int(v) for v in kc.shape)
    if k < 1 or d not in (2, 3):
        raise ValueError(f"train.kpts.shape must be [K, 2] or [K, 3] with K >= 1, got {kc.shape}")
    flip_idx = kc.get("flip_idx")
    if flip_idx is None and k == 1:
        flip_idx = [0]
    augs = cfg.train.augs
    reflects = augs.get("left_right_flip", 0) > 0 or augs.get("up_down_flip", 0) > 0
    if flip_idx is None and reflects:
        raise ValueError(
            "train.kpts.flip_idx is required when left_right_flip or up_down_flip > 0: a "
            "reflection turns a left point into a right one, flip_idx says which slots swap"
        )
    if flip_idx is not None:
        flip_idx = [int(i) for i in flip_idx]
        if sorted(flip_idx) != list(range(k)):
            raise ValueError(f"train.kpts.flip_idx must be a permutation of 0..{k - 1}")
    return (k, d), flip_idx


def kpts_to_canvas(kpts: np.ndarray, h: int, w: int) -> np.ndarray:
    """Abs (N, K, 3) keypoints -> normalized to an (h, w) canvas; points outside it get v=0."""
    kpts = kpts.copy()
    x, y = kpts[..., 0], kpts[..., 1]
    kpts[(x < 0) | (x > w) | (y < 0) | (y > h), 2] = 0
    kpts[..., 0] /= w
    kpts[..., 1] /= h
    kpts[kpts[..., 2] == 0, :2] = 0
    return kpts


def resolve_mosaic_prob(cfg) -> float:
    p = cfg.train.mosaic_augs.mosaic_prob
    if p is None:
        return 0.8 if cfg.task == "detect" else 0.5
    return float(p)


def photometric_augs(cfg, in_channels: int) -> list:
    """YOLO-range HSV jitter (hue 0.015, saturation 0.7, value 0.4) with p train.augs.photometric.
    Empty when off, so the default pipeline (and its RNG draws) is unchanged."""
    p = float(cfg.train.augs.get("photometric", 0.0))
    if not p:
        return []
    if in_channels != 3:
        raise ValueError("train.augs.photometric needs 3-channel RGB input")
    return [A.ColorJitter(brightness=0.4, contrast=0.0, saturation=0.7, hue=0.015, p=p)]


def cached_read(path: Path, root: Path, read: Callable) -> Optional[np.ndarray]:
    """train.cache_images: `read(path)` decoded once into an uncompressed .npy under
    root/.image_cache (rebuilt when the source is newer), memory-mapped after that: a read is a
    copy out of the page cache instead of a decode. Read-only: callers copy."""
    npy = root / ".image_cache" / f"{path.relative_to(root)}.npy"
    if npy.exists() and npy.stat().st_mtime >= path.stat().st_mtime:
        return np.load(npy, mmap_mode="r")
    arr = read(path)
    if arr is not None:
        npy.parent.mkdir(parents=True, exist_ok=True)
        tmp = npy.with_name(f"{npy.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:  # loader workers may race on a file: only whole ones land
            np.save(f, arr)
        os.replace(tmp, npy)
    return arr


def multiscale_size(h: int, w: int, side: int) -> Tuple[int, int]:
    """(h, w) scaled so the long side is `side`, each side rounded to a multiple of 32."""
    s = side / max(h, w)
    return max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)


class CustomDataset(Dataset):
    def __init__(
        self,
        img_size: Tuple[int, int],  # h, w
        root_path: Path,
        split: pd.DataFrame,
        debug_img_processing: bool,
        mode: str,
        cfg: DictConfig,
        coco_annotations: Optional[List[Dict]] = None,
    ) -> None:
        self.root_path = root_path
        self.split = split
        self.target_h, self.target_w = img_size
        self.coco_mode = coco_annotations is not None
        self._coco_entries = coco_annotations
        self.in_channels = int(cfg.train.in_channels)
        if self.in_channels not in (3, 4):
            raise ValueError(
                f"train.in_channels must be 3 (RGB) or 4 (RGB+one extra modality); "
                f"got {self.in_channels}."
            )
        self.norm = ([0.0] * self.in_channels, [1.0] * self.in_channels)
        self.debug_img_processing = debug_img_processing
        self.mode = mode

        # Shared-memory flags: main process flips them, persistent workers read
        # the change without a re-fork
        self._shared_flags = torch.zeros(2).share_memory_()
        self.ignore_background = False
        self.label_to_name = cfg.train.label_to_name
        self.return_masks = str(cfg.task).lower() == "segment"
        if self.return_masks:
            self._assert_has_polygons()
        self.kpt_shape, self.flip_idx = None, None
        if str(cfg.task).lower() == "kpts":
            self.kpt_shape, self.flip_idx = kpt_config(cfg)
            self.skeleton = cfg.train.kpts.get("skeleton") or []

        self.mosaic_prob = resolve_mosaic_prob(cfg)
        self.mosaic_scale = cfg.train.mosaic_augs.mosaic_scale
        self.degrees = cfg.train.mosaic_augs.degrees
        self.translate = cfg.train.mosaic_augs.translate
        self.shear = cfg.train.mosaic_augs.shear
        self.keep_ratio = cfg.train.keep_ratio
        self.use_one_class = cfg.train.use_one_class
        self.cases_to_debug = 100
        self.image_cache = bool(cfg.train.get("cache_images", False))

        self._init_augs(cfg)

        self.debug_img_path = Path(cfg.train.debug_img_path)

    def label_classes(self) -> List[np.ndarray]:
        """Class id of every instance, per image of the split (for rare-class sampling)."""
        if self.coco_mode:
            return [e["targets"][:, 0].astype(int) for e in self._coco_entries]
        out = []
        for img_path in self.split.iloc[:, 0]:
            labels_path = self.root_path / "labels" / f"{Path(img_path).stem}.txt"
            if labels_path.exists() and labels_path.stat().st_size > 1:
                boxes = self._parse_labels(labels_path)[0].reshape(-1, 5)
                out.append(boxes[:, 0].astype(int))
            else:
                out.append(np.zeros(0, dtype=int))
        return [np.zeros_like(c) for c in out] if self.use_one_class else out

    def _parse_labels(self, labels_path: Path):
        """-> (boxes_norm (N, 5), polys_norm, kpts_norm (N, K, 3) or None)"""
        if self.kpt_shape:
            boxes_norm, kpts_norm = parse_yolo_pose_file(labels_path, self.kpt_shape)
            return boxes_norm, [[] for _ in boxes_norm], kpts_norm
        return (*parse_yolo_label_file(labels_path), None)

    def _assert_has_polygons(self) -> None:
        """bbox-only labels parse to empty polygons, so masks would silently be all-zero."""
        if self.coco_mode:
            if any(parts for e in self._coco_entries for parts in e["polys_abs"]):
                return
            raise ValueError(
                f"task=segment but no polygon annotations in the COCO json ({self.mode} split): "
                "every ann is bbox-only (missing/empty 'segmentation'). "
                "Point train.data_path at the segmentation dataset."
            )
        for img_path in self.split.iloc[:, 0]:
            labels_path = self.root_path / "labels" / f"{Path(img_path).stem}.txt"
            if not labels_path.exists():
                continue
            with open(labels_path, "r") as f:
                for raw in f:
                    s = raw.strip()
                    if s and not s.startswith("#") and len(s.split()) - 1 >= 6:
                        return  # early exit: first polygon found is enough
        raise ValueError(
            f"task=segment but no polygon annotations in {self.root_path / 'labels'} "
            f"({self.mode} split): all labels are bbox-only. "
            "Point train.data_path at the segmentation dataset."
        )

    @property
    def mosaic_prob(self) -> float:
        return float(self._shared_flags[0])

    @mosaic_prob.setter
    def mosaic_prob(self, value: float) -> None:
        self._shared_flags[0] = float(value)

    @property
    def ignore_background(self) -> bool:
        return bool(self._shared_flags[1])

    @ignore_background.setter
    def ignore_background(self, value: bool) -> None:
        self._shared_flags[1] = float(bool(value))

    def _init_augs(self, cfg) -> None:
        pad_color = tuple([114] * self.in_channels)
        photometric = []
        if self.keep_ratio:
            scaleup = False
            if self.mode == "train":
                scaleup = True

            resize = [
                LetterboxRect(
                    height=self.target_h,
                    width=self.target_w,
                    color=pad_color,
                    scaleup=scaleup,
                    always_apply=True,
                )
            ]
        else:
            resize = [A.Resize(self.target_h, self.target_w, interpolation=cv2.INTER_LINEAR)]

        norm = [
            A.Normalize(mean=self.norm[0], std=self.norm[1]),
            ToTensorV2(),
        ]

        # remove_invisible=False keeps the flat N*K list aligned; v=0 is set afterwards
        keypoint_params = None
        if self.kpt_shape:
            keypoint_params = A.KeypointParams(format="xy", remove_invisible=False)

        if self.mode == "train":
            hflip = A.HorizontalFlip(p=cfg.train.augs.left_right_flip)
            vflip = A.VerticalFlip(p=cfg.train.augs.up_down_flip)
            dropout = A.CoarseDropout
            if self.kpt_shape:
                hflip = KptHorizontalFlip(self.flip_idx, p=cfg.train.augs.left_right_flip)
                vflip = KptVerticalFlip(self.flip_idx, p=cfg.train.augs.up_down_flip)
                dropout = KptCoarseDropout
            augs = [
                dropout(
                    num_holes_range=(1, 2),
                    hole_height_range=(0.05, 0.15),
                    hole_width_range=(0.05, 0.15),
                    p=cfg.train.augs.coarse_dropout,
                ),
                A.RandomBrightnessContrast(p=cfg.train.augs.brightness),
                A.RandomGamma(p=cfg.train.augs.gamma),
                A.Blur(p=cfg.train.augs.blur),
                A.GaussNoise(p=cfg.train.augs.noise, std_range=(0.1, 0.2)),
                A.Affine(
                    rotate=[90, 90],
                    p=cfg.train.augs.rotate_90,
                    fit_output=True,
                    mask_interpolation=cv2.INTER_LINEAR,
                ),
                hflip,
                vflip,
                A.Rotate(
                    limit=cfg.train.augs.rotation_degree,
                    p=cfg.train.augs.rotation_p,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=pad_color,
                    mask_interpolation=cv2.INTER_LINEAR,
                ),
            ]
            # ToGray is RGB-only; skip silently when input is not 3-channel.
            if self.in_channels == 3:
                augs.insert(5, A.ToGray(p=cfg.train.augs.to_gray))

            photometric = photometric_augs(cfg, self.in_channels)  # mosaic samples get it too
            self.transform = A.Compose(
                photometric + augs + resize + norm,
                bbox_params=A.BboxParams(
                    format="pascal_voc", label_fields=["class_labels", "box_indices"]
                ),
                keypoint_params=keypoint_params,
                mask_interpolation=cv2.INTER_LINEAR,
            )
        elif self.mode in ["val", "test", "bench"]:
            self.mosaic_prob = 0
            self.transform = A.Compose(
                resize + norm,
                bbox_params=A.BboxParams(
                    format="pascal_voc", label_fields=["class_labels", "box_indices"]
                ),
                keypoint_params=keypoint_params,
                mask_interpolation=cv2.INTER_LINEAR,
            )
        else:
            raise ValueError(
                f"Unknown mode: {self.mode}, choose from ['train', 'val', 'test', 'bench']"
            )

        self.mosaic_transform = A.Compose(photometric + norm, mask_interpolation=cv2.INTER_LINEAR)

    def _debug_image(
        self,
        idx,
        image: torch.Tensor,
        boxes: torch.Tensor,
        classes: torch.Tensor,
        img_path: Path,
        masks=None,
        kpts=None,
    ) -> None:
        # Unnormalize the image
        mean = np.array(self.norm[0]).reshape(-1, 1, 1)
        std = np.array(self.norm[1]).reshape(-1, 1, 1)
        image_np = image.cpu().numpy()
        image_np = (image_np * std) + mean

        # Convert from [C, H, W] to [H, W, C]
        image_np = np.transpose(image_np, (1, 2, 0))

        # For N>3 channels, only the first 3 are saved (assumed RGB) so the
        # debug viewer stays useful.
        if image_np.shape[2] > 3:
            image_np = image_np[:, :, :3]

        # Convert pixel values from [0, 1] to [0, 255]
        image_np = np.clip(image_np * 255.0, 0, 255).astype(np.uint8)
        image_np = np.ascontiguousarray(image_np)

        if masks is not None and masks.numel() > 0:
            mnp = masks.cpu().numpy()
            for k in range(mnp.shape[0]):
                cnts, _ = cv2.findContours(
                    mnp[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(image_np, cnts, -1, (0, 255, 0), 1)

        # Draw bounding boxes and class IDs
        boxes_np = boxes.cpu().numpy().astype(int)
        classes_np = classes.cpu().numpy()
        for box, class_id in zip(boxes_np, classes_np):
            vis_one_box(image_np, box, class_id, mode="gt", label_to_name=self.label_to_name)

        if kpts is not None:  # abs [x, y, v] on this image
            for kp in kpts.cpu().numpy():
                v = kp[:, 2]
                draw_kpts(image_np, kp[:, :2], v > 0, v == 2, (255, 64, 64), self.skeleton)

        # Save the image
        save_dir = self.debug_img_path / self.mode
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{idx}_idx_{img_path.stem}_debug.jpg"
        cv2.imwrite(str(save_path), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))

    def _read_image(self, path) -> Optional[np.ndarray]:
        if not self.image_cache:
            return read_image_rgb(path, self.in_channels)
        image = cached_read(path, self.root_path, lambda p: read_image_rgb(p, self.in_channels))
        return None if image is None else np.array(image)  # off the cache's read-only map

    def _get_data(self, idx) -> Tuple[np.ndarray, np.ndarray]:
        """
        returns np.ndarray image (RGB for 3ch, multi-channel TIFF as-is for >3ch);
        targets as np.ndarray [[class_id, x1, y1, x2, y2]]
        """
        if self.coco_mode:
            return self._get_data_coco(idx)

        # Get image
        image_path = Path(self.split.iloc[idx].values[0])
        full_path = self.root_path / "images" / f"{image_path}"
        try:
            image = self._read_image(full_path)
        except ValueError as e:
            logger.warning(f"Skipping {full_path}: {e}")
            image = None
        except Exception as e:
            logger.warning(f"Skipping {full_path} (unreadable): {e}")
            image = None
        if image is None:
            return None

        height, width, _ = image.shape
        orig_size = torch.tensor([height, width])

        # Get labels
        labels_path = self.root_path / "labels" / f"{image_path.stem}.txt"
        targets = np.zeros((0, 5), dtype=np.float32)
        polys_abs = []  # per target row: list of (K, 2) abs polygon parts; may be []
        kpts_abs = np.zeros((0, self.kpt_shape[0], 3), np.float32) if self.kpt_shape else None

        if labels_path.exists() and labels_path.stat().st_size > 1:
            boxes_norm, polys_norm, kpts_norm = self._parse_labels(labels_path)

            if boxes_norm.shape[0] and self.use_one_class:
                boxes_norm[:, 0] = 0

            xyxy_abs = norm_xywh_to_abs_xyxy(boxes_norm[:, 1:5], height, width).astype(np.float32)
            targets = np.concatenate([boxes_norm[:, [0]], xyxy_abs], axis=1)  # [N,5]
            polys_abs = [
                [norm_poly_to_abs(p, height, width) for p in parts] for parts in polys_norm
            ]
            if kpts_norm is not None:
                kpts_abs = kpts_norm * np.array([width, height, 1], dtype=np.float32)
        # areas: the OKS scale, only COCO json carries it (None -> derived from the box)
        return image, targets, orig_size, polys_abs, kpts_abs, None

    def _get_data_coco(self, idx) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, list]:
        """Load image and annotations from pre-parsed COCO entries."""
        entry = self._coco_entries[idx]
        image_path = Path(entry["file_name"])
        full_path = self.root_path / "images" / str(image_path)
        try:
            image = self._read_image(full_path)
        except ValueError as e:
            logger.warning(f"Skipping {full_path}: {e}")
            image = None
        except Exception as e:
            logger.warning(f"Skipping {full_path} (unreadable): {e}")
            image = None
        if image is None:
            return None

        height, width, _ = image.shape
        orig_size = torch.tensor([height, width])

        targets = entry["targets"].copy()
        polys_abs = [[p.copy() for p in parts] for parts in entry["polys_abs"]]
        kpts_abs, areas = None, None
        if self.kpt_shape:
            kpts_abs, areas = entry["kpts_abs"].copy(), entry["areas"].copy()
        return image, targets, orig_size, polys_abs, kpts_abs, areas

    def _load_mosaic(self, idx):
        mosaic_targets = []
        mosaic_segments = []
        mosaic_kpts = []
        yc = int(random.uniform(self.target_h * 0.6, self.target_h * 1.4))
        xc = int(random.uniform(self.target_w * 0.6, self.target_w * 1.4))
        indices = [idx] + [random.randint(0, self.__len__() - 1) for _ in range(3)]

        mosaic_img = None
        for i_mosaic, m_idx in enumerate(indices):
            result = self._get_data(m_idx)
            # Retry with random indices if image is corrupt
            retries = 0
            while result is None and retries < 3:
                m_idx = random.randint(0, self.__len__() - 1)
                result = self._get_data(m_idx)
                retries += 1
            if result is None:
                return None
            img, targets, _, polys_abs, kpts_abs, _ = result
            (h, w, c) = img.shape[:3]

            if self.keep_ratio:
                scale_h = min(1.0 * self.target_h / h, 1.0 * self.target_w / w)
                scale_w = scale_h
            else:
                scale_h, scale_w = (1.0 * self.target_h / h, 1.0 * self.target_w / w)

            img = cv2.resize(
                img, (int(w * scale_w), int(h * scale_h)), interpolation=cv2.INTER_LINEAR
            )
            (h, w, c) = img.shape[:3]

            if mosaic_img is None:
                mosaic_img = np.full((self.target_h * 2, self.target_w * 2, c), 114, dtype=np.uint8)

            (l_x1, l_y1, l_x2, l_y2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                i_mosaic, xc, yc, w, h, self.target_h, self.target_w
            )

            mosaic_img[l_y1:l_y2, l_x1:l_x2] = img[s_y1:s_y2, s_x1:s_x2]
            padw, padh = l_x1 - s_x1, l_y1 - s_y1

            if targets.size > 0:
                targets = targets.copy()
                targets[:, 1] = scale_w * targets[:, 1] + padw
                targets[:, 2] = scale_h * targets[:, 2] + padh
                targets[:, 3] = scale_w * targets[:, 3] + padw
                targets[:, 4] = scale_h * targets[:, 4] + padh
            mosaic_targets.append(targets)
            if kpts_abs is not None:
                kpts_abs = kpts_abs.copy()
                kpts_abs[..., 0] = kpts_abs[..., 0] * scale_w + padw
                kpts_abs[..., 1] = kpts_abs[..., 1] * scale_h + padh
                mosaic_kpts.append(kpts_abs)

            # adjust polygons 1:1 with targets rows (each row = list of parts)
            for parts in polys_abs:
                scaled = []
                for p in parts:
                    pp = p.astype(np.float32).copy()
                    pp[:, 0] = pp[:, 0] * scale_w + padw
                    pp[:, 1] = pp[:, 1] * scale_h + padh
                    scaled.append(pp)
                mosaic_segments.append(scaled)

        if len(mosaic_targets):
            mosaic_targets = np.concatenate(mosaic_targets, 0)

            # Clip polygons to the mosaic canvas and update bboxes from clipped polygons
            canvas_w, canvas_h = 2 * self.target_w, 2 * self.target_h
            clipped_segments = []
            valid_indices = []
            for i, parts in enumerate(mosaic_segments):
                if not parts:
                    # detection-only annotation (no polygon) - keep the box
                    clipped_segments.append([])
                    valid_indices.append(i)
                    continue
                kept = [
                    c
                    for c in (clip_polygon_to_rect(p, canvas_w, canvas_h) for p in parts)
                    if c.size >= 6  # At least 3 points for a valid polygon
                ]
                if kept:
                    clipped_segments.append(kept)
                    valid_indices.append(i)
                    # Update bbox from the union of the surviving parts
                    all_pts = np.concatenate(kept, axis=0)
                    mosaic_targets[i, 1:5] = [*all_pts.min(axis=0), *all_pts.max(axis=0)]
                # else: every part clipped away - drop box and segment

            # keep only rows whose polygon survived clipping (det-only rows always kept)
            mosaic_targets = mosaic_targets[valid_indices]
            mosaic_segments = clipped_segments
            if mosaic_kpts:
                mosaic_kpts = np.concatenate(mosaic_kpts, 0)[valid_indices]
                # points of a tile's cropped-off part: the affine view can show gray border
                # there, so they must not stay labeled
                x, y = mosaic_kpts[..., 0], mosaic_kpts[..., 1]
                off = (x < 0) | (x > canvas_w) | (y < 0) | (y > canvas_h)
                mosaic_kpts[off, 2] = 0

            # Clip bboxes (for detection-only annotations that don't have polygons)
            np.clip(mosaic_targets[:, 1], 0, canvas_w, out=mosaic_targets[:, 1])
            np.clip(mosaic_targets[:, 2], 0, canvas_h, out=mosaic_targets[:, 2])
            np.clip(mosaic_targets[:, 3], 0, canvas_w, out=mosaic_targets[:, 3])
            np.clip(mosaic_targets[:, 4], 0, canvas_h, out=mosaic_targets[:, 4])

        mosaic_kpts = (
            np.asarray(mosaic_kpts, np.float32).reshape(len(mosaic_targets), self.kpt_shape[0], 3)
            if self.kpt_shape
            else None
        )
        mosaic_img, mosaic_targets, mosaic_segs, mosaic_kpts = random_affine(
            mosaic_img,
            mosaic_targets if len(mosaic_targets) else np.zeros((0, 5), dtype=np.float32),
            mosaic_segments if len(mosaic_segments) else [],
            target_size=(self.target_w, self.target_h),
            degrees=self.degrees,
            translate=self.translate,
            scales=self.mosaic_scale,
            shear=self.shear,
            kpts=mosaic_kpts,
        )

        # remove tiny boxes after affine
        if mosaic_targets.shape[0]:
            box_heights = mosaic_targets[:, 3] - mosaic_targets[:, 1]
            box_widths = mosaic_targets[:, 4] - mosaic_targets[:, 2]
            keep = np.minimum(box_heights, box_widths) > 1
            mosaic_targets = mosaic_targets[keep]
            mosaic_segs = [p for p, k in zip(mosaic_segs, keep) if k]
            if mosaic_kpts is not None:
                mosaic_kpts = mosaic_kpts[keep]
        else:
            mosaic_segs = []
        if mosaic_kpts is not None:
            mosaic_kpts = kpts_to_canvas(mosaic_kpts, self.target_h, self.target_w)

        image = self.mosaic_transform(image=mosaic_img)["image"]
        labels = torch.tensor(mosaic_targets[:, 0], dtype=torch.int64)
        boxes = torch.tensor(mosaic_targets[:, 1:], dtype=torch.float32)

        # rasterize masks from transformed polygons
        if self.return_masks and len(mosaic_segs):
            H, W = self.target_h, self.target_w
            masks = [poly_abs_to_mask(parts, H, W) for parts in mosaic_segs]
            masks_t = torch.from_numpy(np.stack(masks, 0)).to(torch.uint8)
        else:
            masks_t = torch.zeros((0, self.target_h, self.target_w), dtype=torch.uint8)
        return image, labels, boxes, masks_t, (self.target_h, self.target_w), mosaic_kpts

    def close_mosaic(self):
        self.mosaic_prob = 0.0
        if is_main_process():
            logger.info("Closing mosaic")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        returns
            image: CHW tensor
            labels: (N,) long
            boxes: (N,4) normalized xywh
            masks_t: (N,H,W) uint8 (possibly N=0)
            image_path: Path
            orig_size: torch.tensor([H, W])
            polys_out: per row, list of (K,2) absolute polygon parts at ORIGINAL resolution,
                aligned with labels/boxes - only for val/test segmentation eval, else None.
            kpts: (N,K,3) [x, y, v], x/y normalized to the returned image - task=kpts, else None
            areas: (N,) COCO annotation areas at ORIGINAL resolution (OKS scale) - only for
                val/test COCO json, else None.
        """
        image_path = Path(self.split.iloc[idx].values[0])
        # Original-resolution GT polygons, for val/test eval.
        polys_out = None
        kpts, areas_out = None, None
        if random.random() < self.mosaic_prob:
            mosaic_result = self._load_mosaic(idx)
            if mosaic_result is None:
                return None
            image, labels, boxes, masks_t, orig_size, kpts = mosaic_result
        else:
            result = self._get_data(idx)  # boxes in abs xyxy format
            if result is None:
                return None
            image, targets, orig_size, polys_abs, kpts_abs, areas = result

            if self.ignore_background and np.all(targets == 0) and self.mode == "train":
                return None

            # remove tiny objects
            if targets.shape[0]:
                box_heights = targets[:, 3] - targets[:, 1]
                box_widths = targets[:, 4] - targets[:, 2]
                keep = np.minimum(box_heights, box_widths) > 0
                targets = targets[keep]
                polys_abs = [p for p, k in zip(polys_abs, keep) if k]
                kpts_abs = kpts_abs[keep] if kpts_abs is not None else None
                areas = areas[keep] if areas is not None else None
            else:
                polys_abs = []

            masks_list = []
            if self.return_masks and len(polys_abs) > 0:
                H, W = image.shape[0], image.shape[1]
                masks_list = [poly_abs_to_mask(parts, H, W) for parts in polys_abs]  # orig shape

            # Apply transformations
            extra = {"masks": masks_list} if self.return_masks else {}
            if self.kpt_shape:  # flat N*K list; v rides along as an extra column
                extra["keypoints"] = kpts_abs.reshape(-1, 3)
            transformed = self.transform(
                image=image,
                bboxes=targets[:, 1:],
                class_labels=targets[:, 0],
                box_indices=list(range(len(targets))),
                **extra,
            )
            surviving_indices = [int(i) for i in transformed.get("box_indices", [])]
            if self.kpt_shape:
                kpts_abs = np.asarray(transformed["keypoints"], np.float32)[:, :3]
                kpts_abs = kpts_abs.reshape(len(targets), self.kpt_shape[0], 3)[surviving_indices]
                kpts = kpts_to_canvas(kpts_abs, *transformed["image"].shape[1:])
                if areas is not None and self.mode != "train":
                    areas_out = torch.from_numpy(areas[surviving_indices])

            if self.return_masks:
                masks_all = transformed.get("masks", [])

                # Albumentations filters bboxes (and label_fields) but NOT masks.
                # Use surviving_indices to select only masks corresponding to surviving boxes.
                if masks_all and surviving_indices:
                    masks = [masks_all[int(i)] for i in surviving_indices]
                    masks_t = torch.stack([m.squeeze().to(dtype=torch.uint8) for m in masks], dim=0)
                    surviving_polys = [polys_abs[int(i)] for i in surviving_indices]
                else:
                    masks_t = torch.zeros(
                        (0, transformed["image"].shape[1], transformed["image"].shape[2]),
                        dtype=torch.uint8,
                    )
                    surviving_polys = []

                if self.mode != "train":
                    polys_out = surviving_polys
            else:
                masks_t = torch.zeros(
                    (0, transformed["image"].shape[1], transformed["image"].shape[2]),
                    dtype=torch.uint8,
                )

            image = transformed["image"]  # RGB, CHW
            boxes = torch.as_tensor(
                np.array(transformed["bboxes"]), dtype=torch.float32
            )  # abs xyxy
            labels = torch.as_tensor(np.array(transformed["class_labels"]), dtype=torch.int64)

        if kpts is not None:
            kpts = torch.from_numpy(kpts)
        if self.debug_img_processing and idx <= self.cases_to_debug:
            kpts_abs = None
            if kpts is not None:
                kpts_abs = kpts * torch.tensor([image.shape[2], image.shape[1], 1])
            self._debug_image(idx, image, boxes, labels, image_path, masks=masks_t, kpts=kpts_abs)

        # return back to normalized format for model
        boxes = torch.tensor(
            abs_xyxy_to_norm_xywh(boxes, image.shape[1], image.shape[2]), dtype=torch.float32
        )
        return image, labels, boxes, masks_t, image_path, orig_size, polys_out, kpts, areas_out

    def __len__(self):
        return len(self.split)


class SemSegDataset(Dataset):
    """Dense per-pixel labels for task=sem_seg.

    Layout: images/<stem>.<ext> + labels/<stem>.png (single channel uint8,
    pixel value = class id; ignore_index excluded from loss and metrics).
    Masks always use NEAREST interpolation (LINEAR corrupts integer class ids)
    and every pad-introducing aug fills the mask with ignore_index.
    """

    def __init__(
        self,
        img_size: Tuple[int, int],  # h, w
        root_path: Path,
        split: pd.DataFrame,
        debug_img_processing: bool,
        mode: str,
        cfg: DictConfig,
    ) -> None:
        self.root_path = root_path
        self.split = split
        self.target_h, self.target_w = img_size
        self.in_channels = int(cfg.train.in_channels)
        self.norm = ([0.0] * self.in_channels, [1.0] * self.in_channels)
        self.debug_img_processing = debug_img_processing
        self.debug_img_path = Path(cfg.train.debug_img_path)
        self.mode = mode
        self.label_to_name = cfg.train.label_to_name
        self.ignore_index = int(cfg.train.sem_seg.ignore_index)
        self.cases_to_debug = 20
        # dense-mask mosaic shares the box path's mosaic_augs knobs (affine warps img+mask)
        self.mosaic_scale = cfg.train.mosaic_augs.mosaic_scale
        self.degrees = cfg.train.mosaic_augs.degrees
        self.translate = cfg.train.mosaic_augs.translate
        self.shear = cfg.train.mosaic_augs.shear
        # shared-memory so close_mosaic() reaches persistent workers (mirrors CustomDataset)
        self._shared_flags = torch.zeros(1).share_memory_()
        self.mosaic_prob = resolve_mosaic_prob(cfg) if mode == "train" else 0.0
        self.ignore_background = False
        self.keep_ratio = cfg.train.keep_ratio
        self.image_cache = bool(cfg.train.get("cache_images", False))
        self._init_augs(cfg)

    @property
    def mosaic_prob(self) -> float:
        return float(self._shared_flags[0])

    @mosaic_prob.setter
    def mosaic_prob(self, value: float) -> None:
        self._shared_flags[0] = float(value)

    def _init_augs(self, cfg) -> None:
        pad_color = tuple([114] * self.in_channels)
        if self.keep_ratio:
            # letterbox img (LINEAR/114) + dense mask (NEAREST/ignore_index); scaleup=True to match
            # the /infer letterbox() default so train-eval mIoU == bench mIoU
            resize = [
                LetterboxRect(
                    height=self.target_h,
                    width=self.target_w,
                    color=pad_color,
                    scaleup=True,
                    dense_mask=True,
                    mask_fill=self.ignore_index,
                    always_apply=True,
                )
            ]
        else:
            resize = [
                A.Resize(
                    self.target_h,
                    self.target_w,
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=MASK_RESIZE,
                )
            ]
        norm = [A.Normalize(mean=self.norm[0], std=self.norm[1]), ToTensorV2()]

        if self.mode == "train":
            augs = [
                A.CoarseDropout(
                    num_holes_range=(1, 2),
                    hole_height_range=(0.05, 0.15),
                    hole_width_range=(0.05, 0.15),
                    fill_mask=self.ignore_index,  # don't supervise classes under occluders
                    p=cfg.train.augs.coarse_dropout,
                ),
                A.RandomBrightnessContrast(p=cfg.train.augs.brightness),
                A.RandomGamma(p=cfg.train.augs.gamma),
                A.Blur(p=cfg.train.augs.blur),
                A.GaussNoise(p=cfg.train.augs.noise, std_range=(0.1, 0.2)),
                A.Affine(rotate=[90, 90], p=cfg.train.augs.rotate_90, fit_output=True),
                A.HorizontalFlip(p=cfg.train.augs.left_right_flip),
                A.VerticalFlip(p=cfg.train.augs.up_down_flip),
                A.Rotate(
                    limit=cfg.train.augs.rotation_degree,
                    p=cfg.train.augs.rotation_p,
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=pad_color,
                    fill_mask=self.ignore_index,
                ),
            ]
            if self.in_channels == 3:
                augs.insert(5, A.ToGray(p=cfg.train.augs.to_gray))
            augs = photometric_augs(cfg, self.in_channels) + augs

            # scale-jitter + crop after the deployment-identical resize (mosaic alternative)
            jitter = cfg.train.augs.scale_jitter
            post_resize = []
            if jitter:
                lo, hi = float(jitter[0]), float(jitter[1])
                post_resize = [
                    A.RandomScale(
                        scale_limit=(lo - 1.0, hi - 1.0), mask_interpolation=MASK_RESIZE, p=1.0
                    ),
                    A.PadIfNeeded(
                        min_height=self.target_h,
                        min_width=self.target_w,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=pad_color,
                        fill_mask=self.ignore_index,
                        position="random",
                    ),
                    A.RandomCrop(self.target_h, self.target_w),
                ]
            self.transform = A.Compose(augs + resize + post_resize + norm)
            # mosaic already emits a target-size affine crop -> augs + resize (snaps any aug size
            # drift back to target, e.g. Affine fit_output) + norm; skips scale_jitter (affine's job)
            self.mosaic_transform = A.Compose(augs + resize + norm)
        elif self.mode in ["val", "test", "bench"]:
            self.transform = A.Compose(resize + norm)
        else:
            raise ValueError(
                f"Unknown mode: {self.mode}, choose from ['train', 'val', 'test', 'bench']"
            )

    def _debug_image(self, idx, image: torch.Tensor, sem_mask: torch.Tensor, img_path: Path):
        mean = np.array(self.norm[0]).reshape(-1, 1, 1)
        std = np.array(self.norm[1]).reshape(-1, 1, 1)
        image_np = image.cpu().numpy() * std + mean
        image_np = np.transpose(image_np, (1, 2, 0))[:, :, :3]
        image_np = np.ascontiguousarray(np.clip(image_np * 255.0, 0, 255).astype(np.uint8))
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        palette = sem_seg_palette(len(self.label_to_name))
        image_np = overlay_sem_seg(
            image_np,
            sem_mask.cpu().numpy().astype(np.uint8),
            palette,
            ignore_index=self.ignore_index,
        )
        save_dir = self.debug_img_path / self.mode
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / f"{idx}_idx_{img_path.stem}_debug.jpg"), image_np)

    def _read(self, path: Path, read: Callable) -> Optional[np.ndarray]:
        if not self.image_cache:
            return read(path)
        arr = cached_read(path, self.root_path, read)
        return None if arr is None else np.array(arr)  # off the cache's read-only map

    def _load_image_mask(self, idx: int):
        """Load one (image HWC, mask HW) pair at native resolution, or None if unreadable."""
        image_path = Path(self.split.iloc[idx].values[0])
        full_path = self.root_path / "images" / f"{image_path}"
        try:
            image = self._read(full_path, lambda p: read_image_rgb(p, self.in_channels))
        except ValueError as e:
            logger.warning(f"Skipping {full_path}: {e}")
            return None
        if image is None:
            return None
        mask_path = self.root_path / "labels" / f"{image_path.stem}.png"
        mask = self._read(mask_path, lambda p: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        if mask is None:
            logger.warning(f"Skipping {full_path}: can't read mask")
            return None
        invalid = (mask >= len(self.label_to_name)) & (mask != self.ignore_index)
        if invalid.any():
            raise ValueError(
                f"{mask_path}: class id {int(mask[invalid][0])} >= num_classes="
                f"{len(self.label_to_name)} (ignore_index={self.ignore_index}); "
                "masks must use contiguous label_to_name ids"
            )
        return image, mask

    def _load_mosaic(self, idx: int):
        """4-image mosaic for dense masks: mirrors the box-path mosaic but tiles the label map
        alongside the image (NEAREST, ignore_index fill) - no polygons needed since the mask is
        just a second image plane. Tiles into a 2H x 2W canvas at a jittered junction, then affine-
        warps a target-size window out of it (scale/translate/shear from mosaic_augs; image
        LINEAR/114, mask NEAREST/ignore_index) - the scale jitter + crop the box path gets."""
        H, W = self.target_h, self.target_w
        yc = int(random.uniform(H * 0.6, H * 1.4))
        xc = int(random.uniform(W * 0.6, W * 1.4))
        indices = [idx] + [random.randint(0, len(self.split) - 1) for _ in range(3)]
        img4 = np.full((H * 2, W * 2, self.in_channels), 114, dtype=np.uint8)
        mask4 = np.full((H * 2, W * 2), self.ignore_index, dtype=np.uint8)
        for i, m_idx in enumerate(indices):
            r, retries = self._load_image_mask(m_idx), 0
            while r is None and retries < 3:
                r = self._load_image_mask(random.randint(0, len(self.split) - 1))
                retries += 1
            if r is None:
                return None
            img, mask = r
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (W, H), interpolation=MASK_RESIZE)
            (lx1, ly1, lx2, ly2), (sx1, sy1, sx2, sy2) = get_mosaic_coordinate(
                i, xc, yc, W, H, H, W
            )
            img4[ly1:ly2, lx1:lx2] = img[sy1:sy2, sx1:sx2]
            mask4[ly1:ly2, lx1:lx2] = mask[sy1:sy2, sx1:sx2]
        M, _ = get_transform_matrix(
            img4.shape[:2], (W, H), self.degrees, self.mosaic_scale, self.shear, self.translate
        )
        img4 = cv2.warpAffine(
            img4,
            M[:2],
            dsize=(W, H),
            flags=cv2.INTER_LINEAR,
            borderValue=tuple([114] * self.in_channels),
        )
        mask4 = cv2.warpAffine(
            mask4, M[:2], dsize=(W, H), flags=cv2.INTER_NEAREST, borderValue=self.ignore_index
        )
        return img4, mask4

    def close_mosaic(self):
        self.mosaic_prob = 0.0
        logger.info("Closing mosaic")

    def __getitem__(self, idx: int):
        """returns (image CHW float, sem_mask (H,W) long, image_path, orig_size (H,W))"""
        image_path = Path(self.split.iloc[idx].values[0])
        if self.mosaic_prob and random.random() < self.mosaic_prob:
            mosaic = self._load_mosaic(idx)
            if mosaic is None:
                return None
            image, sem_mask = mosaic
            orig_size = torch.tensor([self.target_h, self.target_w])  # train-only; orig res unused
            transformed = self.mosaic_transform(image=image, mask=sem_mask)  # already target-size
        else:
            r = self._load_image_mask(idx)
            if r is None:
                return None
            image, sem_mask = r
            orig_size = torch.tensor(image.shape[:2])
            transformed = self.transform(image=image, mask=sem_mask)

        image_t = transformed["image"]
        sem_mask_t = transformed["mask"].long()

        if self.debug_img_processing and idx <= self.cases_to_debug:
            self._debug_image(idx, image_t, sem_mask_t, image_path)
        return image_t, sem_mask_t, image_path, orig_size

    def __len__(self):
        return len(self.split)


def sem_seg_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None, None, None
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [{"sem_mask": item[1], "orig_size": item[3]} for item in batch]
    img_paths = [item[2] for item in batch]
    return images, targets, img_paths


def load_class_pixels(root_path: Path, split: pd.DataFrame, ignore_index: int) -> Dict:
    """Cache raw pixel counts; filter ignore_index on each call so configs can share the cache."""
    names = [f"{Path(p).stem}.png" for p in split.iloc[:, 0]]
    cache = root_path / "class_presence.json"
    files = {}
    for name in names:
        stat = (root_path / "labels" / name).stat()
        files[name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    counts = None
    try:
        cached = json.loads(cache.read_text())
        if isinstance(cached, dict) and cached.get("version") == 1 and cached.get("files") == files:
            candidate = cached.get("counts")
            if (
                isinstance(candidate, dict)
                and set(candidate) == set(names)
                and all(
                    isinstance(pixels, dict)
                    and all(c.isdecimal() and type(n) is int and n > 0 for c, n in pixels.items())
                    for pixels in candidate.values()
                )
            ):
                counts = candidate
    except (OSError, ValueError):
        pass  # Missing, interrupted, or malformed caches can be rebuilt from the masks.

    def scan(name):
        mask = cv2.imread(str(root_path / "labels" / name), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"can't read mask {root_path / 'labels' / name}")
        ids, n = np.unique(mask, return_counts=True)
        return {str(c): int(k) for c, k in zip(ids, n)}

    if counts is None:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = dict(zip(names, pool.map(scan, names)))
        fd, temporary = tempfile.mkstemp(dir=cache.parent, prefix=f".{cache.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump({"version": 1, "files": files, "counts": counts}, stream)
            os.replace(temporary, cache)
        finally:
            Path(temporary).unlink(missing_ok=True)
        logger.info(f"Scanned class pixels of {len(names)} masks in {time.time() - t0:.1f}s")
    return {
        name: {c: n for c, n in pixels.items() if int(c) != ignore_index}
        for name, pixels in counts.items()
    }


def rfs_weights(counts: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """LVIS repeat-factor sampling (arXiv:1908.03195) from an (images, classes) count matrix.
    f_c = share of images containing c, r_c = max(1, sqrt(t / f_c)), image weight = max r_c over
    its classes, 1 for background-only images. LVIS's t = 0.001 suits its 1203 classes; with few
    classes it would never fire, so t = 1 (r_c = 1 / sqrt(f_c)). No image drops out."""
    has = counts > 0
    f = has.mean(0)
    r = np.maximum(1.0, np.sqrt(threshold / np.maximum(f, 1e-12)))
    return (has * r).max(1, initial=1.0)


class Loader:
    def __init__(
        self,
        root_path: Path,
        img_size: Tuple[int, int],
        batch_size: int,
        num_workers: int,
        cfg: DictConfig,
        debug_img_processing: bool = False,
    ) -> None:
        self.root_path = root_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cfg = cfg
        self.task = str(cfg.task).lower()
        self.use_one_class = cfg.train.use_one_class
        self.coco_dataset = cfg.train.get("coco_dataset", False)
        if self.task == "sem_seg" and self.coco_dataset:
            raise ValueError("task=sem_seg expects PNG masks (labels/), not COCO JSON")
        self.debug_img_processing = debug_img_processing
        self.kpt_shape = kpt_config(cfg)[0] if self.task == "kpts" else None
        self.coco_annotations = {"train": None, "val": None, "test": None}
        self._get_splits()
        self.class_names = list(cfg.train.label_to_name.values())
        # shared memory: the trainer zeroes it for the clean final epochs, workers run the collate
        self._multiscale_prob = torch.zeros(1).share_memory_()
        self.multiscale_prob = cfg.train.augs.multiscale_prob
        self.multiscale_range = cfg.train.augs.get("multiscale_range")
        if self.multiscale_range is not None:
            lo, hi = (int(v) for v in self.multiscale_range)
            if lo % 32 or hi % 32 or not 32 <= lo <= hi:
                raise ValueError(
                    "train.augs.multiscale_range must be [min, max] with multiples of 32, "
                    f"got {self.multiscale_range}"
                )
            self.multiscale_range = (lo, hi)
        self.train_sampler = None

    @property
    def multiscale_prob(self) -> float:
        return float(self._multiscale_prob)

    @multiscale_prob.setter
    def multiscale_prob(self, value: float) -> None:
        self._multiscale_prob[0] = float(value)

    def _get_splits(self) -> None:
        self.splits = {"train": None, "val": None, "test": None}
        if self.coco_dataset:
            self._get_splits_coco()
        else:
            self._get_splits_yolo()
        assert len(self.splits["train"]) and len(self.splits["val"]), (
            f"Train and Val splits must be present at {self.root_path}"
        )

    def _get_splits_yolo(self) -> None:
        for split_name in self.splits:
            if (self.root_path / f"{split_name}.csv").exists():
                self.splits[split_name] = pd.read_csv(
                    self.root_path / f"{split_name}.csv", header=None
                )
            else:
                self.splits[split_name] = []

    def _get_splits_coco(self) -> None:
        for split_name in self.splits:
            json_path = self.root_path / f"{split_name}.json"
            if json_path.exists():
                entries, _ = load_coco_split(
                    json_path,
                    use_one_class=self.use_one_class,
                    num_kpts=self.kpt_shape[0] if self.kpt_shape else 0,
                )
                self.splits[split_name] = pd.DataFrame([e["file_name"] for e in entries])
                self.coco_annotations[split_name] = entries
                if is_main_process():
                    logger.info(f"Loaded {len(entries)} images from {json_path.name}")
            else:
                self.splits[split_name] = []

    def _get_label_stats(self) -> Dict:
        if self.use_one_class:
            classes = {"target": 0}
        else:
            classes = {class_name: 0 for class_name in self.class_names}

        if self.coco_dataset:
            for coco_anns in self.coco_annotations.values():
                if coco_anns is None:
                    continue
                for entry in coco_anns:
                    targets = entry["targets"]
                    if targets.shape[0] == 0:
                        continue
                    for class_id in targets[:, 0]:
                        if self.use_one_class:
                            classes["target"] += 1
                        else:
                            classes[self.class_names[int(class_id)]] += 1
        else:
            self._train_kpt_flags = []  # for _check_kpt_flags, saves a second parse
            for split_name, split in self.splits.items():
                if not np.any(split):
                    continue
                for image_path in split.iloc[:, 0]:
                    labels_path = self.root_path / "labels" / f"{Path(image_path).stem}.txt"
                    if not (labels_path.exists() and labels_path.stat().st_size > 1):
                        continue
                    if self.kpt_shape:
                        targets, kpts = parse_yolo_pose_file(labels_path, self.kpt_shape)
                        if split_name == "train":
                            self._train_kpt_flags.append(kpts[..., 2])
                    else:
                        targets, _ = parse_yolo_label_file(labels_path)
                    if targets.ndim == 1:
                        targets = targets.reshape(1, -1)
                    labels = targets[:, 0]
                    for class_id in labels:
                        if self.use_one_class:
                            classes["target"] += 1
                        else:
                            classes[self.class_names[int(class_id)]] += 1
        return classes

    def _get_amount_of_background(self):
        if self.coco_dataset:
            count = 0
            for coco_anns in self.coco_annotations.values():
                if coco_anns is None:
                    continue
                for entry in coco_anns:
                    if entry["targets"].shape[0] == 0:
                        count += 1
            return count

        labels = set()
        for label_path in (self.root_path / "labels").iterdir():
            if not label_path.stat().st_size:
                label_path.unlink()  # remove empty txt files
            elif not (label_path.stem.startswith(".") and label_path.name == "labels.txt"):
                labels.add(label_path.stem)

        raw_split_images = set()
        for split in self.splits.values():
            if np.any(split):
                raw_split_images.update(split.iloc[:, 0].values)

        split_images = []
        for split_image in raw_split_images:
            split_images.append(Path(split_image).stem)

        images = {
            f.stem for f in (self.root_path / "images").iterdir() if not f.stem.startswith(".")
        }
        images = images.intersection(split_images)
        return len(images - labels)

    def _build_dataloader_impl(
        self, dataset: Dataset, shuffle: bool = False, distributed: bool = False
    ) -> DataLoader:
        collate_fn = self.val_collate_fn
        if dataset.mode == "train":
            collate_fn = self.train_collate_fn
        if self.task == "sem_seg":
            collate_fn = sem_seg_collate_fn

        sampler = None
        shuffle_flag = shuffle
        rare_class_sampling = self.cfg.train.get("rare_class_sampling", False)

        if distributed:
            # Use DistributedSampler for both train and val/test in DDP mode
            # For val/test: shuffle=False, drop_last=False to ensure all samples are evaluated
            sampler = DistributedSampler(
                dataset, shuffle=(shuffle and dataset.mode == "train"), drop_last=False
            )
            shuffle_flag = False  # cannot use shuffle=True when sampler is set
        elif dataset.mode == "train" and shuffle and rare_class_sampling:
            sampler = self._rare_class_sampler(dataset)
            shuffle_flag = False

        dl_kwargs = dict(
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle_flag,
            sampler=sampler,
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
            pin_memory=True,
        )
        if self.num_workers > 0:
            dl_kwargs["prefetch_factor"] = 2
            # Only train benefits from persistent workers (avoids re-forking from a
            # post-validation bloated parent each epoch). Val/test run briefly once
            # per epoch; keeping their workers alive is pure RAM overhead.
            dl_kwargs["persistent_workers"] = dataset.mode == "train"

        dataloader = DataLoader(dataset, **dl_kwargs)

        if dataset.mode == "train":
            self.train_sampler = sampler

        return dataloader

    def _rare_class_sampler(self, dataset: Dataset) -> WeightedRandomSampler:
        """Repeat-factor sampling on per-image class presence: label PNGs (sem_seg) or instance
        labels (detect/segment)"""
        counts = np.zeros((len(dataset.split), len(self.class_names)))
        if self.task == "sem_seg":
            pixels = load_class_pixels(self.root_path, dataset.split, dataset.ignore_index)
            for i, p in enumerate(dataset.split.iloc[:, 0]):
                for c, n in pixels[f"{Path(p).stem}.png"].items():
                    class_id = int(c)
                    if not 0 <= class_id < len(self.class_names):
                        raise ValueError(
                            f"{self.root_path / 'labels' / f'{Path(p).stem}.png'}: class id "
                            f"{class_id} outside label_to_name ids 0..{len(self.class_names) - 1} "
                            f"(ignore_index={dataset.ignore_index})"
                        )
                    counts[i, class_id] = n
        else:
            for i, labels in enumerate(dataset.label_classes()):
                np.add.at(counts[i], labels, 1)
        w = rfs_weights(counts)
        if is_main_process():
            has = counts > 0
            before, after = has.mean(0), (w / w.sum()) @ has  # share of drawn images with c
            info = ", ".join(
                f"{self.class_names[c]} {before[c]:.0%}->{after[c]:.0%}"
                for c in np.argsort(before)[:5]
            )
            logger.info(f"Rare-class sampling on (repeat-factor, t=1), rarest classes: {info}")
        gen = torch.Generator().manual_seed(int(self.cfg.train.seed))
        return WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), len(w), replacement=True, generator=gen
        )

    def _make_dataset(self, split: str, mode: Optional[str] = None) -> Dataset:
        """`split` picks the data; `mode` overrides the dataset mode (bench reuses val/test)."""
        mode = mode or split
        if self.task == "sem_seg":
            return SemSegDataset(
                self.img_size,
                self.root_path,
                self.splits[split],
                self.debug_img_processing,
                mode=mode,
                cfg=self.cfg,
            )
        return CustomDataset(
            self.img_size,
            self.root_path,
            self.splits[split],
            self.debug_img_processing,
            mode=mode,
            cfg=self.cfg,
            coco_annotations=self.coco_annotations[split],
        )

    def build_dataloaders(
        self, distributed: bool = False
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        train_ds = self._make_dataset("train")
        val_ds = self._make_dataset("val")

        train_loader = self._build_dataloader_impl(train_ds, shuffle=True, distributed=distributed)
        val_loader = self._build_dataloader_impl(val_ds, shuffle=False, distributed=distributed)

        test_loader = None
        test_ds = []
        if len(self.splits["test"]):
            test_ds = self._make_dataset("test")
            test_loader = self._build_dataloader_impl(
                test_ds, shuffle=False, distributed=distributed
            )

        if is_main_process():
            logger.info(
                f"Images in train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}"
            )
            if self.task != "sem_seg":  # object/background stats are box-label based
                obj_stats = self._get_label_stats()
                sorted_obj_stats = dict(
                    sorted(obj_stats.items(), key=lambda item: item[1], reverse=True)
                )
                logger.info(
                    f"Objects count: {', '.join(f'{key}: {value}' for key, value in sorted_obj_stats.items())}"
                )
                logger.info(f"Background images: {self._get_amount_of_background()}")
            if self.kpt_shape and self.kpt_shape[1] == 3:
                self._check_kpt_flags()
        return train_loader, val_loader, test_loader

    def _check_kpt_flags(self) -> None:
        """The visible head learns occlusion only from v=1 points - say so when there are none.
        YOLO flags come from the _get_label_stats pass."""
        if self.coco_dataset:
            flags = [e["kpts_abs"][..., 2] for e in self.coco_annotations["train"]]
        else:
            flags = self._train_kpt_flags
        flags = np.concatenate([f.reshape(-1) for f in flags]) if flags else np.zeros(0)
        n_occluded, n_labeled = int((flags == 1).sum()), int((flags > 0).sum())
        logger.info(f"Train keypoints: {n_labeled} labeled, {n_occluded} occluded (v=1)")
        if n_labeled and not n_occluded:
            logger.warning(
                "No occluded (v=1) keypoints in the train split: the visible score can't learn "
                "occlusion and will stay ~1"
            )

    def _collate_fn(self, batch) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Input: List[Tuple[Tensor[channel, height, width], Tensor[labels], Tensor[boxes]], ...]
        where each tuple is a an item in a batch...]
        """
        batch = [item for item in batch if item is not None]
        if len(batch) == 0:
            return None, None, None
        images = []
        targets = []
        img_paths = []

        for item in batch:
            target_dict = {
                "labels": item[1],
                "boxes": item[2],
                "masks": item[3],
                "orig_size": item[5],
                "polys": item[6],
                "kpts": item[7],
                "areas": item[8],
            }
            images.append(item[0])
            targets.append(target_dict)
            img_paths.append(item[4])

        images = torch.stack(images, dim=0)
        return images, targets, img_paths

    def val_collate_fn(self, batch) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        return self._collate_fn(batch)

    def train_collate_fn(
        self, batch
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        During traing add multiscale augmentation to the batch
        """
        images, targets, img_paths = self._collate_fn(batch)

        if random.random() < self.multiscale_prob:
            if self.multiscale_range:
                side = random.randrange(self.multiscale_range[0], self.multiscale_range[1] + 1, 32)
                new_h, new_w = multiscale_size(images.shape[2], images.shape[3], side)
            else:
                offset = random.choice([-2, -1, 1, 2]) * 32
                new_h = images.shape[2] + offset
                new_w = images.shape[3] + offset

            # boxes are normalized, so only image should be resized
            images = torch.nn.functional.interpolate(
                images, size=(new_h, new_w), mode="bilinear", align_corners=False
            )

            for t in targets:
                m = t["masks"]
                if m.numel() == 0:
                    continue
                m = m.unsqueeze(1).float()  # (N,1,H,W)
                m = torch.nn.functional.interpolate(
                    m, size=(new_h, new_w), mode="bilinear", align_corners=False
                )
                t["masks"] = (m.squeeze(1) > 0.5).to(torch.uint8)  # back to (N,H,W)
        return images, targets, img_paths
