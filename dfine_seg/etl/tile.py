"""`dfine tile`: cut the dataset into train.tiling tiles, for training.

Every split present (train / val / test) is cut on the grid inference uses (tile_windows) into
<train.data_path>/tiles_<h>x<w>/, in the dataset's own format: YOLO txt, COCO json or sem_seg PNG
masks. Tiles are lossless PNG (.npy inputs stay .npy), so training sees the source pixels.
Training reads that folder whenever train.tiling is set; export, bench and infer keep the full
images and run them tile by tile. Re-run after changing the labels or the tiling."""

import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import hydra
import numpy as np
import pandas as pd
from loguru import logger
from omegaconf import DictConfig
from tqdm import tqdm

from dfine_seg.config.resolve import CONFIG_NAME, config_dir
from dfine_seg.dl.dataset import (
    load_coco_split,
    parse_yolo_label_file,
    parse_yolo_pose_file,
    read_image_hwc,
)
from dfine_seg.dl.utils import (
    TILES_META,
    clip_polygon_to_rect,
    norm_poly_to_abs,
    norm_xywh_to_abs_xyxy,
    tiles_dir,
    tiling_meta,
)
from dfine_seg.infer.tiler import tile_windows


def crop_labels(win, targets, polys_abs, kpts_abs, areas, min_visible: float = 0.1):
    """Full-image labels -> labels of tile `win` (x0, y0, x1, y1), in tile pixels. A box stays
    when at least `min_visible` of its area is inside the tile; polygons are clipped to the tile
    and rebuild their box; keypoints outside the tile get v=0 ("not there")."""
    x0, y0, x1, y1 = win
    w, h = x1 - x0, y1 - y0
    t = targets.copy()
    t[:, 1:] -= np.float32([x0, y0, x0, y0])
    area = (t[:, 3] - t[:, 1]) * (t[:, 4] - t[:, 2])
    t[:, [1, 3]] = t[:, [1, 3]].clip(0, w)
    t[:, [2, 4]] = t[:, [2, 4]].clip(0, h)
    inside = (t[:, 3] - t[:, 1]) * (t[:, 4] - t[:, 2])
    keep = (inside > 0) & (inside >= min_visible * area)
    polys = []
    for i, parts in enumerate(polys_abs):  # same clipping as the mosaic path
        if keep[i] and parts:
            shift = np.float32([x0, y0])
            parts = [clip_polygon_to_rect(p - shift, w, h) for p in parts]
            parts = [p for p in parts if p.size >= 6]  # at least 3 points
            if parts:
                pts = np.concatenate(parts, axis=0)
                t[i, 1:] = [*pts.min(axis=0), *pts.max(axis=0)]
            keep[i] = bool(parts)
        polys.append(parts)
    polys = [p for p, k in zip(polys, keep) if k]
    if kpts_abs is not None:
        kpts_abs = kpts_abs[keep].copy()
        kpts_abs[..., :2] -= np.float32([x0, y0])
        x, y = kpts_abs[..., 0], kpts_abs[..., 1]
        kpts_abs[(x < 0) | (x > w) | (y < 0) | (y > h), 2] = 0
        kpts_abs[kpts_abs[..., 2] == 0, :2] = 0
    return t[keep], polys, kpts_abs, None if areas is None else areas[keep]


def _cut_image(src: Path, dst: Path, rel: str, size, overlap: float):
    """Writes the tiles of images/`rel` -> (image, [(window, tile name)]), None if unreadable."""
    image = read_image_hwc(src / "images" / rel)
    if image is None:
        logger.warning(f"Skipping {rel}: unreadable")
        return None
    ext = ".npy" if rel.lower().endswith(".npy") else ".png"
    tiles = []
    for win in tile_windows(*image.shape[:2], size, overlap):
        x0, y0, x1, y1 = win
        name = f"{Path(rel).stem}_{x0}_{y0}{ext}"
        crop = np.ascontiguousarray(image[y0:y1, x0:x1])
        if ext == ".npy":
            np.save(dst / "images" / name, crop)
        elif not cv2.imwrite(str(dst / "images" / name), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"can't write {dst / 'images' / name}")
        tiles.append((win, name))
    return image, tiles


def _yolo_line(c, box, parts, kp, w: int, h: int) -> str:
    """One YOLO label line in tile-normalized coordinates (a polygon line for segment labels)."""
    if parts:  # YOLO-seg: one part per line, and a YOLO-sourced instance has one
        vals = list((parts[0] / np.float32([w, h])).reshape(-1))
    else:
        x0, y0, x1, y1 = box
        vals = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
    out = [str(int(c)), *(f"{v:.6f}" for v in vals)]
    for x, y, *v in [] if kp is None else kp:  # kp rows as stored: (x, y) or (x, y, v)
        out += [f"{x / w:.6f}", f"{y / h:.6f}", *(str(int(f)) for f in v)]
    return " ".join(out)


def cut_sem(rel: str, src: Path, dst: Path, size, overlap: float) -> list:
    """Tiles of one sem_seg image and its PNG mask -> tile names."""
    res = _cut_image(src, dst, rel, size, overlap)
    if res is None:
        return []
    mask = cv2.imread(str(src / "labels" / f"{Path(rel).stem}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != res[0].shape[:2]:
        raise ValueError(f"{rel}: no mask, or the mask size differs from the image")
    for (x0, y0, x1, y1), name in res[1]:
        cv2.imwrite(str(dst / "labels" / f"{Path(name).stem}.png"), mask[y0:y1, x0:x1])
    return [name for _, name in res[1]]


def cut_yolo(rel: str, src: Path, dst: Path, size, overlap: float, kpt_shape) -> list:
    """Tiles of one YOLO-labelled image (detect / segment / kpts) -> tile names."""
    res = _cut_image(src, dst, rel, size, overlap)
    if res is None:
        return []
    image, tiles = res
    h, w = image.shape[:2]
    stem = Path(rel).stem
    targets, polys, kpts = np.zeros((0, 5), np.float32), [], None
    if kpt_shape:
        kpts = np.zeros((0, kpt_shape[0], 3), np.float32)
    lab = src / "labels" / f"{stem}.txt"
    if lab.exists() and lab.stat().st_size > 1:
        if kpt_shape:
            boxes, kpts = parse_yolo_pose_file(lab, kpt_shape)
            polys, kpts = [[] for _ in boxes], kpts * np.float32([w, h, 1])
        else:
            boxes, polys_norm = parse_yolo_label_file(lab)
            polys = [[norm_poly_to_abs(p, h, w) for p in parts] for parts in polys_norm]
        xyxy = norm_xywh_to_abs_xyxy(boxes[:, 1:5], h, w).astype(np.float32)
        targets = np.concatenate([boxes[:, [0]], xyxy], axis=1)
    for win, name in tiles:
        t, p, k, _ = crop_labels(win, targets, polys, kpts, None)
        if kpt_shape:
            k = k[..., : kpt_shape[1]]
        tw, th = win[2] - win[0], win[3] - win[1]
        lines = [
            _yolo_line(r[0], r[1:], p[i], None if k is None else k[i], tw, th)
            for i, r in enumerate(t)
        ]
        if lines:  # no file for an empty tile, as the loader expects of background images
            (dst / "labels" / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")
    return [name for _, name in tiles]


def _poly_area(parts) -> float:
    """Shoelace area of an instance's polygon parts."""
    cross = (
        np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)) for p in parts
    )
    return float(sum(abs(c) for c in cross) / 2)


def cut_coco(entry: dict, src: Path, dst: Path, size, overlap: float, cat_ids: list) -> list:
    """Tiles of one COCO image -> [(image record, its annotations)], ids assigned by the caller."""
    res = _cut_image(src, dst, entry["file_name"], size, overlap)
    if res is None:
        return []
    out = []
    for win, name in res[1]:
        t, polys, kpts, areas = crop_labels(
            win, entry["targets"], entry["polys_abs"], entry.get("kpts_abs"), entry.get("areas")
        )
        anns = []
        for i, (c, x0, y0, x1, y1) in enumerate(t):
            box = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
            ann = {"category_id": cat_ids[int(c)], "bbox": box, "iscrowd": 0}
            ann["segmentation"] = [p.reshape(-1).tolist() for p in polys[i]]
            if areas is not None:  # kpts: the whole instance's area, the OKS scale in training
                ann["area"] = float(areas[i])
            else:
                ann["area"] = _poly_area(polys[i]) if polys[i] else box[2] * box[3]
            if kpts is not None:
                ann["keypoints"] = kpts[i].reshape(-1).tolist()
                ann["num_keypoints"] = int((kpts[i][:, 2] > 0).sum())
            anns.append(ann)
        out.append(({"file_name": name, "width": win[2] - win[0], "height": win[3] - win[1]}, anns))
    return out


def _coco_split(run, json_path: Path, dst: Path, job, num_kpts: int) -> int:
    coco = json.loads(json_path.read_text())
    entries, _ = load_coco_split(json_path, num_kpts=num_kpts)
    cat_ids = [c["id"] for c in sorted(coco.get("categories", []), key=lambda c: c["id"])]
    images, anns = [], []
    results = run(partial(job, cat_ids=cat_ids), entries)
    for res in tqdm(results, total=len(entries), desc=json_path.stem):
        for image, image_anns in res:
            image["id"] = len(images)
            images.append(image)
            for a in image_anns:
                anns.append({**a, "id": len(anns), "image_id": image["id"]})
    out = {"images": images, "annotations": anns, "categories": coco.get("categories", [])}
    (dst / json_path.name).write_text(json.dumps(out))
    return len(images)


def _csv_split(run, csv_path: Path, dst: Path, job) -> int:
    rels = pd.read_csv(csv_path, header=None).iloc[:, 0].astype(str).tolist()
    results = run(job, rels)
    names = [n for res in tqdm(results, total=len(rels), desc=csv_path.stem) for n in res]
    pd.DataFrame(names).to_csv(dst / csv_path.name, header=False, index=False)
    return len(names)


STARTED = ".dfine_tile"  # written first: marks the folder as ours even if the cut stops midway


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig) -> None:
    t = tiling_meta(cfg)
    if not t:
        raise ValueError("train.tiling.size is null: set the tile size to cut the dataset")
    src, dst = Path(cfg.train.data_path), tiles_dir(cfg)
    if dst.exists():  # a previous (or interrupted) cut is replaced whole: no stale tile survives
        ours = (dst / TILES_META).exists() or (dst / STARTED).exists()
        if any(dst.iterdir()) and not ours:
            raise FileExistsError(f"{dst} exists and was not written by `dfine tile`")
        shutil.rmtree(dst)
    (dst / "images").mkdir(parents=True)
    (dst / "labels").mkdir()
    (dst / STARTED).touch()

    grid = {"src": src, "dst": dst, "size": t["size"], "overlap": t["overlap"]}
    kpt_shape = tuple(int(v) for v in cfg.train.kpts.shape) if cfg.task == "kpts" else None
    if cfg.task == "sem_seg":
        job = partial(cut_sem, **grid)
    elif cfg.train.coco_dataset:
        job = partial(cut_coco, **grid)
    else:
        job = partial(cut_yolo, **grid, kpt_shape=kpt_shape)
    counts = {}
    workers = int(cfg.train.num_workers)  # 0: in this process
    # spawn: forking a process that already runs torch threads can deadlock the children
    pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) if workers else None
    run = (lambda fn, items: pool.map(fn, items, chunksize=4)) if pool else map
    try:
        for split in ("train", "val", "test"):
            if cfg.train.coco_dataset and (src / f"{split}.json").exists():
                num_kpts = kpt_shape[0] if kpt_shape else 0
                counts[split] = _coco_split(run, src / f"{split}.json", dst, job, num_kpts)
            elif not cfg.train.coco_dataset and (src / f"{split}.csv").exists():
                counts[split] = _csv_split(run, src / f"{split}.csv", dst, job)
            else:
                continue
            logger.info(f"{split}: {counts[split]} tiles")
    finally:
        if pool:
            pool.shutdown()
    meta = {"size": t["size"], "overlap": t["overlap"], "source": str(src), "tiles": counts}
    (dst / TILES_META).write_text(json.dumps(meta, indent=2))  # last: marks a complete cut
    logger.info(f"Tiles in {dst}. Training reads them while train.tiling is set")


if __name__ == "__main__":
    main()
