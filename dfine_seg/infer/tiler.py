"""Tiled (SAHI-style) inference on top of any inference wrapper, for images much larger than the
model input or objects too small to survive the resize to it:

    model = Tiler(load_model("model.engine"), size=640, overlap=0.2)
    results = model(img)  # the wrapper's output contract, in full-image pixels

Self-contained (numpy + torch) like the wrappers: copy it next to the one you use. Train on tiles
cut on the same grid (`dfine tile`): a model trained on whole images gains nothing from tiling.
"""

from typing import Dict, List, Tuple

import numpy as np
import torch


class Tiler:
    def __init__(self, model, size, overlap: float = 0.2, batch: int | None = None):
        """`model`: a wrapper from `load_model` (anything with its call contract). `size`: tile
        (h, w) or one int, in source pixels. `overlap`: share of a tile its neighbour also covers.
        `batch`: tiles per model call; default the wrapper's `max_batch_size` (the engine profile
        for TensorRT, the graph's batch for ONNX, `max_batch_size` for OpenVINO, 8 for torch), 1
        without one."""
        th, tw = (size, size) if np.isscalar(size) else size
        if min(int(th), int(tw)) < 1 or not 0 <= overlap < 1:
            raise ValueError(f"tiles need size >= 1 px, overlap in [0, 1): got {size}, {overlap}")
        self.model, self.size, self.overlap = model, size, overlap
        if not batch:
            # rect + keep_ratio letterboxes each tile to its own shape, which the wrappers'
            # batched path (one input size) cannot stack: one tile per call there
            own_shape = getattr(model, "rect", False) and getattr(model, "keep_ratio", False)
            batch = 1 if own_shape else getattr(model, "max_batch_size", 1)
        self.batch = batch

    def __getattr__(self, name):
        # names, task, kpts, ...: the wrapped model's (Visualizer reads them)
        if "model" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.model, name)

    def __call__(self, inputs, **kwargs) -> List[Dict]:
        """An image (HWC) or a batch (list / BHWC) -> one merged result per image. `kwargs`
        (`bgr`, `conf_thresh`) go to the model."""
        out = []
        for img in [inputs] if isinstance(inputs, np.ndarray) and inputs.ndim == 3 else inputs:
            windows = tile_windows(img.shape[0], img.shape[1], self.size, self.overlap)
            tiles = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in windows]
            res = []
            for i in range(0, len(tiles), self.batch):
                chunk = tiles[i : i + self.batch]
                # a list of tile views: the wrapper copies them one by one into its batch input
                res += self.model(chunk[0] if len(chunk) == 1 else chunk, **kwargs)
            out.append(res[0] if len(res) == 1 else merge_tiles(res, windows, img.shape[:2]))
        return out


def tile_windows(h: int, w: int, size, overlap: float) -> List[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) tiles of `size` (h, w) source pixels covering an h x w image, row-major.
    Each side gets the fewest tiles whose neighbours share at least `overlap` of a tile, spread
    evenly from edge to edge: all tiles of an image are one size and overlap equally. A side
    shorter than the tile gets one tile spanning it. `dfine tile` cuts the training tiles with
    this same function."""
    th, tw = (size, size) if np.isscalar(size) else size
    th, tw = min(int(th), h), min(int(tw), w)

    def starts(length: int, tile: int) -> List[int]:
        step = max(1, int(tile * (1 - overlap) + 0.5))
        n = -(-(length - tile) // step) + 1  # ceil
        return [k * (length - tile) // max(n - 1, 1) for k in range(n)]

    return [(x, y, x + tw, y + th) for y in starts(h, th) for x in starts(w, tw)]


def merge_tiles(results: List[Dict], windows, hw, thresh: float = 0.5, edge: float = 2.0) -> Dict:
    """Per-tile results -> one result in full-image pixels.

    Boxes and keypoints are shifted by the tile offset, masks pasted into a full-size canvas.
    A box within `edge` px of an inner tile edge (not the image border) is "cut": its object may
    go on in the neighbour tile. Whole boxes are kept before cut ones, each by score. Against a
    kept box of the same class from another tile, a whole box is a duplicate when their IoU
    exceeds `thresh`, a cut one when the kept box covers more than `thresh` of it. So an object
    seen whole by some tile keeps that copy (box, mask and keypoints) and drops its cut pieces.
    Within a tile nothing is merged (the model is NMS-free). Sem-seg label maps are pasted with
    each overlap cut at its midline, so every pixel comes from the tile where it has the most
    context.
    """
    H, W = int(hw[0]), int(hw[1])
    if "sem_seg_probs" in results[0]:
        raise ValueError("sem_seg_probs is not supported with tiled inference")
    if "sem_seg" in results[0]:
        th, tw = windows[0][3] - windows[0][1], windows[0][2] - windows[0][0]

        def owned(starts: List[int], tile: int, length: int) -> Dict[int, Tuple[int, int]]:
            cuts = [(s + tile + n) // 2 for s, n in zip(starts, starts[1:])]
            return dict(zip(starts, zip([0, *cuts], [*cuts, length])))

        own_y = owned(sorted({win[1] for win in windows}), th, H)
        own_x = owned(sorted({win[0] for win in windows}), tw, W)
        canvas = results[0]["sem_seg"].new_empty((H, W))
        for r, (x0, y0, _, _) in zip(results, windows):
            (a, b), (c, d) = own_y[y0], own_x[x0]
            canvas[a:b, c:d] = r["sem_seg"][a - y0 : b - y0, c - x0 : d - x0]
        return {"sem_seg": canvas}

    device = results[0]["boxes"].device
    wins = torch.tensor(windows, dtype=torch.float32, device=device)
    offs = wins[:, :2]
    tile = torch.cat([torch.full_like(r["labels"], t) for t, r in enumerate(results)])
    row = torch.cat([torch.arange(len(r["labels"]), device=device) for r in results])
    boxes = torch.cat([r["boxes"] for r in results]) + offs[tile].repeat(1, 2)
    scores = torch.cat([r["scores"] for r in results])
    labels = torch.cat([r["labels"] for r in results])

    win = wins[tile]
    inner = win != win.new_tensor([0, 0, W, H])  # tile edges that are not the image border
    cut = (torch.cat([boxes[:, :2] - win[:, :2], win[:, 2:] - boxes[:, 2:]], 1) <= edge) & inner
    cut = cut.any(1)
    # whole boxes first, each group by score; ties: tile order, as in the C++ core
    order = scores.argsort(descending=True, stable=True)
    order = order[cut[order].argsort(stable=True)]
    b = boxes[order]
    inter = torch.min(b[:, None, 2:], b[None, :, 2:]) - torch.max(b[:, None, :2], b[None, :, :2])
    inter = inter.clamp(min=0).prod(-1)
    area = (b[:, 2:] - b[:, :2]).prod(-1).clamp(min=1e-6)
    iou = inter / (area[:, None] + area[None, :] - inter)
    cover = inter / area[None, :]  # share of the later box inside the earlier one
    lb, tl = labels[order], tile[order]
    dup = torch.where(cut[order][None, :], cover, iou) > thresh
    dup &= (lb[:, None] == lb[None, :]) & (tl[:, None] != tl[None, :])
    dup = dup.triu(1).cpu().numpy()
    keep = np.ones(len(order), dtype=bool)
    for i in np.flatnonzero(dup.any(1)):  # greedy: only a kept detection suppresses
        if keep[i]:
            keep[dup[i]] = False
    idx = order[torch.from_numpy(keep).to(device)]

    out = {"labels": labels[idx], "boxes": boxes[idx], "scores": scores[idx]}
    if "kpts" in results[0]:
        kpts = torch.cat([r["kpts"] for r in results])[idx].clone()
        kpts[..., :2] += offs[tile[idx]][:, None]
        out["kpts"] = kpts
    src = next((r["masks"] for r in results if "masks" in r), None)
    if src is not None:  # tiles without detections carry no "masks" key
        masks = src.new_zeros((len(idx), H, W))
        for t, (x0, y0, x1, y1) in enumerate(windows):
            sel = torch.nonzero(tile[idx] == t, as_tuple=True)[0]
            if len(sel):
                masks[sel, y0:y1, x0:x1] = results[t]["masks"][row[idx][sel]]
        out["masks"] = masks
    return out
