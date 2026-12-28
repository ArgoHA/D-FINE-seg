#!/usr/bin/env python3
"""Parity harness for the C++ core: frames -> Python references -> dfine_seg_dump -> comparison.

    python cpp/tests/parity.py run --tree . --engines DIR --work DIR [--label base]

`run` writes the frames and the Python references once (cached in --work), runs the tree's
dfine_seg_dump on every engine in --engines and compares the dump with:
  gpu_run   TRTModel.gpu_run, the path the core claims bit-parity with: GATED, bit-exact
  __call__  TRTModel.__call__ (cv2 uint8 resize): reported only, as the resize differs
            (--gate call gates it instead of gpu_run, --gate none gates neither)
  --baseline LABEL: another dump (e.g. the `main` build): GATED, bit-exact
plus checks of the dump itself, always gated:
  input     with dfine_seg_dump --dump-input: the engine input vs torch, bit-exact. FLOAT:
            F.interpolate(rgb.float()) / 255, as gpu_run; U8: the same rounded (torch.round,
            half to even) and clamped to 0..255 before / 255. Reports U8 vs cv2.resize too.
  crop      with dfine_seg_dump --masks crop: dfine_seg_crop_masks pasted vs dfine_seg_upsample_masks.
Exit code 1 when a gated comparison fails. Run it with a python that has dfine_seg and
TensorRT, the same TensorRT the core links (the tree's .venv).

The pieces are subcommands too: frames, ref, compare (see --help). Every result dir
(dump or reference) holds the same .npy files per frame, described in dfine_seg_dump.cpp, plus
info.json. References add name.sem_full.npy (uint8 label map at the image size).
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

DET_TASKS = ("detect", "segment", "kpts")
MARK = ".parity"  # in every result dir this tool makes: only those are ever deleted


def fresh_dir(out: Path) -> None:
    """An empty result dir at `out`. An existing one is deleted only if this tool made it (its
    MARK, or only .npy files and info.json, as before MARK): never a folder of other files."""
    if out.exists():
        names = {p.name for p in out.iterdir()}
        ours = MARK in names or (
            "info.json" in names and all(n == "info.json" or n.endswith(".npy") for n in names)
        )
        if names and not ours:
            raise SystemExit(f"{out} is not a parity result dir: refusing to delete it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARK).touch()


def engine_id(engine: Path) -> str:
    """Path, size and mtime: a cached reference is stale once the engine changes."""
    st = engine.stat()
    return f"{engine.resolve()} {st.st_size} {st.st_mtime_ns}"


# ---------------------------------------------------------------------------------- frames
def _val_list(root: Path) -> list[str]:
    names = []
    for line in (root / "val.csv").read_text().splitlines():
        f = line.split(",")[0].strip()
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            names.append(f)
    return sorted(names)


def make_frames(out: Path, coco: Path | None, n_coco: int, city: Path | None, n_city: int) -> Path:
    """Evenly spaced val images, decoded with cv2 and written as raw RGB HWC."""
    import cv2

    if not (coco and n_coco > 0) and not (city and n_city > 0):
        raise SystemExit(
            "no frames yet: give --coco and/or --city, dataset dirs with images/ and val.csv"
        )
    out.mkdir(parents=True, exist_ok=True)
    lines, meta = [], []
    for tag, root, n in (("coco", coco, n_coco), ("city", city, n_city)):
        if root is None or n <= 0:
            continue
        names = _val_list(root)
        for i in np.linspace(0, len(names) - 1, n).round().astype(int):
            src = root / "images" / names[i]
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(src)
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            name = f"{tag}_{Path(names[i]).stem}"
            rgb.tofile(out / f"{name}.rgb")
            h, w = rgb.shape[:2]
            lines.append(f"{name} {w} {h} {name}.rgb")
            meta.append({"name": name, "w": w, "h": h, "file": f"{name}.rgb", "src": str(src)})
    (out / "manifest.txt").write_text(
        "# name w h file (raw RGB, HWC uint8)\n" + "\n".join(lines) + "\n"
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(meta)} frames -> {out}", flush=True)
    return out / "manifest.txt"


def load_frames(frames: Path) -> list[dict]:
    meta = json.loads((frames / "manifest.json").read_text())
    for m in meta:
        m["path"] = frames / m["file"]
    return meta


def read_rgb(m: dict) -> np.ndarray:
    return np.fromfile(m["path"], np.uint8).reshape(m["h"], m["w"], 3)


# ------------------------------------------------------------------------- RLE (masks)
def rle_encode(masks) -> tuple[np.ndarray, np.ndarray]:
    """[N, H, W] torch masks -> (nruns int64 [N], runs uint32 [R]), dfine_seg_dump's layout."""
    import torch

    nruns, runs = [], []
    for m in masks:
        f = m.reshape(-1) != 0
        ch = torch.nonzero(f[1:] != f[:-1]).squeeze(1) + 1
        r = torch.diff(torch.cat([ch.new_zeros(1), ch, ch.new_full((1,), f.numel())]))
        if bool(f[0]):
            r = torch.cat([r.new_zeros(1), r])
        runs.append(r.cpu().numpy().astype(np.uint32))
        nruns.append(len(r))
    flat = np.concatenate(runs) if runs else np.zeros(0, np.uint32)
    return np.asarray(nruns, np.int64), flat


def rle_split(nruns: np.ndarray, runs: np.ndarray) -> list[np.ndarray]:
    return np.split(runs, np.cumsum(nruns)[:-1]) if len(nruns) else []


def rle_decode(runs: np.ndarray, device: str):
    import torch

    r = torch.from_numpy(runs.astype(np.int64)).to(device)
    vals = (torch.arange(len(r), device=device) % 2).bool()
    return torch.repeat_interleave(vals, r)


# ------------------------------------------------------------------------------ results
def save_result(d: Path, name: str, task: str, r: dict) -> int:
    """r: numpy arrays keyed as in the files (boxes, labels, scores, kpts, masks_rle, sem...)."""
    if task == "sem_seg":
        np.save(d / f"{name}.sem.npy", r["sem"].astype(np.int32))
        if "sem_full" in r:
            np.save(d / f"{name}.sem_full.npy", r["sem_full"].astype(np.uint8))
        return 0
    np.save(d / f"{name}.boxes.npy", r["boxes"].astype(np.float32).reshape(-1, 4))
    np.save(d / f"{name}.labels.npy", r["labels"].astype(np.int32))
    np.save(d / f"{name}.scores.npy", r["scores"].astype(np.float32))
    if task == "kpts":
        np.save(d / f"{name}.kpts.npy", r["kpts"].astype(np.float32))
    if task == "segment":
        np.save(d / f"{name}.mask_nruns.npy", r["mask_nruns"])
        np.save(d / f"{name}.mask_runs.npy", r["mask_runs"])
    return len(r["labels"])


def load_result(d: Path, name: str) -> dict:
    out = {}
    for key in ("boxes", "labels", "scores", "kpts", "mask_nruns", "mask_runs", "sem", "sem_full"):
        p = d / f"{name}.{key}.npy"
        if p.exists():
            out[key] = np.load(p)
    return out


# ------------------------------------------------------------------------- references
def make_ref(engine: Path, frames: Path, out: Path, mode: str, conf: float) -> None:
    """Python references from TRTModel: mode gpu_run (GPU bilinear on float, what the core
    mirrors) or call (__call__: cv2 INTER_LINEAR on uint8)."""
    import torch
    from dfine_seg.infer.trt_model import TRTModel

    fresh_dir(out)
    model = TRTModel(str(engine), conf_thresh=conf, keep_ratio=False)
    task = (
        "sem_seg"
        if model.sem_seg
        else "segment"
        if model.has_masks
        else "kpts"
        if model.has_kpts
        else "detect"
    )
    n_dets = 0
    metas = load_frames(frames)
    for m in metas:
        rgb = read_rgb(m)
        if mode == "gpu_run":
            chw = torch.from_numpy(rgb).cuda().permute(2, 0, 1).contiguous()
            ready = torch.cuda.Event()
            ready.record()
            res, done = model.gpu_run(chw, input_ready=ready)
            done.synchronize()
        else:
            res = model(rgb, bgr=False)
        torch.cuda.synchronize()
        r = res[0]
        if task == "sem_seg":
            # the engine grid, as dfine_seg_sem returns it; the engine output buffer still holds it
            rec = {
                "sem": model._outputs[0][0].cpu().numpy(),
                "sem_full": r["sem_seg"].cpu().numpy(),
            }
        else:
            rec = {k: r[k].cpu().numpy() for k in ("boxes", "labels", "scores")}
            if task == "kpts":
                rec["kpts"] = r["kpts"].float().cpu().numpy()
            if task == "segment":
                rec["mask_nruns"], rec["mask_runs"] = rle_encode(r["masks"])
        n_dets += save_result(out, m["name"], task, rec)
        del res, r
    info = dict(
        source=f"TRTModel.{mode}",
        engine=str(engine),
        engine_id=engine_id(engine),
        task=task,
        conf=conf,
        frames=len(metas),
        dets=n_dets,
    )
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(
        f"ref {mode}: {engine.name}: {task}, {len(metas)} frames, {n_dets} detections -> {out}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()


def run_dump(binary: Path, engine: Path, frames: Path, out: Path, conf: float, extra: list[str]):
    fresh_dir(out)
    cmd = [str(binary), str(engine), str(out), str(frames / "manifest.txt"), "--conf", str(conf)]
    subprocess.run(cmd + extra, check=True)


# --------------------------------------------------------------------------- compare
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = a.astype(np.float64), b.astype(np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def _match(a: dict, b: dict, iou_min: float = 0.5) -> list[tuple[int, int]]:
    """Greedy, by A's score order: same label, highest IoU >= iou_min."""
    iou = _iou(a["boxes"], b["boxes"])
    iou[a["labels"][:, None] != b["labels"][None]] = 0
    pairs, used = [], set()
    for i in np.argsort(-a["scores"], kind="stable"):
        if not iou.shape[1]:
            break
        cand = np.where(np.isin(np.arange(iou.shape[1]), list(used)), -1, iou[i])
        j = int(cand.argmax())
        if cand[j] >= iou_min:
            pairs.append((int(i), j))
            used.add(j)
    return pairs


def _max_d(prev: float, d: np.ndarray) -> float:
    """Running max of |a - b|. NaN (a NaN or inf on either side) counts as inf: Python's max()
    would skip it, and the gate pass."""
    v = float(d.max())
    return math.inf if math.isnan(v) else max(prev, v)


def compare_dirs(a_dir: Path, b_dir: Path, frames: Path, exact: bool = True) -> dict:
    """Metrics of A vs B over the frames. exact: detections pair by index when both frames
    have the same count (bit-parity order), else and always without `exact` by greedy
    same-label IoU matching; a frame whose counts differ is a count mismatch."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ia = json.loads((a_dir / "info.json").read_text())
    ib = json.loads((b_dir / "info.json").read_text())
    if ia["task"] != ib["task"]:
        raise ValueError(f"task {ia['task']} vs {ib['task']}")
    task = ia["task"]
    s = dict(
        task=task,
        frames=0,
        dets_a=0,
        dets_b=0,
        cnt_ne=0,
        lbl_ne=0,
        unmatched=0,
        score_d=0.0,
        box_d=0.0,
        box_d_sum=0.0,
        pairs=0,
        kpts_d=0.0,
        mask_ne=0,
        mask_px=0,
        mask_iou_min=1.0,
        mask_iou_sum=0.0,
        sem_ne=0,
        sem_px=0,
        semf_ne=0,
        semf_px=0,
    )
    for m in load_frames(frames):
        a, b = load_result(a_dir, m["name"]), load_result(b_dir, m["name"])
        if not a or not b:
            raise FileNotFoundError(f"{m['name']} missing in {a_dir if not a else b_dir}")
        s["frames"] += 1
        if task == "sem_seg":
            ga, gb = torch.from_numpy(a["sem"]), torch.from_numpy(b["sem"])
            if ga.shape != gb.shape:  # nearest-resize the coarser map onto the finer one
                lo, hi = (ga, gb) if ga.numel() < gb.numel() else (gb, ga)
                lo = F.interpolate(lo[None, None].float(), size=hi.shape, mode="nearest-exact")[
                    0, 0
                ]
                ga, gb = lo.to(hi.dtype), hi
            s["sem_ne"] += int((ga != gb).sum())
            s["sem_px"] += ga.numel()
            full = []
            for r in (a, b):  # full-size map: stored, else the grid resized like TRTModel does
                if "sem_full" in r:
                    full.append(torch.from_numpy(r["sem_full"]).to(torch.int32))
                else:
                    g = torch.from_numpy(r["sem"])[None, None].float()
                    g = F.interpolate(g, size=(m["h"], m["w"]), mode="nearest-exact")[0, 0]
                    full.append(g.to(torch.uint8).to(torch.int32))
            s["semf_ne"] += int((full[0] != full[1]).sum())
            s["semf_px"] += full[0].numel()
            continue
        na, nb = len(a["labels"]), len(b["labels"])
        s["dets_a"] += na
        s["dets_b"] += nb
        s["cnt_ne"] += na != nb
        if exact and na == nb:
            pairs = [(i, i) for i in range(na)]
            s["lbl_ne"] += int((a["labels"] != b["labels"]).sum())
        else:
            pairs = _match(a, b)
        s["unmatched"] += na + nb - 2 * len(pairs)
        if not pairs:
            continue
        ia_, ib_ = np.array(pairs).T
        s["pairs"] += len(pairs)
        s["score_d"] = _max_d(s["score_d"], np.abs(a["scores"][ia_] - b["scores"][ib_]))
        bd = np.abs(a["boxes"][ia_].astype(np.float64) - b["boxes"][ib_])
        s["box_d"] = _max_d(s["box_d"], bd)
        s["box_d_sum"] += float(bd.max(1).sum())
        if task == "kpts":
            kd = np.abs(a["kpts"][ia_].astype(np.float64) - b["kpts"][ib_])
            s["kpts_d"] = _max_d(s["kpts_d"], kd)
        if task == "segment" and "mask_runs" in a and "mask_runs" in b:
            ra = rle_split(a["mask_nruns"], a["mask_runs"])
            rb = rle_split(b["mask_nruns"], b["mask_runs"])
            plane = m["h"] * m["w"]
            for i, j in pairs:
                s["mask_px"] += plane
                if np.array_equal(ra[i], rb[j]):
                    s["mask_iou_sum"] += 1.0
                    continue
                ma, mb = rle_decode(ra[i], dev), rle_decode(rb[j], dev)
                if ma.numel() != plane or mb.numel() != plane:
                    raise ValueError(
                        f"{m['name']}: mask of {ma.numel()} / {mb.numel()} px, expected {plane}"
                    )
                s["mask_ne"] += int((ma ^ mb).sum())
                iou = int((ma & mb).sum()) / max(int((ma | mb).sum()), 1)
                s["mask_iou_min"] = min(s["mask_iou_min"], iou)
                s["mask_iou_sum"] += iou
    return s


def bit_gate(s: dict, box_tol: float = 0.0) -> list[str]:
    """Failed bit-parity checks (empty = pass)."""
    bad = []
    if s["task"] == "sem_seg":
        if s["sem_ne"]:
            bad.append(f"{s['sem_ne']} grid px differ")
        if s["semf_ne"]:
            bad.append(f"{s['semf_ne']} full-size px differ")
        return bad
    if s["cnt_ne"]:
        bad.append(f"count differs on {s['cnt_ne']} frames")
    if s["lbl_ne"]:
        bad.append(f"{s['lbl_ne']} labels differ")
    if s["score_d"] > 0:
        bad.append(f"scores differ by {s['score_d']:.3g}")
    if s["box_d"] > box_tol:
        bad.append(f"boxes differ by {s['box_d']:.3g} px")
    if s["kpts_d"] > 0:
        bad.append(f"kpts differ by {s['kpts_d']:.3g}")
    if s["mask_ne"]:
        bad.append(f"{s['mask_ne']} mask px differ")
    return bad


def fmt_row(name: str, s: dict, gate: str) -> list[str]:
    pct = lambda ne, n: f"{100 * (1 - ne / n):.4f}%" if n else "-"  # noqa: E731
    det = s["task"] in DET_TASKS
    return [
        name,
        s["task"],
        str(s["frames"]),
        f"{s['dets_a']}/{s['dets_b']}" if det else "-",
        f"{s['cnt_ne']}/{s['lbl_ne']}/{s['unmatched']}" if det else "-",
        f"{s['score_d']:.3g}" if det else "-",
        f"{s['box_d']:.4g} ({s['box_d_sum'] / max(s['pairs'], 1):.3g})" if det else "-",
        f"{s['kpts_d']:.3g}" if s["task"] == "kpts" else "-",
        (
            f"{s['mask_ne']}/{s['mask_px'] / 1e6:.1f}M "
            f"(IoU {s['mask_iou_sum'] / max(s['pairs'], 1):.4f}/{s['mask_iou_min']:.4f})"
            if s["task"] == "segment"
            else "-"
        ),
        f"{pct(s['sem_ne'], s['sem_px'])} / {pct(s['semf_ne'], s['semf_px'])}"
        if s["task"] == "sem_seg"
        else "-",
        gate,
    ]


HEADER = [
    "comparison (A vs B)",
    "task",
    "frames",
    "dets A/B",
    "cnt≠/lbl≠/unm",
    "score Δmax",
    "box Δmax px (mean)",
    "kpts Δmax",
    "mask px ≠ (IoU mean/min)",
    "sem agree grid/full",
    "gate",
]


def print_table(rows: list[list[str]], header: list[str] = HEADER) -> None:
    w = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w[i]) for i, c in enumerate(r))  # noqa: E731
    print(line(header))
    print("  ".join("-" * x for x in w))
    for r in rows:
        print(line(r))


# ----------------------------------------------------------------- dump self-checks
def check_input(dump: Path, frames: Path) -> list[tuple[str, str, list[str]]]:
    """dfine_seg_dump --dump-input vs torch, bit-exact; U8 also vs cv2.resize (reported)."""
    import cv2
    import torch
    import torch.nn.functional as F  # noqa: N812

    info = json.loads((dump / "info.json").read_text())
    mode, H, W = info.get("resize", "float"), info["in_h"], info["in_w"]
    n = ne = cv_ne = 0
    max_lv = cv_max = 0.0
    bad_frames = []
    for m in load_frames(frames):
        p = dump / f"{m['name']}.input.npy"
        if not p.exists():
            return []
        got = torch.from_numpy(np.load(p)).cuda()
        rgb = read_rgb(m)
        x = F.interpolate(
            torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float(),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[0]
        if mode == "u8":
            x = x.round().clamp_(0, 255)
        ref = x.div_(255.0)  # a CUDA tensor / scalar, as gpu_run's div_(255.0)
        d = got != ref
        k = int(d.sum())
        lv = float(((got - ref).abs() * 255).max())
        n += d.numel()
        ne += k
        max_lv = max(max_lv, lv)
        if k:
            bad_frames.append(f"{m['name']} ({k}, {lv:.3g} lv)")
        if mode == "u8":  # cv2's fixed-point INTER_LINEAR on uint8, the __call__ path
            cv = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LINEAR)
            cv = torch.from_numpy(cv).cuda().permute(2, 0, 1).to(torch.int16)
            lvl = (got * 255).round().to(torch.int16)
            cv_ne += int((lvl != cv).sum())
            cv_max = max(cv_max, float((lvl - cv).abs().max()))
    ref_name = "round(interp)/255" if mode == "u8" else "interp/255"
    res = f"{ne}/{n} values differ from torch {ref_name}, max {max_lv:.3g} levels"
    bad = (
        [f"{ne} values differ, max {max_lv:.3g} levels: {', '.join(bad_frames[:10])}"] if ne else []
    )
    out = [(f"input {mode}", res, bad)]
    if mode == "u8":
        out.append(
            (
                "input u8 vs cv2",
                f"{cv_ne}/{n} values differ ({100 * cv_ne / n:.3f}%), max {cv_max:.0f} levels",
                [],
            )
        )
    return out


def check_crop(dump: Path) -> list[tuple[str, str, list[str]]]:
    """dfine_seg_dump --masks crop / --crop-edges counters (info.json)."""
    info = json.loads((dump / "info.json").read_text())
    out = []
    if info["task"] != "segment":
        return out
    for key, name in (("crop", "crop vs dense"), ("crop_edges", "crop vs dense, edge boxes")):
        c = info.get(key)
        if c is None:
            continue
        bad = [
            f"{k} = {c[k]}"
            for k in ("crop_vs_dense_px", "outside", "guard_px", "nonbinary", "bad_unwritten")
            if c[k]
        ]
        if not c["cap"] and c["unwritten"]:
            bad.append(f"{c['unwritten']} masks unwritten with an ample cap")
        res = (
            f"{c['crop_vs_dense_px']} px differ over {c['masks']} masks "
            f"({c['dense_bytes'] / 1e6:.0f} MB dense, {c['crop_bytes'] / 1e6:.1f} MB cropped); "
            f"boxes crossing the border {c['box_cross']}, crops touching it {c['crop_touch']}, "
            f"empty {c['empty']}, unwritten {c['unwritten']}"
        )
        out.append((name, res, bad))
    return out


def self_checks(dump: Path, frames: Path) -> list[tuple[str, str, list[str]]]:
    return check_input(dump, frames) + check_crop(dump)


# -------------------------------------------------------------------------------- CLI
def cmd_run(a) -> int:
    work = a.work.resolve()
    frames = work / "frames"
    if not (frames / "manifest.json").exists():
        make_frames(frames, a.coco, a.n_coco, a.city, a.n_city)
    binary = a.bin or a.tree / "cpp/build-parity/dfine_seg_dump"
    engines = sorted(a.engines.glob("*.engine"))
    if a.only:
        engines = [e for e in engines if e.stem in a.only.split(",")]
    if not engines:
        raise SystemExit(f"no engines in {a.engines}")
    if (
        a.baseline
        and (work / "dumps" / a.baseline).resolve() == (work / "dumps" / a.label).resolve()
    ):
        raise SystemExit(f"--baseline {a.baseline} is this run's own dump (--label): pick another")
    rows, extra, report, failed = [], [], {}, []
    for eng in engines:
        refs = {}
        for mode in ("gpu_run", "call"):
            refs[mode] = work / "refs" / mode / eng.stem
            info = refs[mode] / "info.json"
            old = json.loads(info.read_text()) if info.exists() else {}
            fresh = old.get("conf") == a.conf and old.get("engine_id") == engine_id(eng)
            if a.fresh_refs or not fresh:
                make_ref(eng, frames, refs[mode], mode, a.conf)
        dump = work / "dumps" / a.label / eng.stem
        run_dump(binary, eng, frames, dump, a.conf, shlex.split(a.dump_args))
        checks = [
            (f"{a.label} vs gpu_run", dump, refs["gpu_run"], a.gate == "gpu_run"),
            (f"{a.label} vs __call__", dump, refs["call"], a.gate == "call"),
        ]
        if a.baseline:
            checks.append(
                (f"{a.label} vs {a.baseline}", dump, work / "dumps" / a.baseline / eng.stem, True)
            )
        if a.python_rows:
            checks.append(("gpu_run vs __call__", refs["gpu_run"], refs["call"], False))
        for name, da, db, gated in checks:
            s = compare_dirs(da, db, frames, exact=gated)
            bad = bit_gate(s, a.box_tol) if gated else []
            gate = ("FAIL" if bad else "PASS") if gated else "info"
            rows.append(fmt_row(f"{eng.stem}: {name}", s, gate))
            report[f"{eng.stem}: {name}"] = dict(s, gate=gate, failures=bad)
            failed += [f"{eng.stem}: {name}: {x}" for x in bad]
        for check, result, bad in self_checks(dump, frames):
            extra.append([f"{eng.stem}: {a.label}", check, result, "FAIL" if bad else "PASS"])
            report[f"{eng.stem}: {a.label}: {check}"] = dict(result=result, failures=bad)
            failed += [f"{eng.stem}: {a.label}: {check}: {x}" for x in bad]
    print()
    print_table(rows)
    if extra:
        print()
        print_table(extra, ["dump", "check", "result", "gate"])
    (work / f"report_{a.label}.json").write_text(json.dumps(report, indent=1))
    for f in failed:
        print("FAIL", f)
    print("\nbit-parity gates:", "FAILED" if failed else "passed")
    return 1 if failed else 0


def cmd_compare(a) -> int:
    s = compare_dirs(a.a, a.b, a.frames, exact=a.gate == "bit")
    bad = bit_gate(s, a.box_tol) if a.gate == "bit" else []
    print_table(
        [
            fmt_row(
                f"{a.a.name} vs {a.b.name}",
                s,
                ("FAIL" if bad else "PASS") if a.gate == "bit" else "info",
            )
        ]
    )
    for f in bad:
        print("FAIL", f)
    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def frame_args(q):
        q.add_argument("--coco", type=Path, help="dataset dir with images/ + val.csv (first run)")
        q.add_argument("--city", type=Path, help="dataset dir with images/ + val.csv (first run)")
        q.add_argument("--n-coco", type=int, default=30)
        q.add_argument("--n-city", type=int, default=8)

    q = sub.add_parser("run", help="frames + refs (cached) + dump + compare, gated")
    q.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[2])
    q.add_argument(
        "--bin", type=Path, help="dfine_seg_dump (default TREE/cpp/build-parity/dfine_seg_dump)"
    )
    q.add_argument("--engines", type=Path, required=True, help="dir of *.engine")
    q.add_argument("--only", help="comma-separated engine stems")
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--label", default="cpp", help="dump name under WORK/dumps/")
    q.add_argument("--baseline", help="also gate against WORK/dumps/BASELINE (bit-exact)")
    q.add_argument("--conf", type=float, default=0.05)
    q.add_argument("--box-tol", type=float, default=0.0, help="bit gate box tolerance, px")
    q.add_argument(
        "--gate",
        choices=("gpu_run", "call", "none"),
        default="gpu_run",
        help="which reference is gated bit-exact (default gpu_run)",
    )
    q.add_argument("--dump-args", default="", help="extra dfine_seg_dump args, e.g. '--fmt bgr'")
    q.add_argument("--fresh-refs", action="store_true")
    q.add_argument("--python-rows", action="store_true", help="add gpu_run vs __call__ rows")
    frame_args(q)
    q.set_defaults(fn=cmd_run)

    q = sub.add_parser("frames", help="write raw RGB frames + manifest")
    q.add_argument("--out", type=Path, required=True)
    frame_args(q)
    q.set_defaults(fn=lambda a: make_frames(a.out, a.coco, a.n_coco, a.city, a.n_city) and 0)

    q = sub.add_parser("ref", help="Python reference dump")
    q.add_argument("--engine", type=Path, required=True)
    q.add_argument("--frames", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--mode", choices=("gpu_run", "call"), default="gpu_run")
    q.add_argument("--conf", type=float, default=0.05)
    q.set_defaults(fn=lambda a: make_ref(a.engine, a.frames, a.out, a.mode, a.conf) or 0)

    q = sub.add_parser("compare", help="compare two result dirs")
    q.add_argument("a", type=Path)
    q.add_argument("b", type=Path)
    q.add_argument("--frames", type=Path, required=True)
    q.add_argument("--gate", choices=("bit", "none"), default="bit")
    q.add_argument("--box-tol", type=float, default=0.0)
    q.set_defaults(fn=cmd_compare)

    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
