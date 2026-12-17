# C++ core parity tests

`dfine_seg_dump` runs an engine over raw RGB frames through the public C API and writes every
result as `.npy`. `parity.py` writes the frames, builds Python references with `TRTModel`, runs
the dump and compares them. A failed gate gives a nonzero exit code.

```bash
cpp/tests/build_dump.sh [TREE]        # core + dfine_seg_dump in TREE/cpp/build-parity [CUDA_ARCH=87]
.venv/bin/python cpp/tests/parity.py run --engines ENGINE_DIR --work WORK [--label base] \
    [--coco COCO_DATASET] [--city CITYSCAPES_DATASET]   # first run: where to take frames from
```

- `build_dump.sh` builds main's API too: a tree without `dfine_seg.h` (main, from before the rename
  of the core to dfine_seg) compiles the old adapter (`-DDFINE_SEG_OLD_API`).
- `--engines`: a folder of `*.engine` files (keep_ratio=False exports, any of the four tasks).
  Use the Python env whose TensorRT the core links (the tree's `.venv`).
- First run: give `--coco` and/or `--city`, dataset dirs with `images/` and `val.csv` (the
  repo's dataset layout). It writes 30 COCO val + 8 Cityscapes val frames to `WORK/frames`, then
  the `TRTModel.gpu_run` and `__call__` references to `WORK/refs`. Any images work: the gates
  compare the C++ core with Python on the same frames, not with labels. Later runs reuse them.
  The references are rebuilt when the engine file or `--conf` changes (`--fresh-refs` forces
  it), so give a run at another `--conf` its own `--work`.
- Every run: dumps to `WORK/dumps/LABEL/<engine>` and prints one row per comparison:
  - `vs gpu_run`: gated, bit-exact. Counts, labels, scores, boxes, kpts, mask pixels, and
    sem_seg pixels on the engine grid and at the image size.
  - `vs __call__` (cv2 uint8 resize): informational. Detections are matched by IoU.
    `--gate call` gates this one instead, `--gate none` neither.
  - `--baseline LABEL`: also gates bit-exactness against `WORK/dumps/LABEL`, e.g. `main`'s build.
- Checks of the dump itself, always gated, printed as a second table:
  - `--dump-args "--dump-input"`: the engine input vs torch, bit-exact. FLOAT is compared with
    `F.interpolate(rgb.float()) / 255`. U8 is compared with the same rounded and clamped before
    `/ 255`, and is also compared with `cv2.resize` (reported only).
  - `--dump-args "--masks crop"`: `dfine_seg_crop_masks` pasted into full frames vs
    `dfine_seg_upsample_masks`, 0 differing pixels. The pasted masks are what gets dumped.
    `--crop-edges` repeats the check with synthetic boxes that cross, touch or miss the image.
    `--crop-cap BYTES` tests masks that don't fit.
- `--dump-args` passes extra flags to `dfine_seg_dump`: `--resize float|u8` (default float),
  `--fmt bgr`, `--device-input`, `--mask-thresh`, ... Write a single flag as
  `--dump-args=--dump-input`.
- The pieces are subcommands too: `frames`, `ref`, `compare A B --frames F` (see `--help`).

To port to a new API, edit only the API adapter block of `dfine_seg_dump.cpp` (`open_engine`,
`infer_frame`, `close_engine`). The `.npy` layout is documented at the top of that file.
