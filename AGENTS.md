# D-FINE-seg agent guide

Read `README.md` for user-facing behavior and `CHANGELOG.md` for history, `docs/api.md` for api usage. For changes potentially affecting
training, export, accuracy or inference latency, follow the module guide in `scripts/regression_test.py`.

## Project invariants

- Keep root `config.yaml` and `dfine_seg/config/default.yaml` in sync. Only differences listed in
  `tests/unit/test_config_template.py::ALLOWED_VALUE_DIFFS` are intentional.
- Config discovery has no packaged-template fallback. Pip users must run `dfine init`.
- `configs/` is gitignored; never reference local presets in shipped documentation.
- Never add an unverified `[tool.uv]` key. An invalid key can make uv discard the entire table,
  including the TensorRT pin and cross-platform environment constraints.
- LiteRT support is paused until `litert-torch` supports the current PyTorch range.

## Data and training

- Class IDs and `label_to_name` must be zero-based and contiguous.
- Instance segmentation requires polygon annotations; bbox-only data must fail.
- Four-channel input uses RGB+extra `.npy` arrays. Do not add TIFF support; OpenCV corrupts some
  four-channel TIFFs. `train.in_channels` supports only 3 or 4.
- Detection weights (`dfine_<size>_<coco|obj2coco>.pt`) are the default init for every task; the released Cityscapes sem-seg weights were trained from them. `dfine_seg_*_coco.pt` is the only init with a trained MaskDecoder. Released semantic-segmentation weights are Cityscapes-only (`dfine_sem_*_cityscapes.pt`, auto-downloaded by `load_model(size, task="sem_seg")`) and are a non-commercial init for outdoor data (heads re-initialize on class-count change).
- Training logs live in the run dir `train.path_to_save`: `train_log.txt` (human-readable), `history.jsonl` (one JSON line per epoch, read this one), `metrics.csv` / `extended_metrics.csv` (best epoch only).
- `model.pt` is the best checkpoint and is used by validation, inference, export, and bench. `last.pt` holds the latest EMA weights only. `resume.pt` (full training state, written after every epoch but the last, deleted when the run ends) is what `train.resume=<run dir>` continues from; the config must match the stopped run except `RESUME_FREE_KEYS` in `dl/resuming.py`.

## Public API and checkpoints

- `import dfine_seg` must remain torch-only. Do not pull Hydra, WandB, Albumentations, Matplotlib,
  pandas, sklearn, or torchmetrics into API module scope.
- `load_model` is a factory returning the concrete backend model. Do not wrap it or force outputs to
  CPU. Graph artifacts carry their task; `task=` is forwarded only for `.pt` files.
- Keep `Visualizer(model)` as the shared drawing entry point. It accepts three-channel BGR; callers
  must prepare `.npy` RGB(+extra) inputs before drawing.
- Standalone modules under `dfine_seg/infer/` are intentionally self-contained because users copy
  them independently. Do not consolidate their shared-looking code.
- `dfine_seg.export` (`dl/export.py`, exposed lazily through `dfine_seg.__getattr__`) is the only export path; `dfine export` just maps the config onto its arguments. Add export options as `export()` arguments, never as config reads inside it.
- Save checkpoints with `save_checkpoint` and read them only through `unwrap_checkpoint`. Metadata
  must contain plain Python values compatible with `torch.load(..., weights_only=True)`.
- Infer architecture from weight shapes, not checkpoint metadata. Preprocessing precedence is:
  explicit arguments → checkpoint metadata → sidecar config → defaults. Hydra commands pass explicit
  preprocessing values, so the live config wins.

## Export constraints

- ONNX and TensorRT graphs must not contain GridSample: TensorRT (10.13 to 11.4) mis-executes it in the deformable attention (batch-slot-dependent results, accuracy loss even at batch 1). `bilinear_gather` replaces it during ONNX export. Its layout (one row gather per corner and level) is the measured best across TensorRT, OpenVINO and ONNX Runtime; per-element gathers and gathers merged over corners or levels were slower. The OpenVINO IR keeps GridSample (`export_with_grid_sample`): the bug does not apply there, and the gathers cost ~30% on the Intel iGPU (same speed on CPU).
- TensorRT engines are built strongly typed on TensorRT 10 and 11 (11 has no weak typing): FP16 comes from converting the ONNX in memory (`_fp16_with_fp32_io`), never from a builder flag.
- Do not retry the rejected segment TensorRT graph fusions (mask-feature output, fp16 mask output,
  in-graph NMS). The measured wins are already in the client wrappers.
- `dfine trt-int8` is slower than fp16 on TensorRT 11.5 (quantize steps stay separate kernels). Do not retry Q/DQ placement subsets, ModelOpt or builder optimization level 5: all measured slower.
- Semantic segmentation intentionally uses argmax followed by nearest-neighbor resize. Upsampling
  logits before argmax improved mIoU only slightly and increased TensorRT latency substantially.

## Verification

- Normal changes: `uv run ruff format . && uv run ruff check . && make test-fast`.
- Model-output changes: also run `make test`, regenerate fixtures with
  `uv run python -m tests.generate_fixtures` and review the updated baseline.

## Working rules

- Prefer the smallest clear implementation and short comments that explain only non-obvious choices.
- `docs/arch.md` describes the model architecture; update it with any change to the backbone, encoder, decoders or heads (including their training and inference behavior).
- Do not commit, push, create branches, or open pull requests unless explicitly requested. Leave
  changes uncommitted for review.
- In Markdown files (README, CHANGELOG, docs) never hard-wrap lines: write each paragraph or bullet as one line, however long. The 100-column limit is Python-only (ruff).
- `CHANGELOG.md` is for important updates only (new features, architectural changes, changes to results); don't add entries for routine bug fixes.
