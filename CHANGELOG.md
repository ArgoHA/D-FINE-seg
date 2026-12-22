# Changelog

All notable changes to D-FINE-seg since the paper release will be documented in this file.

## 2026-02-28 - Improve Nano segmentation quality

- **Nano mask output resolution: 1/8 -> 1/4.** The backbone's 1/8 feature (HGNetV2 stage 2) is now passed directly to MaskDecoder, bypassing HybridEncoder. Previously, Nano only used 2 PAN scales (1/16, 1/32), producing 1/8 mask output — coarser than the 1/4 output of S/M/L/X models which use 3 scales (1/8, 1/16, 1/32). The low-level feature is extracted before the encoder and routed straight to MaskDecoder, keeping encoder computation unchanged.
- **Nano `mask_dim` reduced from 256 to 128**, matching the encoder hidden dimension for better efficiency.

#### Results (TACO dataset)

| Metric | Before | After |
|--------|--------|-------|
| mIoU   | 0.096  | 0.107 (+11% relative) |
| Latency | 4.0 ms | 4.1 ms (+2%) |

## 2026-03-05 - Implement CoreML export and inference

- Export now also supports CoreML in fp32 and fp16.
- New inference module for CoreML. On m1pro fp32 was faster, so it is used by default
- Readme updated with benchmarks (TACO detectoin and segmentation, S model, m1 pro model)

## 2026-03-11 - CoreML int8

- Add int8 quantzation for CoreML, ruexported by default alongside with fp32 versionduring `make export`
- Adepted `make bench` to supprot macos and linux platforms automatically. Torch, OpenVINO, ONNX run for both. TensorRT - linux, CoreML - macos.

## 2026-04-05 - LiteRT export and COCO segmentation pretrained weights

- Add LiteRT export, inference class and update bench.py to include LiteRT
- Add support to coco dataset formats
- Add pretrained weights on COCO dataset for segmentation models (n, s, m, l, x)
- Convert all pretrained models to this repo format and pth -> pt

## 2026-04-14 - Run NMS in inference classes by default

Although D-FINE doesn't require a NMS, it still helps to boost the accuracy with a tiny latency increase. TensorRT FP16, 5070ti, model D-FINEm, VisDrone dataset:

| Metric | F1-score | Latency |
|--------|--------|-------|
| No NMS | 0.587 | 3.6 ms |
| With NMS | 0.605 | 3.8 ms |

Same behaviour on TACO dataset for both detectin and segmentation models.

## 2026-05-01 - Optimize TensorRT inference class

Several improvements in the TensorRT inference class. Although it doesn't support dynamic input size, it is very well optimized for the static input. With S size model latency went from 3.1ms to 2.1ms without changes in the accuracy.

Minor improvement - now pretrained weigts automatically download from HuggingFace

## 2026-05-24 - Multi-channel input support (RGB + thermal / depth / NIR / ...)

- New `train.in_channels` config (default 3). Set to `4` to train on RGB + one extra modality (thermal / depth / NIR). Supported range is 3 or 4 — higher counts hit cv2 Scalar / Albumentations limits and are rejected at config load.
- Multi-channel images are stored as `.npy` (HWC uint8) — byte-faithful via `np.load`, unlike multi-channel TIFF which `cv2.imread` silently mangles. Channel convention: RGB in planes 0..2, extras in 3..N-1.
- HGNetv2 stem conv is rewired for `in_channels=4`. Pretrained 3-channel weights are reused: stem is inflated to 4 channels by tiling the RGB filter mean, so COCO-pretrained fine-tuning still works out of the box.
- All inference backends (torch, onnx, openvino, tensorrt, coreml, litert) auto-detect channel count from the exported model and preprocess accordingly.
- `dfine_seg/etl/m3fd_to_yolo.py` converts the [M3FD](https://github.com/JinyuanLiu-CV/TarDAL) RGB+thermal benchmark (VOC XML + Vis/Ir PNGs) into the new layout as a reference example.

## 2026-06-21 - Muon + Adan optimizers

- New `dfine_seg/model/muon.py` (`MuonWithAuxAdam`): Muon (Jordan et al., 2024) routes the encoder/decoder attention/MLP weight matrices to Newton-Schulz-orthogonalized momentum, while backbone, norms, biases, embeddings, and det/mask heads stay on an AdamW aux path inside one optimizer. **On by default** (`train.use_muon: True`).
- Adan (Xie et al., arXiv:2208.06677) is selectable for the aux groups via `train.aux_optimizer: adamw|adan`, with `train.adan_lr_mult` and `train.adan_betas` knobs.
- Muon + Adan is the new best recipe on the VisDrone screen: +0.0078 mAP_50_95 over the AdamW-X reference, latency-neutral.

## 2026-07-11 - Semantic segmentation task

- New third task `task: sem_seg` — dense per-pixel classification, full pipeline (train / infer / export / bench).
- Head: `SemSegDecoder` reuses the pretrained `MaskDecoder` fuser from `dfine_seg_<size>_coco.pt` (backbone + encoder + fuser transfer; only the small neck/classifier train from scratch) + a train-only aux head for deep supervision. No queries, no NMS. Loss: CE + multi-class Dice + 0.4 aux-CE.
- Data: `labels/<stem>.png` (single-channel uint8, pixel value = class id); `train.sem_seg.ignore_index` (default 255) excluded from loss/metrics and used as mask fill for pad-introducing augs.
- Eval: decision metric mIoU from a pixel confusion matrix at original image resolution (same protocol in training eval and bench); new metrics — mIoU (macro) + pixel_acc (micro).
- Export: one fused-argmax graph for every backend — single int32 `sem_seg` `[B, H, W]` output; parity check compares per-pixel argmax agreement. Wrappers return `out["sem_seg"]` `[H, W]` label map at original resolution.

#### Results (Cityscapes Dataset, S @ 640, RTX 5070 Ti)

| Backend | mIoU | Latency |
|--------|------|---------|
| PyTorch fp32 | 0.728 | 9.8 ms |
| TensorRT fp16 | 0.728 | 2.0 ms |

## 2026-07-28 - Instance segmentation postprocessing speedup

E2E inference latency of instance segmentation model improved by 25% (4.1ms -> 3.09ms) for TensorRT. Minor speedups for other formats too.

## 2026-08-17 - Pypi

D-FINE-seg is now pip-installable, has a public Python API and CLI. Repo folders were renamed, inference class names were standardized (PEP8). Torch model now autodetects `model_name`, `task`, `num_classes` and `in_channels`. Demo is also updated, now has a dropdown menu with 10 pretrained weights and allows user to load his weights from the UI. Added meta data to the checkpoints, so pt weights contain training info like the model_name, task, num_classes, label_to_name...

## 2026-08-24 - Visualizer in the public API

Python api now supports model output visualization

## 2026-09-16 - v0.4.2

- Add a standalone C++ TensorRT inference library for detection, instance segmentation, and semantic segmentation, plus an end-to-end NVDEC -> inference -> GPU overlay -> NVENC video pipeline.
- Add box-only SAM3 inference with `task="detect"`, avoiding full-resolution mask materialization when masks are not needed.
- Add box attention heatmap visualization tooling.
- Increase the distributed-training timeout and simplify training, inference, validation, and error-analysis internals with expanded regression coverage.
- Add machine-readable citation metadata and PyPI links for the paper, model weights, documentation, and changelog.

## 2026-09-30 - Fix position embedding for non-square input

The HybridEncoder sin-cos position embedding built its grid in (w, h) order while tokens are flattened row-major, so with a non-square img_size most tokens got the wrong position (the bug is inherited from RT-DETR/D-FINE). The embedding is now built in (h, w) order. Square inputs are identical to before, so existing weights, exported models and 640×640 results are unaffected; trained models even with non-square img_size were able to adapt in my experiments, the only time I saw accuracy degradation (2%) was when I took a trained model on square and inferenced on non-sqaure:

640x640 (as trained) ->  0.595
448x896 (with bug) -> 0.513
448x896 (with fix) -> 0.520

Note: Checkpoints trained at a non-square `img_size` before this fix learned the old layout and lose some accuracy under the new code; retrain them, or keep them on the previous version.

## 2026-10-01 - Remove box rounding

Minor difference, previously box conversion floored x1/y1 and ceiled x2/y2 at the model input resolution before scaling to the original image, which snapped every box edge outward.
On Cityscapes (S, 640×640, 3 seeds) removing it gave +0.004–0.008 mAP50 and +0.009–0.015 mAP50-95, mostly on small objects; rounding the training labels made no difference.
Validation used to round the GT the same way, which inflated it, so reported val mAP is now about 0.005–0.010 lower for the same model; this is a measurement change, not a regression.
Re-export models to get the unrounded boxes from ONNX/TensorRT/OpenVINO/CoreML.

## 2026-10-04 - Rare class sampling

LVIS repeat-factor sampling: draw train images with rare classes more often (not under DDP). Turned off by default. Dataset-dependent: +0.004 mIoU on GOOSE, flat on Cityscapes sem_seg.

## 2026-10-10 - Knowledge distillation

Train a bigger dfine-seg model and use it as a teacher for a smaller dfine-seg model. Detection, instance semgentation and semantic segmentation are supported. ~15% longer training for ~1% higher metrics. Detailed results in experiments/kd_exps.csv

## 2026-10-15 - Cityscapes semantic segmentation weights

- Five released Cityscapes sem-seg checkpoints, one per size: `dfine_sem_{n,s,m,l,x}_cityscapes.pt`. Cityscapes val, 1024x2048 whole-image, TensorRT 10.13.3.9 fp16, batch 1, RTX 5070 Ti - mIoU 77.99 (N), 81.12 (S), 81.41 (M), 83.80 (L), 84.84 (X). N was initialized from COCO detection weights (no obj2coco N checkpoint exists), S/M/L/X from obj2coco (Objects365 pretraining, then COCO). Checkpoints are best-on-val epochs; last-epoch numbers and the full 28-model comparison live in [cityscapes-benchmark](https://github.com/ArgoHA/cityscapes-benchmark).
- `load_model("x", task="sem_seg")` auto-downloads them (`dataset` defaults to cityscapes for this task); class names and the 1024x2048 input size come from the checkpoint metadata.
- Fine-tune a custom sem-seg dataset from these weights with a different class count: `train.pretrained_model_path: dfine_sem_l_cityscapes.pt`. The classifier and aux head re-initialize for the new class set; backbone, encoder, mask fuser and seg neck load.

## 2026-10-18 - Instance segmentation denoising loss fix

The last decoder layer's denoising queries now get class/box supervision in instance segmentation (previously they were silently dropped, so only their mask loss was applied). Cityscapes regression: mAP_50_mask 0.496 -> 0.507 (can be noise), f1 unchanged. Aux mask logits are no longer computed at eval.

## 2026-10-31 - Semantic segmentation probability output

`export.sem_seg_probs: True` adds a second output to the sem_seg graph: the per-class softmax at 1/4 of the model input, next to the unchanged int32 label map. Every wrapper then also returns `sem_seg_probs` `[C, h, w]` and `sem_seg_probs_tf` (3x3 original-pixel -> probs-pixel transform, exact under letterbox; `K' = tf @ K` for camera projection). For `.pt`: `TorchModel(..., sem_seg_probs=True)`. Intended for consumers that fuse per-class confidence (traversability, lidar painting, BEV). The C++ core accepts these engines and ignores the extra output. Measured on TensorRT fp16 (RTX 5070 Ti, Cityscapes val at 1024x2048): the engine gets ~0.02 ms slower and end-to-end latency stays within run-to-run noise (S 6.66 -> 6.69 ms, X 14.87 -> 14.77-14.98 ms); the label map and mIoU are unchanged.

## 2026-11-05 - Adding Keypoint estimation (`task: kpts`)

- New task: every detection also predicts K points (YOLO-pose labels `class xc yc w h x1 y1 v1 ...` or COCO `keypoints`, `train.kpts` config block). Architecture: [docs/arch.md](docs/arch.md)
- Metrics: `f1_kpt` (OKS >= 0.5), COCO keypoint `mAP_50_95_kpt`, `kpt_px_err`, `presence_f1`, `visible_acc` (more in `extended_metrics.csv`); best checkpoint = mean of `mAP_50_95_kpt` and box `mAP_50_95`.
- `train.kpts.freeze_except_kpt` trains only the keypoint modules (per-query head and keypoint decoder).
- Export to every backend and the C++ core (`dfine_kpts` / `dfine_copy_kpts`), same as the other tasks.

#### Released COCO person keypoint weights (S only for now)

`dfine_kpts_s_coco.pt` auto-downloads with `load_model("s", task="kpts")`; it can also be the init for your own keypoint data (`train.pretrained_model_path`). Apache-2.0, like the other COCO weights.

COCO val2017 images that contain people (2,346 of 5,000) at 640, official COCO AP; latency is end-to-end with each framework's own pipeline, TensorRT fp16, batch 1, RTX 5070 Ti.

| Model | keypoint AP | AP50 / AP75 | person box AP | TensorRT fp16 latency |
|-------|-------------|-------------|---------------|-----------------------|
| D-FINE-seg S, 40 epochs | **65.4** | **88.0 / 71.1** | **64.2** | **2.10 ms** |
| YOLO26s-pose (released, 300 epochs, Objects365 init) | 62.7 | 85.8 / 68.8 | 54.3 | 2.16 ms |

## 2026-11-15 - TensorRT accuracy and batching fix

- Exported graphs sample the deformable attention with gathers instead of `GridSample`, which TensorRT mis-executes ([NVIDIA/TensorRT#4813](https://github.com/NVIDIA/TensorRT/issues/4813)). PyTorch inference and training are unchanged. Re-export to get the fix.
- TensorRT engines now match PyTorch at the same latency, and batched engines (`export.max_batch_size > 1`) give the same result in every batch slot and at every batch size.
- The `task: kpts` TensorRT workarounds are removed.

COCO val2017 (first 1000 images), S detect, TensorRT fp16, box mAP 50-95 (PyTorch: 0.501):

| Engine | Before | After |
|--------|--------|-------|
| static batch 1 | 0.484 | 0.501 |
| `max_batch_size: 4`, run at batch 1 | 0.380 | 0.501 |
| `max_batch_size: 4`, run at batch 4 | 0.486 | 0.501 |

The fix resulted in a slight CPU backends slowdown: S detect at 640 went from 52.1 to 53.7 ms on OpenVINO (+3%) and from 77.4 to 80.2 ms on ONNX Runtime (+4%).

## 2026-11-16 - Custom UI for demo and python api update

Dropping Gradio for a custom UI, same functionality.
Python api now supports export functionality

## 2026-11-30 - OpenVINO 2026 and Intel GPU FP16 fix

- update OpenVINO version as there was a bug in intel GPUs with FP16.
- `dfine export` on a machine without CUDA exports on the CPU and skips TensorRT, with a warning, so `pip install 'dfine-seg[export]'` followed by `dfine export` works on CPU-only OpenVINO machines.

## 2026-12-14 - TensorRT 11

- TensorRT 10.13 -> 11.5 (`tensorrt-cu13`). Engines are built strongly typed: FP16 comes from converting the ONNX graph, engine inputs and outputs stay FP32. **Re-export your engines**: TensorRT 10 engines do not load on 11. Accuracy is unchanged.
- Engines build ~10x faster and run faster on every task (S models, RTX 5070 Ti):

| | detect | segment | sem_seg | kpts |
|---|---|---|---|---|
| Engine build | 315 -> 30 s | 336 -> 33 s | 302 -> 18 s | 303 -> 37 s |
| C++ core, 1080p frame | 1.058 -> 1.001 ms | 1.546 -> 1.364 ms | 1.261 -> 1.140 ms | 1.375 -> 1.290 ms |

- `dfine trt-int8` works on TensorRT 11: it calibrates the convolutions itself and writes an INT8 `model_int8.onnx` next to the engine. It keeps FP16 accuracy, but on TensorRT 11.5 it is slower than FP16.
- Faster resize on big images: the inference wrappers reuse their resize buffer (-2.7 ms per 1600x2848 image on TensorRT).
- `bench.save_images: False` skips drawing the bench images, for a faster `dfine bench`.
- `make cpp` downloads the matching TensorRT headers on first configure (the pip wheel ships none).

## 2026-12-14 - Tiling (SAHI-style) preprocessing and inference

- `dfine tile` cuts the dataset into overlapping tiles (`train.tiling.size`, 20% overlap) for training; `Tiler` wraps any inference wrapper and merges the tiles back (`dfine predict --tile`, and `dfine bench` / `infer` / `check-errors` under `train.tiling`). The C++ core runs tiles over 4 execution slots (`dfine_infer_tiled`).
- Tiling does not beat training untiled at the largest input that fits in memory (S, TensorRT 11 FP16, RTX 5070 Ti 16 GB): VisDrone detection tiled 640 F1 0.629 / mAP50-95 0.262 at 7.8 ms vs untiled 1600x2848 0.676 / 0.281 at 8.6 ms; UAVid sem seg a tie (mIoU 0.699 vs 0.697) at 39.2 vs 26.0 ms. Use it when images are too large to train whole.
- `train.cache_images` decodes each image once into an uncompressed `.npy` cache (3x faster epochs on 4K UAVid tiles).
- TensorRT batches take the pinned-memory input path: 4 images 12.2 -> 4.9 ms. Wrappers also accept a batch as a list of images.

## 2026-12-17 - ROS 2 node and C++ core API

- **ROS 2 node** (`ros2/dfine_seg_ros`): V4L2 camera to TensorRT with no copies, all four tasks, several models per node; topics follow the Python result keys. Jetson Orin Nano Super, 1920x1200 camera, sem_seg S: exposure to published in 34.9 ms.
- **C++ core API**, renamed `dfine_seg` (`libdfine_seg.so`, `dfine_seg.h`, `find_package(dfine_seg)`): camera formats (YUYV, NV12, host or device), uint8 resize by default like training, masks cropped to boxes, sem_seg probs, a header-only C++ wrapper. Code using the old C API needs the new names.
- **`dfine_seg_cam`**: the same camera pipeline without ROS.

## 2026-12-22 - COCO person keypoint weights for every size

- `dfine_kpts_{n,s,m,l,x}_coco.pt`, auto-downloaded by `load_model(size, task="kpts")`: keypoint AP on par with YOLO26-pose (ahead at S-L, level at X, 0.3 behind at N) at lower latency, and 7.7-15.5 higher person box AP, mostly on small people. Results: [README](README.md#person-keypoints---coco-val2017), details: [docs/benchmarks.md](docs/benchmarks.md#person-keypoints---coco-val2017).
- **The S weights are replaced** under the same file name: +1.8 keypoint AP and +1.8 person box AP over the 2026-11-05 release. A local `pretrained/dfine_kpts_s_coco.pt` is not replaced: delete it to update.
- fp16 export (TensorRT, `half` ONNX) clipped large decoder activations at 10000, which broke the N keypoint engine. Fixed; other released weights were not affected, but re-export your own fp16 models if they score below PyTorch.

## 2026-12-22 - Resume training

- `dfine train train.resume=<run dir>` continues a stopped run from its last finished epoch. Each epoch writes `resume.pt` (model, EMA and its step count, optimizer, scheduler, loss scaler, RNG states, best metric) to the run dir; it is deleted when the run ends. A resumed run must use the stopped run's config: any setting that changes training is an error.
- On CPU with python-RNG augs only, a run stopped mid-epoch and resumed ends bit-identical to an uninterrupted one. Otherwise it is not bit-identical, like two runs with the same seed: cuDNN and the RNG of albumentations and of the persistent loader workers are not restored.
