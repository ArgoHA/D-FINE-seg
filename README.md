<p align="center">
  <h1 align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/logo-dark.svg">
      <img src="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/logo-light.svg" alt="D-FINE-seg" width="360">
    </picture>
  </h1>
  <p align="center">
    <strong>Real-Time Object Detection, Keypoint Estimation, Instance and Semantic Segmentation</strong>
  </p>
  <p align="center">
    <a href="https://dfine-seg.argoai.space">Demos</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#usage">Usage</a> •
    <a href="#export">Export</a> •
    <a href="#inference">Inference</a> •
    <a href="#benchmarks">Benchmarks</a> •
    <a href="https://youtu.be/_uEyRRw4miY">Video Tutorial</a> •
    <a href="https://colab.research.google.com/drive/1ZV12qnUQMpC0g3j-0G-tYhmmdM98a41X?usp=sharing">Colab</a>
  </p>
</p>

<p align="center">
  <a href="https://github.com/ArgoHA/D-FINE-seg/actions/workflows/tests.yml"><img src="https://github.com/ArgoHA/D-FINE-seg/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://pypi.org/project/dfine-seg/"><img src="https://img.shields.io/pypi/v/dfine-seg" alt="PyPI version"></a>
  <a href="https://arxiv.org/abs/2602.23043"><img src="https://img.shields.io/badge/arXiv-2602.23043-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/ArgoSA/D-FINE-seg"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Card-yellow.svg" alt="Hugging Face Model Card"></a>
  <a href="https://github.com/ArgoHA/D-FINE-seg/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="mailto:argo.cve@gmail.com"><img src="https://img.shields.io/badge/Contact%20me-email-green.svg" alt="Contact me"></a>
</p>

---

D-FINE-seg is an **Apache-2.0 alternative to Ultralytics YOLO**: a framework for real-time **object detection**, **keypoint estimation**, **instance** and **semantic segmentation** - one codebase, one config flag (`task: detect | segment | sem_seg | kpts`), five model sizes (N -> X).

**Why "seg"?** The project started in 2025 as segmentation heads for D-FINE and grew into a full framework: D-FINE-seg now names both the framework and its models for all four tasks. The detection core follows the [D-FINE paper](https://github.com/Peterande/D-FINE); the segmentation and keypoint heads, training, export and inference are implemented from scratch.

**See it run:** [dfine-seg.argoai.space](https://dfine-seg.argoai.space) - demos of all four tasks on real footage (off-road driving, mining, reefs, crowds, thermal cameras, radio astronomy), with the benchmarks behind them.

- End-to-end workflow - dataset prep -> training (DDP, EMA, AMP, mosaic) -> export (ONNX, TensorRT, OpenVINO, CoreML) -> benchmarked multi-backend inference
- Accuracy - Cityscapes semantic segmentation at native 1024x2048: D-FINE-seg-X reaches 84.84 mIoU at 14.6 ms end-to-end, the highest of [28 models](https://github.com/ArgoHA/cityscapes-benchmark/blob/main/results/RESULTS_SEMSEG_NATIVE.csv) - +1.26 mIoU over YOLO26-x, and +1.5 mIoU over Mask2Former Swin-L with 6.4x lower latency and a quarter of the params - and D-FINE-seg-L matches or beats YOLO26-x on every axis; also beats YOLO26 and RF-DETR on 640 Cityscapes detection & instance-seg F1, YOLO26 on TACO and VisDrone (TensorRT FP16, end-to-end protocol). [COCO person keypoints](#person-keypoints---coco-val2017): keypoint AP on par with YOLO26-pose (ahead at S-L, level at X, 0.3 behind at N) at lower latency, and much better person boxes, especially small people: 2-3.3x YOLO26-pose's small-person box AP
- Paper - [D-FINE-seg: Object Detection and Instance Segmentation Framework with Multi-Backend Deployment](https://arxiv.org/abs/2602.23043); applied to radio astronomy in [Revisiting RadioGalaxyNET](https://arxiv.org/abs/2611.29798) (radio galaxies and their infrared hosts)

One frame, three of the four tasks, one config flag:

<p align="center">
  <img src="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/mosaic.jpg" width="100%">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/cityscapes_semseg_native.png" width="100%">
</p>

<p align="center">
  <sub><a href="#benchmarks">Full tables below</a></sub>
</p>

## Highlights

- **Instance segmentation head** (`task: segment`) - lightweight mask head: per-query mask embeddings dotted with shared 1/4-resolution features fused from the encoder outputs
- **Semantic segmentation head** (`task: sem_seg`) - the pretrained instance-seg feature fuser plus a small conv classifier: no queries, no NMS
- **Keypoint head** (`task: kpts`) - every detection also predicts K points with a presence and a visibility score each; a keypoint decoder refines the top detections with one token per point
- **Mask-aware training** - box-cropped BCE + Dice (instance seg), CE + Dice with `ignore_index` (semantic seg), mask costs in matching and mask supervision on denoising queries - train-time only, zero inference cost
- **Pretrained weights for every task** - detection on COCO (plain and Objects365-pretrained), COCO instance segmentation, Cityscapes semantic segmentation, COCO person keypoints
- **Multi-channel inputs** - train on RGB + thermal / depth / NIR stacks (4-channel `.npy`), not just RGB
- **Modern training stack** - Muon optimizer, DDP, EMA, mosaic + affine augs, knowledge distillation, OneCycle, early stopping, rare-class sampling (LVIS repeat-factor), WandB, auto-batch size, tiled training & inference, and dataset caching.
- **C++ core** - `libdfine_seg.so` for all four tasks: TensorRT plus fused CUDA pre/postprocessing, no dependencies beyond CUDA and TensorRT, built to embed on robots and Jetson boards - a 1080p frame in under 1.4 ms with S ([numbers](#c-core))
- **ROS 2 node** - V4L2 camera to TensorRT with no copies, any mix of the four tasks in one node, messages named after the Python results ([ros2/dfine_seg_ros](https://github.com/ArgoHA/D-FINE-seg/blob/main/ros2/dfine_seg_ros/README.md))
- **Beyond the model** - ByteTrack tracking, SAM3 auto-labeling, browser demo, INT8 quantization (OpenVINO / CoreML)

How it works - backbone, encoder and every task's decoder: [docs/arch.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/docs/arch.md).

## Quick Start

### Installation

```bash
pip install dfine-seg           # inference + training
pip install 'dfine-seg[all]'    # + every export backend, SAM3
```

Pretrained weights auto-download from [Hugging Face](https://huggingface.co/ArgoSA/D-FINE-seg) on first use: detection on COCO (`dfine_{n,s,m,l,x}_coco.pt`, and `dfine_{s,m,l,x}_obj2coco.pt` - Objects365 pretraining, then COCO), COCO instance segmentation (`dfine_seg_{n,s,m,l,x}_coco.pt`), Cityscapes semantic segmentation (`dfine_sem_{n,s,m,l,x}_cityscapes.pt`), COCO person keypoints (`dfine_kpts_{n,s,m,l,x}_coco.pt`, S-X trained from the Objects365 -> COCO detection weights, N from the COCO ones).

<details>
<summary>Extras, if you need them (backends are large and platform-specific)</summary>

| Install | Adds | For |
|:--|:--|:--|
| `pip install dfine-seg` | torch, torchvision, opencv, hydra, wandb, albumentations, … | inference + training |
| `pip install 'dfine-seg[export]'` | onnx, onnxruntime, openvino, nncf, coremltools | `dfine export` |
| `pip install 'dfine-seg[trt]'` | TensorRT 11 *(Linux x86_64; a Jetson uses JetPack's)*, onnx | TensorRT engines - build on the target GPU, from a `.pt` or an exported `.onnx` |
| `pip install 'dfine-seg[label]'` | transformers | SAM3 auto-labeling |
| `pip install 'dfine-seg[all]'` | everything above | full setup |

</details>

Two-line predict (paths below are placeholders - point them at your own image and checkpoint):

```python
from dfine_seg import load_model, read_image, Visualizer

model = load_model("s")                              # COCO detection, weights auto-downloaded
model = load_model("s", task="segment")              # COCO instance segmentation
model = load_model("x", task="sem_seg")              # Cityscapes semantic segmentation
model = load_model("s", task="kpts")                 # COCO person keypoints (17 points)
model = load_model("output/models/exp/model.pt")     # your checkpoint - size/task/classes/input size auto-detected, supports: .pt | .engine | .onnx | .xml

img = read_image("path/to/image.jpg")                # placeholder - any local image file
out = model(img)[0]
print(out["boxes"], out["scores"], [model.names[int(i)] for i in out["labels"]])

drawn = Visualizer(model)(img, out)                  # annotated BGR copy - boxes, masks or a sem_seg overlay
```

Full API: [docs/api.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/docs/api.md).

`load_model` returns the same wrapper you would construct by hand ([dfine_seg/infer/](https://github.com/ArgoHA/D-FINE-seg/blob/main/dfine_seg/infer/)) - it resolves the weights and picks the backend. Extra keyword arguments pass straight through (`load_model("s", conf_thresh=0.3)`), `model(img, conf_thresh=0.5)` overrides that threshold for a single call (one float or a per-class list), output tensors stay on the device the model ran on, and those wrapper files remain self-contained enough to copy into your own app. `Visualizer` reads the class count and names off the model it is given, then draws whatever that model returned - boxes, instance masks or a dense label map - so one call covers every task (BGR uint8 in, BGR uint8 out).

To train from a pip install, materialize a config and go:

```bash
dfine init          # writes ./config.yaml - edit train.root and train.label_to_name
dfine split
dfine train         # Hydra overrides work: dfine train model_name=m train.epochs=100
```

#### From source (contributors)

```bash
git clone https://github.com/ArgoHA/D-FINE-seg.git
cd D-FINE-seg
uv sync
```


### Prepare Your Data

Two annotation formats are supported: **YOLO** (default) and **COCO JSON**. Semantic segmentation uses **PNG masks** instead (see below).

#### YOLO format (default)

``` bash
data/dataset/
├── images/    # all images: .jpg, .png, etc. (.npy for multi-channel - see below)
└── labels/    # all labels: one .txt per image (same filename stem)
```

**Detection labels**: `class_id xc yc w h` (normalized)

**Segmentation labels**: `class_id x1 y1 x2 y2 ... xN yN` (normalized polygon coordinates)

**Keypoint labels** (`task: kpts`): `class_id xc yc w h x1 y1 v1 ... xK yK vK` (normalized, the YOLO-pose format) - see [Keypoints](#keypoints-task-kpts)

**Input types & channel order**: 3-channel `.jpg`/`.png` (BGR, read via `cv2.imread`), 3-channel `.npy` (RGB, read via `np.load`), or 4-channel `.npy` (RGB+extras, e.g. RGB+thermal).

#### Semantic segmentation masks (`task: sem_seg`)

``` bash
data/dataset/
├── images/    # same as YOLO layout
└── labels/    # one single-channel uint8 .png per image (same stem), pixel value = class id
```

Every pixel gets a class from `label_to_name` (background included). Pixels with value `train.sem_seg.ignore_index` (default 255) are excluded from loss and metrics and during inference 255 is the "background" or "ignored" class. `dfine split` works unchanged; `keep_ratio: True` is supported (letterbox pad is filled with `ignore_index`, so pad pixels don't supervise); `coco_dataset: True` is not supported for this task.

Released Cityscapes weights load with `load_model("x", task="sem_seg")` - names and input size come from the checkpoint. They are also a strong init for your own driving/outdoor data: point `train.pretrained_model_path` at one with a different `label_to_name` and the class heads re-initialize while the rest keeps the Cityscapes training (N from COCO detection weights, S/M/L/X from obj2coco). A model fine-tuned from them is still derived from Cityscapes and inherits its non-commercial terms (see [License](#license)) - for commercial use, start from the COCO / obj2coco weights instead. Benchmark numbers and the full 28-model comparison: [cityscapes-benchmark](https://github.com/ArgoHA/cityscapes-benchmark).

#### Keypoints (`task: kpts`)

Every object has a box and the same K points (`train.kpts.shape: [K, 3]`); classes without points fill all slots with `0 0 0`. Boxes are required: every decoder stage is anchored on them. For point-only tasks (e.g. centers of small objects) use `task: detect` with fixed-size pseudo-boxes around each point - the box center is the point.

- **YOLO** (format above): a line with a different value count than `5 + K * D` is an error. With `shape: [K, 2]` the flags are omitted: `0 0` means unlabeled, any other point is visible.
- **COCO JSON**: `ann["keypoints"]` (`[x, y, v] * K`, absolute) and `ann["area"]` (the OKS scale; YOLO labels use `0.53 * box area`). `dfine_seg/etl/coco2yolo.py` (`use_kpts=True`) and `yolo2coco.py` convert both ways.
- **Flags**: `v=0` unlabeled, `v=1` labeled but occluded, `v=2` visible. Coordinates are learned from every labeled point (`v > 0`); points that augmentation moves off the image become unlabeled.
- **Two scores per point**: *presence* - is the point labeled / locatable at all (trained on `v > 0`, the points COCO OKS scores), and *visible* - is it directly seen, trained on `v == 2` vs `v == 1` over labeled points only, so read it as `P(visible | present)`. The visible score needs `[K, 3]` labels that contain occluded points; without them it stays ~1 (a warning says so).
- `train.kpts.flip_idx` is required when `K > 1` and `left_right_flip` or `up_down_flip` > 0: after a flip, slot `i` takes the point from slot `flip_idx[i]`. A mirrored left eye is a right eye, so symmetric pairs must swap (`[0, 2, 1, 4, 3, ...]` for COCO, `[1, 0]` for two eyes); points without a mirror partner keep their slot (`[0, 1]` for head, tail). The config template ships COCO's person order next to `shape: [17, 3]`; set your own for other points.
- `train.kpts.sigmas`: per-point OKS tolerance, larger is more forgiving (COCO's 17 for K=17, else 0.07); they also scale the OKS loss and matching cost. Rule of thumb for custom points: `σ ≈ 0.6 x r`, where `r` is the error, as a fraction of `sqrt(box w x h)`, that should still score 0.5 (0.07 -> 12% of the box size).
- `conf_thresh` is the presence threshold for drawing, `dfine infer` labels and `presence_f1`; `visible_thresh` splits drawn and written points into visible / occluded. Model outputs keep all K points with their scores, so filter them yourself, e.g. `kpts[..., 2] >= conf_thresh`. `skeleton` (zero-based pairs, drawing only) and `names` are stored in the checkpoint.
- Released weights for every size: `load_model("s", task="kpts")` (`"n"` to `"x"`) - COCO person keypoints, also a ready init for your own person keypoint data.
- Otherwise init from the detection weights; `train.kpts.freeze_except_kpt: True` trains only the keypoint modules.
- Metrics: `f1_kpt` (OKS >= 0.5), `mAP_50_95_kpt` (COCO keypoint AP), `kpt_px_err` (mean error in original-image pixels), `presence_f1`, `visible_acc`, and box `mAP_50_95` / `f1`; `extended_metrics.csv` adds precision / recall, `mAP_50_kpt`, mean OKS and PCK.

#### Multi-channel inputs (RGB + thermal / depth / NIR / …)

Set `train.in_channels: 4` (3 or 4 supported) to train on RGB + one extra modality (thermal / depth / NIR). Stacks are `.npy` uint8 HWC arrays in `images/` (RGB in planes 0-2, extras after) with YOLO labels as usual; a mismatched channel count is skipped with a warning. See [dfine_seg/etl/m3fd_to_yolo.py](https://github.com/ArgoHA/D-FINE-seg/blob/main/dfine_seg/etl/m3fd_to_yolo.py) for a ready-made RGB+thermal converter.

#### COCO JSON format

Place standard COCO JSON annotation files alongside your images folder. Splits are detected automatically by filename:

``` bash
data/dataset/
├── images/       # all images
├── train.json    # COCO-format annotations for train split
├── val.json      # COCO-format annotations for val split
└── test.json     # (optional) COCO-format annotations for test split
```

Enable COCO mode by setting `coco_dataset: True` in your config (see below). No CSV split generation step is needed - the splits are read directly from the JSON files.

If you only have a single `coco.json`, run `dfine split` to produce `train.json` / `val.json` (and `test.json` when the ratios leave room) from it. It splits by image using the same `split:` ratios, seed and `ignore_negatives` as the YOLO path, keeps each image's annotations with it, and copies `categories` / `info` / `licenses` into every output.

### Configure

Edit `config.yaml` - key settings:

```yaml
task: detect  # detect | segment | sem_seg | kpts
exp_name: my_exp  # experiment name (used in output paths)
model_name: s  # n / s / m / l / x

train:
  root: /path/to/project  # project root, will be used for outputs
  data_path: /path/to/dataset  # folder with images/ and labels/ (YOLO) or *.json files (COCO)
  coco_dataset: False  # set True to use COCO JSON annotations (train.json / val.json / test.json)
  label_to_name:
    0: class_a
    1: class_b
  epochs: 75
  batch_size: 8
  img_size: [640, 640]  # (h, w)
```

### Usage

| Command | What it does |
|:--|:--|
| `dfine init` | write `config.yaml` from the packaged template (`--task`, `--model`, `-d`, `--force`) |
| `dfine split` | create train/val CSV splits (test split if configured) |
| `dfine tile` | prepare overlapping [training tiles](#tiled-training-and-inference) from existing splits |
| `dfine train` | train the model |
| `dfine export` | export to ONNX, TensorRT, OpenVINO, CoreML |
| `dfine bench` | benchmark all exported models on the val set |
| `dfine infer` | run on test folder, save visualizations + YOLO txt predictions |
| `dfine check-errors` | compare predictions against GT, save only mismatches (FP/FN) |
| `dfine test-batching` | find optimal batch size for your GPU |
| `dfine ov-int8` | INT8 accuracy-aware quantization for OpenVINO (can take hours) |
| `dfine trt-int8` | INT8 TensorRT engine: calibrates the convolutions on train images, writes `model_int8.onnx` + `model_int8.engine`. Keeps FP16 accuracy, but is slower than FP16 on TensorRT 11.5 |
| `dfine main` | train -> export -> bench in sequence (same as the bare `make` target) |
| `dfine demo` | launch the browser demo (image, webcam, video; SAM3 with `[label]`) |
| `dfine predict` | run a model on an image or folder, no config needed |
| `dfine hw_bench` | measure Torch inference throughput on this device (cuda/mps/cpu); `--batch` to saturate a GPU |
| `dfine version` | print the installed version |

Notes:

- Most commands read `config.yaml` and work off your trained run; exceptions — `init` (writes the config), `predict`, `hw_bench`, `demo`, `version` (no config needed). Every command's flags, defaults and examples: `dfine <command> -h`.
- **YOLO format**: `dfine train` requires `train.csv` and `val.csv` in `train.data_path` (generated by `dfine split`).
- **COCO format**: set `coco_dataset: True` - `train.json` and `val.json` are loaded directly; `dfine split` is only needed if you have a single `coco.json` to split.
- `dfine infer` runs Torch inference on `train.path_to_test_data` and writes to `train.infer_path`. `infer` / `export` / `bench` auto-pick the latest `<exp_name>_<date>` run under `train.path_to_save`.

Every `dfine` command also has a `make` alias (`make train` == `dfine train`), and any config key can be overridden inline:

```bash
dfine train exp_name=my_exp model_name=m train.epochs=100
```

Enable **DDP** (multi-GPU) by setting `train.ddp.enabled: True` and `train.ddp.n_gpus: N` in config. Then just run `dfine train` - it auto-launches with `torchrun`.

### Training Features

| Feature | Description |
|:--------|:------------|
| **Muon optimizer** | Optional Newton–Schulz optimizer for encoder/decoder attention+MLP matrices |
| **DDP** | Multi-GPU distributed training with SyncBatchNorm |
| **AMP** | Automatic mixed precision (~40% less VRAM, ~15% faster) |
| **EMA** | Exponential moving average of weights |
| **Gradient accumulation** | Effective batch size = `batch_size x b_accum_steps` |
| **Knowledge distillation** | Set `train.kd.teacher` to a trained teacher's `model.pt` (same classes and channels). The frozen teacher adds its predictions to the student's loss. Start with a teacher one size up and 40% bigger input size.
| **Automatic batch size** |  `train.batch_size: -1` probes a full training step (incl. the KD teacher) and targets ~70% of VRAM |
| **Gradient clipping** | Configurable max norm |
| **Mosaic augmentation** | 4-image mosaic with affine transforms (recommended for detection) |
| **Albumentations** | Rotation, flip, blur, noise, gamma, grayscale, HSV color jitter, coarse dropout, multiscale (configurable size range) |
| **OneCycleLR scheduler** | Separate learning rates for backbone and head |
| **Early stopping** | Configurable patience |
| **Resume** | After each epoch the run dir gets `resume.pt` (weights, EMA, optimizer, scheduler, RNG states). `dfine train train.resume=<run dir>` continues a stopped run from its last finished epoch with the same config (paths, `num_workers` and logging may change). Deleted when the run ends |
| **WandB integration** | Automatic experiment tracking |
| **Optimal threshold search** | Auto-finds best confidence threshold after training |
| **Background warm-up** | Ignore background-only images for N initial epochs |
| **[Tiled training](#tiled-training-and-inference)** | For tiled inference, train on matching tiles first. Set `train.tiling.size`, run `dfine tile` to cut the dataset, then run `dfine train`. |
| **Decoded-image cache** | `train.cache_images` decodes each image (and sem_seg mask) once into an uncompressed `.npy` under `<data>/.image_cache` and memory-maps it after: for large images when decoding bottlenecks training |
| **Autoresearch loop** | Research/execute loop for agents (semantic segmentation on Cityscapes), see `experiments/program.md` |

## Export

| Format | Half Precision | Notes |
|:-------|:--------------:|:------|
| **ONNX** | - | With optional fused postprocessor |
| **TensorRT** | FP16 | Must be exported on the target GPU and TensorRT version. **Static input shape only** |
| **OpenVINO** | FP16, INT8 | Single export for FP32 or FP16 (pick during inference) and separate INT8 quantization script |
| **CoreML** | FP16, INT8 | Cross-platform export, inference on macOS / iOS. FP32 and INT8 exported by default  |

> **Tip**: FP16 is the best latency/accuracy trade-off for GPU (TensorRT) and CPU (OpenVINO). For Apple Silicon (CoreML), FP32 is faster.

> **Note**: ONNX and TensorRT graphs compute the deformable attention's bilinear sampling with gathers instead of `GridSample` (OpenVINO keeps `GridSample`, which is faster on Intel GPUs). TensorRT (10.13 to 11.4) mis-executes `GridSample` in this attention ([NVIDIA/TensorRT#4813](https://github.com/NVIDIA/TensorRT/issues/4813)): engines lost accuracy even at batch 1, and a batched engine returned different results per batch slot for identical images. With the gather graph a batched engine (`export.max_batch_size > 1`) is identical across slots and to batch 1. Engines exported before this change keep the problem - re-export them.

After export, a parity self-check (`export.parity`, on by default) runs each backend on a shared input and compares it with torch - the cosine and the largest gap of the sorted top-K detection scores, and the IoU of each confident torch box with its best same-label box (fused graphs: ONNX, TensorRT, CoreML) - and writes `parity.csv` next to the weights.

From Python, `export` needs only a checkpoint, no config or run directory: the architecture comes from the weights and the input size from the checkpoint's metadata (else a `config.yaml` next to it, else 640x640). Artifacts are written next to the checkpoint under the same name, and it raises if a requested format is not produced. `dfine export` maps the config onto this same function; on a machine without CUDA it exports on the CPU and skips TensorRT, with a warning.

```python
from dfine_seg import export

paths = export("weights/coco_s.pt", ["tensorrt"], half=True, max_batch_size=1)
paths["tensorrt"]  # Path("weights/coco_s.engine")
```

Other options: `img_size`, `task` (`"detect"` from segment weights), `dynamic_input`, `sem_seg_probs`, `device`, `output_dir` / `name` (where the artifacts go) and `parity` / `parity_image`.

For `task: kpts` the graph has one more output, `kpts` `[B, K_top, num_kpts, 4]`: x, y in input pixels plus the presence and visible scores, gathered with the same top-K as the boxes. ONNX, TensorRT, OpenVINO and CoreML carry it.

For `task: sem_seg` every backend gets the same fused-argmax graph: a single int32 `sem_seg` output `[B, H, W]` (label map at input resolution, no detection postprocessor), and parity compares per-pixel argmax agreement instead of score cosine.

## Inference

### Backends

Six inference backends in `dfine_seg/infer/`:

| Backend | Format | Devices |
|:--------|:-------|:--------|
| **Torch** | `.pt` | CUDA, MPS, CPU |
| **TensorRT** | `.engine` | CUDA |
| **OpenVINO** | `.xml` | CPU, iGPU |
| **ONNX Runtime** | `.onnx` | CPU; CUDA with `onnxruntime-gpu` and `device="cuda"` |
| **CoreML** | `.mlpackage` | macOS (GPU), iOS |
| **LiteRT** | `.tflite` | CPU, mobile / edge (Android), support paused |

Output contract: detection / instance segmentation wrappers return `labels`, `boxes`, `scores` (+ `masks` `[N, H, W]` for `segment`, + `kpts` `[N, K, 4]` for `kpts`: x, y in original image pixels, presence and visible scores, all K points returned); sem_seg wrappers return a `sem_seg` `[H, W]` label map at original image resolution. Exported with `export.sem_seg_probs: True` (or `TorchModel(..., sem_seg_probs=True)` for `.pt`), sem_seg graphs gain a second output and the wrappers also return `sem_seg_probs` `[C, h, w]` float32, the per-class softmax at 1/4 of the model input (letterbox pads included), and `sem_seg_probs_tf`, a 3x3 matrix mapping original-image pixel `(x, y, 1)` to probs-map pixel coordinates (compose with camera intrinsics as `K' = tf @ K`). Use it where per-class confidence matters, e.g. traversability cost maps or lidar / BEV fusion; the label map is unchanged. For sem_seg, `dfine infer` writes palette overlays + GT-style grayscale PNG label maps (crops and tracking are box-based and skipped).

Also provided:

- `Bytetrack` - simple implementation of object tracker
- `SAM3` - text-promptable zero-shot segmentation for auto-labeling (multi-class: repeat `--prompt` or pass `"car, person"`; `--classes FILE` maps each class to several synonym prompts; `--task sem_seg` writes dense class-id masks for semantic segmentation)
- C++ core (`libdfine_seg.so`) for TensorRT engines, a V4L2 camera app and an NVDEC -> NVENC video app: [cpp/README.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/cpp/README.md)
- ROS 2 node on the C++ core: [ros2/dfine_seg_ros](https://github.com/ArgoHA/D-FINE-seg/blob/main/ros2/dfine_seg_ros/README.md)

### Tiled training and inference

For small objects in large images, set `train.tiling.size` to match `train.img_size` (e.g. `[640, 640]`). The default overlap is 20%.

After splitting the dataset, run `dfine tile` then `dfine train`. Keep `train.data_path` unchanged. Rerun `dfine tile` after changing the data or tiling settings.

Training reports **per-tile metrics**. Use `dfine bench` for full-image accuracy and latency. It merges predictions automatically, as do `dfine infer` and `dfine check-errors`.

For standalone inference, reuse the training settings with `dfine predict model.pt photo.jpg --tile 640 --tile-overlap 0.2` or Python. Tiling does not support `sem_seg_probs`.

```python
from dfine_seg import Tiler, load_model, read_image

model = Tiler(load_model("model.pt"), size=640, overlap=0.2)
out = model(read_image("photo.jpg"), bgr=True)[0]
```

### Multi-Object Tracking

A simplified ByteTrack ([Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)) is included for persistent object tracking across video frames - uses constant-velocity motion prediction with EMA-smoothed velocity instead of a Kalman filter, blends IoU with centroid distance in the match cost, and does per-class matching by default.

### Demo

```bash
dfine demo         # == make demo, then open http://127.0.0.1:7860
```

A small web UI with no extra dependencies for running a model on an image (upload, drag-and-drop or paste), the live webcam, or a video file. Default model - COCO detection `s`. The **Model** panel allows you to pick another weights that were released (all supported tasks) or upload of your own `.pt` / `.onnx` / `.engine` / `.xml`. The confidence slider re-runs the current image as you drag. SAM3 is selectable as a second backend for text-promptable segmentation (needs `pip install 'dfine-seg[label]'`; prompts are comma-separated, each one becomes a class).

It serves on `0.0.0.0:7860` (LAN-reachable) and prints a warning on startup: the Model panel loads any path the browser sends, so anyone who can reach the port can load files off this machine. `dfine demo --host 127.0.0.1` restores local-only. Browsers allow the webcam only on `localhost` or https, so from another machine open it through an SSH tunnel (`ssh -L 7860:localhost:7860 host`).

### NVIDIA Jetson

Tested on a Jetson Orin Nano 8 GB with JetPack 7.2 (TensorRT 11.4). pip has no TensorRT for Jetson, so install into a venv that sees JetPack's own:

```bash
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install 'dfine-seg[trt]'
```

Copy `model.onnx` from the training machine (export writes it next to `model.pt`) and build the engine on the Jetson - an engine only runs on the GPU and TensorRT version that built it.
If you want to export `.pt` -> `.engine` on the Jetson itself - also run `pip install onnxscript onnxsim`.

```python
from dfine_seg import export, load_model, read_image

engine = export("model.pt", "tensorrt")["tensorrt"]  # model.engine next to model.onnx

model = load_model(engine, names={0: "ground", 1: "sky"}) # pass custom names dict for custom models
out = model(read_image("frame.png"))[0]
```

An engine stores no class names and no preprocessing settings: pass `names` and the values your training config used (e.g. `keep_ratio=True`) to `load_model`. Without Python, use the [C++ core](https://github.com/ArgoHA/D-FINE-seg/blob/main/cpp/README.md) (`make cpp`), or the [ROS 2 node](https://github.com/ArgoHA/D-FINE-seg/blob/main/ros2/dfine_seg_ros/README.md) built on it.

## Benchmarks

### Semantic segmentation - Cityscapes at native 1024x2048

28 models from 5 families: the five D-FINE-seg sizes trained by us and 23 official Cityscapes checkpoints (YOLO26-sem, EfficientViT-Seg, SegFormer, Mask2Former), none of them retrained. Input is the whole 1024x2048 frame in one forward pass; each model runs its own framework's shipped pre- and postprocessing and is scored by one validator on the 500 val images. TensorRT fp16, batch 1, RTX 5070 Ti. **e2e ms** includes each framework's CPU pre- and postprocessing; **engine ms** is pure TensorRT execute. Full table, per-class IoU, protocol and every known asymmetry: [cityscapes-benchmark](https://github.com/ArgoHA/cityscapes-benchmark).

| model | params (M) | mIoU | pixel acc | engine ms | e2e ms |
|---|---:|---:|---:|---:|---:|
| **D-FINE-seg-N** | 3.36 | 77.99 | 96.03 | 3.02 | 4.21 |
| **D-FINE-seg-S** | 7.99 | 81.12 | 96.47 | 5.38 | 6.37 |
| **D-FINE-seg-M** | 15.95 | 81.41 | 96.55 | 7.42 | 8.26 |
| **D-FINE-seg-L** | 24.97 | 83.80 | 96.93 | 8.98 | 9.77 |
| **D-FINE-seg-X** | 56.3 | **84.84** | **97.10** | 14.18 | 14.64 |
| YOLO26x-sem | 40.13 | 83.58 | 96.79 | 10.37 | 13.58 |
| EfficientViT-L2 | 52.61 | 83.20 | 96.87 | 9.56 | 19.87 |
| Mask2Former-Swin-L | 215.46 | 83.33 | 96.91 | 64.51 | 94.07 |
| SegFormer-B5 | 84.61 | 81.41 | 96.62 | 38.81 | 42.12 |

- **D-FINE-seg-X vs Mask2Former-Swin-L** (the most accurate Mask2Former checkpoint): +1.51 mIoU, 4.5x lower engine latency, 6.4x lower end-to-end latency, about a quarter of the parameters. X has the highest mIoU and pixel accuracy of the 28 models.
- **D-FINE-seg-L vs YOLO26x-sem** (the most accurate YOLO26-sem checkpoint): +0.22 mIoU, +0.14 pixel acc, 13% lower engine latency, 28% lower end-to-end latency, 38% fewer parameters. One training seed and a small margin, so read it as "matches or beats".
- **Cityscapes test** (held-out 1525 images, official evaluation server): D-FINE-seg-X 83.23 vs YOLO26x-sem 82.10 mIoU - the val margin holds on test.

### Cityscapes - vs YOLO26 and RF-DETR (fine-tuning)

500 Cityscapes val images at original 2048x1024, TensorRT 10.13 FP16, batch 1, RTX 5070 Ti - same protocol and latency columns as above, with confidence thresholds tuned per framework to maximize F1. Full protocol: [cityscapes-benchmark](https://github.com/ArgoHA/cityscapes-benchmark).

#### Detection

| model | params (M) | input | conf | **F1** | precision | recall | IoU | e2e ms | engine ms |
|---|---|---|---|---|---|---|---|---|---|
| **D-FINE-seg S** | 10.29 | 640x640 | 0.5 | **0.703** | 0.817 | 0.617 | 0.446 | **2.0** | **1.38** |
| YOLO26-M | 21.79 | 640x640 | 0.25 | 0.691 | 0.792 | 0.613 | 0.432 | 3.03 | 1.59 |
| RF-DETR-medium | 33.39 | 576x576 | 0.35 | 0.673 | 0.769 | 0.599 | 0.409 | 10.2 | 1.45 |

#### Instance segmentation

| model | params (M) | input | conf | **F1** | precision | recall | IoU | e2e ms | engine ms |
|---|---|---|---|---|---|---|---|---|---|
| **D-FINE-seg S** | 11.87 | 640x640 | 0.5 | **0.661** | 0.748 | 0.592 | 0.375 | **3.09** | 1.9 |
| YOLO26-M | 26.98 | 640x640 | 0.25 | 0.599 | 0.688 | 0.53 | 0.312 | 5.32 | 2.05 |
| RF-DETR-seg-medium | 35.4 | 432x432 | 0.35 | 0.62 | 0.789 | 0.51 | 0.346 | 16.81 | **1.77** |

The 640 semantic segmentation comparison is superseded by the native-resolution results above. Metric definitions, the VisDrone and TACO benchmarks, COCO-style APs and the export-format comparisons: [docs/benchmarks.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/docs/benchmarks.md). Steps to reproduce the VisDrone and TACO results: [paper_assets/src/reproduce.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/paper_assets/src/reproduce.md)

### Person keypoints - COCO val2017

The released `dfine_kpts_*_coco.pt` weights vs the official YOLO26-pose weights and RF-DETR Keypoint (Preview). All 5,000 val2017 images, official COCO evaluation; each framework runs its own TensorRT fp16 pipeline, batch 1, end-to-end latency on an RTX 5070 Ti. Bold: best in each size group.

| model | params (M) | kpt AP | person box AP | e2e ms |
|---|---:|---:|---:|---:|
| D-FINE-seg-N | 4.60 | 55.87 | **51.08** | **1.40** |
| YOLO26n-pose | 2.93 | **56.16** | 43.34 | 1.84 |
| **D-FINE-seg-S** | 13.46 | **66.68** | **61.17** | **1.97** |
| YOLO26s-pose | 10.36 | 62.23 | 47.55 | 2.13 |
| **D-FINE-seg-M** | 22.85 | **68.77** | **63.14** | **2.48** |
| YOLO26m-pose | 21.54 | 68.16 | 49.42 | 2.68 |
| **D-FINE-seg-L** | 34.77 | **70.25** | **65.06** | **2.95** |
| YOLO26l-pose | 25.93 | 69.45 | 49.74 | 3.21 |
| **D-FINE-seg-X** | 66.14 | 70.99 | **66.06** | **4.03** |
| YOLO26x-pose | 57.56 | 71.03 | 50.56 | 4.51 |
| RF-DETR Keypoint (Preview) | 40.72 | **71.87** | 51.64 | 4.79 |

- **Keypoints**: S, M and L beat YOLO26-pose of the same size at 7-8% lower latency, X ties YOLO26x-pose at 11% lower latency, N is 0.29 behind YOLO26n-pose at 24% lower latency. RF-DETR Keypoint (Preview) is the most accurate, +0.88 over X at 19% higher latency.
- **Person boxes**: the gap comes from small people (under 32x32 px, 40% of COCO's people), whom keypoint AP does not score: box AP on them alone is 46.6 for X and 14.1 for YOLO26x-pose, while on medium and large people the two are within 3 AP. YOLO26-pose was trained without the COCO people that have no labelled keypoints; D-FINE-seg keeps them as box targets.

Full table (AP50, AP75, APm, APl), protocol, the box AP breakdown and training details: [docs/benchmarks.md](https://github.com/ArgoHA/D-FINE-seg/blob/main/docs/benchmarks.md#person-keypoints---coco-val2017)

### C++ core

The [C++ core](https://github.com/ArgoHA/D-FINE-seg/blob/main/cpp/README.md) on a 1920x1080 frame already on the GPU: preprocess, TensorRT fp16 and postprocess, results left on the GPU. S models at 640x640, RTX 5070 Ti, `cpp/examples/bench.cpp`. Async runs 4 execution contexts in parallel.

| | detect | segment | sem_seg | kpts |
|---|---|---|---|---|
| blocking, 1 slot | 1.001 ms (999 fps) | 1.364 ms (733 fps) | 1.140 ms (877 fps) | 1.290 ms (775 fps) |
| async, 4 slots | 0.578 ms (1730 fps) | 0.991 ms (1009 fps) | 0.926 ms (1080 fps) | 0.775 ms (1290 fps) |

## Outputs

| Output | Location | Description |
|:-------|:---------|:------------|
| Models + logs | `output/models/{exp_name}_{date}/` | Weights, training metrics, confusion matrix, F1 vs threshold plots, per-class metrics, bench metrics, calculated optimal threshold |
| Training history | `output/models/{exp_name}_{date}/history.jsonl` | One JSON line per epoch: val metrics, train loss, LR per param group, mosaic prob, best flag, epoch time |
| Debug images | `output/debug_images/` | Preprocessed training images (with augmentations) |
| Eval predictions | `output/eval_preds/` | Val set predictions with GT (green) and preds (blue) |
| Bench images | `output/bench_imgs/` | Predictions from all exported models (`bench.save_images: False` skips them for a faster bench) |
| Infer | `output/infer/` | Visualizations + YOLO txt annotations (sem_seg: overlays + PNG label maps) |
| Check errors | `output/check_errors/` | FP and FN only - for finding mislabeled samples |

## Result examples

**Training**

![Training](https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/train.png)

**Benchmarking**

![Benchmarking](https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/bench.png)

**WandB dashboard**

![WandB](https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/wandb.png)

**Inference**

<p align="center">
  <img src="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/infer_detect.jpg" width="66%">
  <img src="https://raw.githubusercontent.com/ArgoHA/D-FINE-seg/main/assets/infer_segment.jpg" width="28%">
</p>

## Contributing

Questions, bug reports and change proposals go to [GitHub Issues](https://github.com/ArgoHA/D-FINE-seg/issues). Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request: changes are discussed in an issue first.

### Running tests

In a clone, `uv sync` installs every extra and the test tools. `make test-fast` runs the CPU suite that CI runs; `make test` adds the slow tests (pretrained weights) and the GPU tests, including fixture-based regression tests over model outputs. Tests for a backend that is not installed, such as TensorRT, are skipped.

## Citation

If you use D-FINE-seg in your research, please cite:

```bibtex
@article{saakyan2026dfineseg,
  title={D-FINE-seg: Object Detection and Instance Segmentation Framework with multi-backend deployment},
  author={Saakyan, Argo and Solntsev, Dmitry},
  eprint={2602.23043},
  journal={arXiv preprint arXiv:2602.23043},
  year={2026}
}
```

And the original D-FINE paper:

```bibtex
@misc{peng2024dfine,
      title={D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement},
      author={Yansong Peng and Hebei Li and Peixi Wu and Yueyi Zhang and Xiaoyan Sun and Feng Wu},
      year={2024},
      eprint={2410.13842},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

If you use the Cityscapes-trained semantic-segmentation weights, also cite the Cityscapes dataset:

```bibtex
@inproceedings{Cordts2016Cityscapes,
  title={The Cityscapes Dataset for Semantic Urban Scene Understanding},
  author={Cordts, Marius and Omran, Mohamed and Ramos, Sebastian and Rehfeld, Timo and Enzweiler, Markus and Benenson, Rodrigo and Franke, Uwe and Roth, Stefan and Schiele, Bernt},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2016}
}
```

## License

The code is licensed under the [Apache 2.0 License](https://github.com/ArgoHA/D-FINE-seg/blob/main/LICENSE).

The released Cityscapes semantic-segmentation weights (`dfine_sem_{n,s,m,l,x}_cityscapes.pt`) are derivative works of the [Cityscapes dataset](https://www.cityscapes-dataset.com/) and inherit its [terms of use](https://www.cityscapes-dataset.com/license/): they may be distributed for non-commercial purposes such as academic research, teaching, scientific publications, or personal experimentation, but not for commercial gain. Train on your own data and the resulting model is yours to ship commercially - the code stays Apache-2.0 (no AGPL).

The COCO weights (detection, instance segmentation, person keypoints) are released under Apache-2.0. They were trained on [COCO](https://cocodataset.org/) annotations (CC BY 4.0).

## Acknowledgement

The detection core is based on the [D-FINE](https://github.com/Peterande/D-FINE) paper and architecture. The mask head design follows the [Mask DINO](https://arxiv.org/abs/2206.02777) paradigm. Thank you to both teams for their excellent work.

Benchmarks in this project use the [COCO](https://cocodataset.org/), [Cityscapes](https://www.cityscapes-dataset.com/), [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) and [TACO](http://tacodataset.org/) datasets. We thank the authors for making these datasets publicly available.
