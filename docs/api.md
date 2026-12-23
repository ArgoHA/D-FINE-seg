# Python API

Every public name of the `dfine-seg` package in one page. The CLI (`dfine ...`) is covered in the [README](https://github.com/ArgoHA/D-FINE-seg/blob/main/README.md).

```python
from dfine_seg import Visualizer, load_model, read_image

model = load_model("s")                    # COCO detection, weights auto-downloaded
img = read_image("image.jpg")              # BGR uint8, HWC
out = model(img)[0]                        # one result dict per image
print([model.names[int(i)] for i in out["labels"]], out["boxes"])
drawn = Visualizer(model)(img, out)        # annotated BGR copy
```

| Name | Import | What it does |
|:--|:--|:--|
| [`load_model`](#load_model) | `from dfine_seg import load_model` | Load released weights or your own file, get a model object |
| [`model(...)`](#calling-a-model) | - | Run inference, get one result dict per image |
| [`read_image`](#read_image) | `from dfine_seg import read_image` | Read an image file or PIL image into the array a model takes |
| [`Visualizer`](#visualizer) | `from dfine_seg import Visualizer` | Draw any task's results on an image |
| [`Tiler`](#tiler) | `from dfine_seg import Tiler` | Run a model on overlapping tiles of a large image |
| [`export`](#export) | `from dfine_seg import export` | Export a `.pt` to ONNX, TensorRT, OpenVINO, CoreML |
| [`pretrained_path`](#pretrained_path) | `from dfine_seg import pretrained_path` | Local path of a released checkpoint, downloaded on first use |
| [`COCO_NAMES`](#constants) | `from dfine_seg.api.coco_names import COCO_NAMES` | `{0: "person", ...}`, the 80 COCO class names |
| [`SIZES`, `TASKS`, `__version__`](#constants) | `from dfine_seg import SIZES, TASKS, __version__` | Valid sizes, valid tasks, package version |

## load_model

```python
load_model(model="s", task=None, *, dataset=None, weights_dir=None, names=None, **kwargs)
```

- `model`: a size (`"n"`, `"s"`, `"m"`, `"l"`, `"x"`) for released weights, or a path to `.pt`, `.engine`, `.onnx`, `.xml` (OpenVINO) or `.mlpackage` (CoreML).
- `task`: `"detect"` (default), `"segment"`, `"sem_seg"` or `"kpts"`. It picks the released weights for a size. For a `.pt` path it is read from the checkpoint, so you rarely need it. Graph files (`.engine`, `.onnx`, `.xml`, `.mlpackage`) keep the task they were exported with: a different `task` raises `ValueError`.
- `dataset`: only for `task="detect"`: `"coco"` (default) or `"obj2coco"` (Objects365 pretraining, then COCO).
- `weights_dir`: where released weights are downloaded. Default: `./pretrained/` if the file is already there, else the Hugging Face cache.
- `names`: `{class_id: name}`. Overrides the names the model carries. Graph files carry none, see [below](#engine-onnx-and-other-graph-files).
- `**kwargs`: passed to the backend wrapper's constructor. The useful ones:

| Keyword | Default | Meaning |
|:--|:--|:--|
| `conf_thresh` | `0.5` | Score threshold: one float or a per-class list. Can also be set [per call](#calling-a-model). |
| `keep_ratio` | `.pt`: from the checkpoint; graph files: `False` | Letterbox (keep aspect ratio) instead of a plain resize. Use the value your training config used. |
| `input_height`, `input_width` | `.pt`: from the checkpoint, else 640 | Model input size. `.engine` and static graphs use their own fixed size. |
| `device` | per backend | `.pt`: `cuda`, else `mps`, else `cpu`. `.engine`: `cuda`. `.onnx`: `cpu` (pass `"cuda"`, needs `onnxruntime-gpu`). `.xml`: an Intel GPU if found, else `"CPU"`. |
| `labels_to_use` | all classes | Keep only these class ids. For `sem_seg` the other pixels become 255. |
| `apply_nms`, `nms_iou_thresh` | `True`, `0.7` | Class-agnostic NMS on the kept boxes. |
| `binarize_masks`, `mask_threshold` | `True`, `0.5` | `segment`: masks as uint8 0/1. `binarize_masks=False` returns float32 probabilities. |
| `sem_seg_probs` | `False` | `.pt` only: also return the per-class softmax. For graph files, export with `sem_seg_probs=True`. |
| `half` | `False` | `.xml` only: run OpenVINO in FP16. |

Returns the backend wrapper itself: `TorchModel`, `TRTModel`, `ONNXModel`, `OVModel` or `CoreMLModel` from [`dfine_seg/infer/`](https://github.com/ArgoHA/D-FINE-seg/blob/main/dfine_seg/infer/). All of them have the same [call contract](#calling-a-model). Useful attributes: `names` (`{id: name}` or `None`), `input_size` (`(h, w)`), `keep_ratio`.

```python
model = load_model("s", task="segment")                 # COCO instance segmentation
model = load_model("x", task="sem_seg")                 # Cityscapes semantic segmentation
model = load_model("s", task="kpts")                    # COCO person keypoints
model = load_model("runs/exp/model.pt", conf_thresh=0.3)
```

Released weights: detection `n`-`x` (`obj2coco`: `s`-`x`), `segment` `n`-`x`, `sem_seg` `n`-`x`, `kpts` `n`-`x`. Other combinations raise `ValueError`.

### Engine, ONNX and other graph files

A `.pt` checkpoint carries its class names and preprocessing settings. `.engine`, `.onnx`, `.xml` and `.mlpackage` files carry neither. Without `names=`, `model.names` is `None` and `model.names[i]` raises `TypeError`. `keep_ratio` defaults to `False`, which hurts accuracy for a model trained with `keep_ratio: True`. So pass both, as in your training config:

```python
from dfine_seg import load_model
from dfine_seg.api.coco_names import COCO_NAMES

model = load_model("model.engine", names={0: "ground", 1: "sky"}, keep_ratio=True)
model = load_model("dfine_s_obj2coco.engine", names=COCO_NAMES)  # engine exported from released COCO weights
```

## Calling a model

```python
model(inputs, bgr=True, conf_thresh=None) -> list[dict]
```

- `inputs`: one HWC uint8 image, or a batch: a list of HWC images or a BHWC array. Any image size.
- `bgr`: `True` for BGR input (`read_image` of a `.jpg`/`.png`, OpenCV frames). Pass `False` for 3-channel RGB (PIL images, `.npy`). Ignored for 4-channel input.
- `conf_thresh`: overrides the threshold for this call only. One float or a per-class list. Ignored for `sem_seg`.

Returns a list with one dict per image of `torch.Tensor` values. Boxes, keypoints, masks and label maps are in original image pixels.

| Task | Key | Shape | dtype | Content |
|:--|:--|:--|:--|:--|
| detect, segment, kpts | `labels` | `[N]` | int64 | class ids |
| | `boxes` | `[N, 4]` | float32 | x1, y1, x2, y2 in pixels |
| | `scores` | `[N]` | float32 | confidence |
| segment | `masks` | `[N, H, W]` | uint8 | 0/1 per object (float32 probabilities with `binarize_masks=False`). `[0, H, W]` when nothing is detected. |
| kpts | `kpts` | `[N, K, 4]` | float32 | x, y in pixels, presence score, visible score. All K points are returned: threshold presence yourself. |
| sem_seg | `sem_seg` | `[H, W]` | uint8 | class id per pixel (255 = ignored) |
| sem_seg + probs | `sem_seg_probs` | `[C, h, w]` | float32 | per-class softmax at 1/4 of the model input, letterbox pads included |
| | `sem_seg_probs_tf` | `[3, 3]` | float32 | maps an original-image pixel `(x, y, 1)` to `sem_seg_probs` pixel coordinates |

Tensors stay on the device the model ran on: GPU for `.pt` on CUDA and for `.engine`, CPU for `.onnx`, `.xml` and `.mlpackage`. Use `.cpu().numpy()` for numpy.

```python
out = model(img, conf_thresh=0.7)[0]                            # stricter for this call only
outs = model([img1, img2])                                      # batch: one dict per image
boxes = out["boxes"].cpu().numpy()
```

## read_image

```python
read_image(source) -> np.ndarray  # HWC uint8
```

- `.jpg`, `.png` and other OpenCV formats: BGR. Pass to a model as is.
- `.npy`: the array as stored, RGB or RGB + extra channels for 4-channel models. Pass `bgr=False` for 3-channel arrays.
- A PIL image: RGB. Pass `bgr=False`.

Raises `FileNotFoundError` if the file can't be read.

```python
from PIL import Image

out = model(read_image(Image.open("image.jpg")), bgr=False)[0]
```

## Visualizer

```python
Visualizer(model=None, *, n_classes=None, class_names=None, ignore_index=255, skeleton=None,
           kpt_conf_thresh=None, kpt_visible_thresh=None)
visualizer(img, result, legend=True, alpha=0.6, minimize=False) -> np.ndarray
```

One drawing entry point for every task: boxes, masks, keypoints, or a color overlay for `sem_seg`.

- `model`: a model from `load_model` (or a `Tiler`). Class count, names and the keypoint skeleton are read from it. An int is taken as the class count. Without names it labels boxes with class ids.
- `class_names`, `n_classes`: override what the model provides.
- `ignore_index`: `sem_seg` pixels with this id stay undrawn.
- `skeleton`, `kpt_conf_thresh`, `kpt_visible_thresh`: keypoint drawing. A `.pt` provides them. Defaults: no skeleton, 0.5, 0.5.

The call takes `img` as 3-channel BGR HWC uint8 and `result` as one image's dict (`model(img)[0]`, not the list). `alpha` is the overlay opacity. `minimize=True` draws boxes and masks without text. For `sem_seg`, `legend` adds a top-left key of the classes in the frame, in class-id order; classes covering under 0.02% of the pixels are left out as noise. `legend=False` or `minimize=True` drops it. It returns an annotated copy. Masks may be on any device.

For 4-channel models, draw on the RGB part converted to BGR:

```python
import cv2

arr = read_image("frame.npy")                               # RGB + extra channel
drawn = Visualizer(model)(cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), model(arr)[0])
```

## Tiler

```python
Tiler(model, size, overlap=0.2, batch=None)
tiler(inputs, bgr=True, conf_thresh=None) -> list[dict]
```

Runs a model on overlapping tiles and merges the results into full-image pixels. Use it for images much larger than the model input. It only helps a model trained on tiles cut the same way (`dfine tile`).

- `model`: any model from `load_model`.
- `size`: tile size in source pixels, an int or `(h, w)`. Usually your training `train.tiling.size`.
- `overlap`: share of a tile that its neighbor also covers, in `[0, 1)`.
- `batch`: tiles per model call. Default: the model's `max_batch_size` (8 for `.pt`, the exported batch for an engine).

The call contract and output are the model's own. `sem_seg_probs` is not supported. Attributes such as `names` come from the wrapped model, so `Visualizer(tiler)` works.

```python
tiler = Tiler(load_model("model.pt"), size=640, overlap=0.2)
out = tiler(read_image("photo.jpg"))[0]
```

## export

```python
export(ckpt, formats=("onnx",), *, half=True, max_batch_size=1, img_size=None, task=None,
       dynamic_input=False, sem_seg_probs=False, device=None, output_dir=None, name=None,
       parity=False, parity_image=None) -> dict[str, Path]
```

Exports a `.pt` checkpoint. No config is needed. Needs `pip install 'dfine-seg[export]'`, plus `'dfine-seg[trt]'` for TensorRT. Building an engine from an `.onnx` needs only `[trt]`.

- `ckpt`: a `.pt` path or a released name such as `"dfine_s_coco.pt"` (downloaded into the current directory). An `.onnx` from an earlier export builds only a TensorRT engine, next to it, without torch: the Jetson path.
- `formats`: one or a list of `"onnx"`, `"tensorrt"`, `"openvino"`, `"coreml"`. `None` = all four.
- `half`: FP16 TensorRT engine.
- `max_batch_size`: above 1, the graphs get a dynamic batch axis up to this size.
- `img_size`: input size, an int or `(h, w)`. Default: the checkpoint's, else a `config.yaml` next to it, else 640.
- `task`: the checkpoint's own. The only alternative is `"detect"` from `segment` weights.
- `dynamic_input`: dynamic H/W for ONNX and OpenVINO. TensorRT and CoreML stay static.
- `sem_seg_probs`: `sem_seg` only. Adds the softmax output (see [results](#calling-a-model)).
- `output_dir`, `name`: files go to `<output_dir>/<name>.<ext>`. Default: the checkpoint's folder and file name.
- `parity`, `parity_image`: compare each artifact with torch on one image and write `parity.csv`.

Returns `{format: path}` for the requested formats. A TensorRT export also leaves its `.onnx` next to the engine. Raises if a format is not produced.

Build a TensorRT engine on the GPU that will run it: an engine works only with the GPU model and TensorRT version that built it.

```python
paths = export("runs/exp/model.pt", ["onnx", "tensorrt"])   # {"onnx": ..., "tensorrt": .../model.engine}
engine = export("model.onnx", "tensorrt")["tensorrt"]       # on the Jetson, from a copied .onnx
```

## pretrained_path

```python
pretrained_path(size, task="detect", dataset=None, weights_dir=None) -> str
```

Path to a released checkpoint, downloaded from [Hugging Face](https://huggingface.co/ArgoSA/D-FINE-seg) on first use. Same arguments as in `load_model`. To export released weights, pass the file name instead (`export("dfine_s_coco.pt", ...)`) or set `output_dir`: `export` writes next to its input, here the Hugging Face cache.

```python
path = pretrained_path("s", task="segment")   # .../dfine_seg_s_coco.pt
```

## Constants

- `COCO_NAMES`: `{0: "person", ..., 79: "toothbrush"}`. Import it from `dfine_seg.api.coco_names`, it is not exported at the top level. Released COCO `.pt` files load with these names already; pass them as `names=` for graph files exported from them.
- `SIZES`: `("n", "s", "m", "l", "x")`.
- `TASKS`: `("detect", "segment", "sem_seg", "kpts")`.
- `__version__`: the installed package version, e.g. `"0.9.1"`.
