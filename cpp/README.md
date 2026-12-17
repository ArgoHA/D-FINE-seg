# D-FINE-seg C++ inference

One source tree, several targets:

| | what it is | deps beyond CUDA/TensorRT | build |
|---|---|---|---|
| **core** (`libdfine_seg.so` + `include/dfine_seg.h`, C++ wrapper `dfine_seg.hpp`) | engine + fused pre/postprocess kernels. Embed it in your software. | none | `make cpp` |
| **camera** (`dfine_seg_cam`, `libdfine_seg_v4l2.so`) | V4L2 camera -> core, zero-copy, any number of models: the reference for a robot. Linux. | none | `make cpp` |
| **video** (`dfine_seg_e2e`) | NVDEC -> core -> GPU overlay -> NVENC, annotated mp4 out. | ffmpeg, NVDEC, NVENC | `make cpp_e2e` |
| **ROS 2 node** | the core on a camera, as ROS 2 messages: [ros2/dfine_seg_ros](../ros2/dfine_seg_ros/README.md) | ROS 2 | colcon |

The core is what ships to a robot or a drone: `readelf -d libdfine_seg.so` lists only `libnvinfer.so.11` (the TensorRT major it was built against), `libcudart` and libc. The apps and the ROS node are *consumers* of it, through the public API only.

The task follows the engine: `labels/boxes/scores` = detect, `+ masks` = instance segmentation, `+ kpts` = keypoints, an int32 `sem_seg` map = semantic segmentation (`+ sem_seg_probs` with `export.sem_seg_probs`).

## core

```c
#include <dfine_seg.h>

DfineSegModel* m = dfine_seg_open("model.engine", /*device=*/0);
DfineSegSlot*  s = dfine_seg_slot_create(m);

DfineSegImage img = {0};
img.data = pixels; img.w = w; img.h = h; img.fmt = DFINE_SEG_BGR8;   // host memory, tight rows
DfineSegDets d;
dfine_seg_infer(m, s, &img, &d);
for (int i = 0; i < d.count; ++i)
    use(d.labels[i], d.scores[i], &d.boxes[i * 4]);   // boxes in your image's pixels
```

The same in C++, with ownership and exceptions (`dfine_seg.hpp`, header-only):

```cpp
#include <dfine_seg.hpp>

dfine_seg::Model model("model.engine");
dfine_seg::Slot slot(model);                      // the model must outlive its slots
DfineSegDets d = slot.infer(dfine_seg::image(pixels, w, h, DFINE_SEG_BGR8));
```

**Inputs** (`DfineSegImage`): RGB8, BGR8, YUYV (a UVC camera's raw format) or NV12 (a decoder's; BT.601 or BT.709), any size, any row pitch, in host memory or on the device (`on_device = 1`: a device pointer, or the device alias of mapped host memory). Conversion, resize and normalization are one fused kernel - a YUYV camera frame needs no separate conversion pass.

**Resize**: `DFINE_SEG_RESIZE_U8` (default) rounds the bilinear resize to uint8 before normalizing, as training does (albumentations / OpenCV resize the uint8 image) and as the Python `__call__` path does. `dfine_seg_set_resize(m, DFINE_SEG_RESIZE_FLOAT)` keeps the float resize instead: bit-exact with `TRTModel.gpu_run`. Both resize like `F.interpolate(mode="bilinear", align_corners=False, antialias=False)`; OpenCV's fixed-point INTER_LINEAR lands within one level of it.

Keypoint engines (`dfine_seg_info(m)->task == DFINE_SEG_KPTS`) add `num_kpts` points per detection, row `i` belonging to detection `i`:

```c
int K = dfine_seg_info(m)->num_kpts;
float* kp = malloc(d.count * K * 4 * sizeof(float));
dfine_seg_copy_kpts(s, kp, d.count, 0);              // [count, K, 4]: x, y, presence, visible
// x, y in your image's pixels; all K points come back - threshold presence yourself
```

That is the whole blocking path. For throughput, submit without syncing and let the GPU stay fed while your code handles the previous frame:

```c
dfine_seg_infer_async(m, slot[i], &img, stream[i]);
// ... results are DEVICE pointers: dfine_seg_dets / dfine_seg_masks / dfine_seg_sem / dfine_seg_kpts,
//     valid once dfine_seg_event(slot[i]) has fired, until the next infer into that slot.
```

A **slot** is one execution context - its own TRT context, CUDA graph and buffers. One slot per thread for concurrency; two or three per thread to pipeline. Create them before the threads that use them start issuing other CUDA work (slot creation captures a CUDA graph). Tune concurrency with `dfine_seg_bench --slots 1,2,4,8` on the target GPU.

**Fixed input buffers** (a camera's, a decoder's): `dfine_seg_slot_register(s, &img)` captures preprocess + engine for exactly that image into one CUDA graph, replayed whenever `dfine_seg_infer_async` gets an identical `DfineSegImage` - one launch per frame instead of a dozen.

**Results to where you need them**, written by the GPU, into device memory or mapped host memory (`dfine_seg_host_alloc`: page-aligned, pinned and mapped - on a Jetson the zero-copy path; `dfine_seg_host_register` maps memory you own, such as a ROS message's data):

| | |
|---|---|
| `dfine_seg_copy_dets`, `dfine_seg_copy_kpts` | detections (~8 KB) and keypoints to the host |
| `dfine_seg_write_sem` | sem_seg label map as uint8 |
| `dfine_seg_write_sem_probs` | sem_seg probs, `[C, h, w]` or `[h, w, C]` (an image message's layout) |
| `dfine_seg_crop_masks` | instance masks at the image size, each cropped to its box and packed: bytes instead of count x h x w (a 1920x1200 mask is 2.3 MB, its box usually a few percent of that), bit-identical to the same region of the full mask |
| `dfine_seg_upsample_masks` | instance masks at any size, full frames |
| `dfine_seg_resize_rgb` | the image as uint8 RGB at any size, resized as the model saw it - previews, overlays |

**Nothing is copied to the host for you, and nothing is upsampled for you.** Masks come back on the engine's own grid and every transfer above is opt-in, because a full-res upsample the caller did not want is waste (300 instances at 1080p is 1.2 GB; the engine grid is 15 MB). Same reasoning as the Python wrappers, which never force `.cpu()` either.
Boxes and keypoints come out in the pixel space of the image you passed. `train.keep_ratio: True` is not supported yet: the preprocess kernel stretches the image to the engine's input size and has no letterbox path, like `TRTModel.gpu_run`. Use models trained with `keep_ratio: False` (the default).

**Tiled inference** runs overlapping tiles across slots and merges predictions in frame coordinates (RGB8 / BGR8 inputs). Try `dfine_seg_example model.engine frame.ppm 0.5 640` for 640x640 tiles with 20% overlap. See [examples/detect.cpp](examples/detect.cpp) for all four tasks and [dfine_seg.h](include/dfine_seg.h) for the `dfine_seg_infer_tiled` buffer requirements.

`examples/detect.cpp` is a complete consumer (`dfine_seg_example model.engine frame.ppm [conf] [tile_px]`); `examples/bench.cpp` benchmarks untiled inference without any video pipeline:

```bash
./cpp/build/dfine_seg_bench model.engine                        # 1920x1080, 400 iters, 1/2/4/8 slots
./cpp/build/dfine_seg_bench model.engine --width 1280 --height 720 --slots 1,4
```

RTX 5070 Ti, 1920x1080 frame already on the GPU:

| | detect | segment | sem_seg | kpts |
|---|---|---|---|---|
| blocking, 1 slot | 1.001 ms (999 fps) | 1.364 ms (733 fps) | 1.140 ms (877 fps) | 1.290 ms (775 fps) |
| async, 4 slots | 0.578 ms (1730 fps) | 0.991 ms (1009 fps) | 0.926 ms (1080 fps) | 0.775 ms (1290 fps) |

kpts is the released S COCO-pose model (17 points, 640x640). Gathering and scaling the points is fused into the postprocess kernel: +0.6 us per frame at 4 people, +6 us at 203 detections (conf 0).

### in your CMake project

`cmake --install cpp/build --prefix <dir>` installs the libraries, headers and a CMake package:

```cmake
find_package(dfine_seg REQUIRED)        # CMAKE_PREFIX_PATH=<dir>
target_link_libraries(app PRIVATE dfine_seg::dfine_seg)  # + dfine_seg::v4l2 for the camera library
```

The headers need only the CUDA runtime (`cuda_runtime.h`); TensorRT stays inside `libdfine_seg.so`.

## camera

`dfine_seg_cam` runs one or more engines on a V4L2 camera with no ROS: the camera writes raw YUYV straight into GPU-mapped pages (USERPTR), each model replays one CUDA graph per camera buffer, and results land in mapped host memory - no copies anywhere. It is the reference consumer for a robot and the speed baseline of the [ROS 2 node](../ros2/dfine_seg_ros/README.md), which does the same plus messages.

```bash
./cpp/build/dfine_seg_cam --engine sem.engine                                 # /dev/video0, 1920x1200 YUYV, 30 fps
./cpp/build/dfine_seg_cam --engine sem.engine --engine det.engine --frames 900   # two models, one after the other
./cpp/build/dfine_seg_cam --engine det.engine --file frame.yuyv --period-ms 0 --dump out/   # replay one raw frame, flat out
```

It prints start of exposure -> results latency and GPU time per model. `--file` replays a raw frame (`--format yuyv|nv12|rgb|bgr`); `--dump` writes the tensors and results of a replayed frame for parity checks. The V4L2 capture is its own small library (`dfine_seg_v4l2.hpp`, no CUDA) that fills buffers you give it.

Jetson Orin Nano Super, 1920x1200 YUYV camera at 30 fps, a 768x480 sem_seg S with probs: start of exposure -> label map + probs in host memory 34.5 ms, of which 18 ms is the camera's USB transfer and 15.9 ms the GPU (YUYV conversion + resize 0.17 ms). Flat out on a replayed frame: 65 fps.

## video

```bash
make cpp_e2e                                             # defaults
make cpp_e2e ARGS="--engine path/model.engine --videos path/to/videos"
```

`--videos DIR` takes every `*.mp4` in `DIR` and one level down (`DIR/<camera>/*.mp4`; H.264, HEVC, VP9, AV1 or MPEG-4, 8-bit 4:2:0), one worker per clip (`--workers 8`). Each clip is written as HEVC to `--out` (default `DIR_annotated`) as `<its directory>/<clip>_annotated.mp4`, long edge at most `--max-dim 1920`.

RTX 5070 Ti, Cityscapes clips: detect 812 fps, segment 756 fps, sem_seg 794 fps.
`--n-classes` only sizes the colour palette (engines carry no class count); the overlay draws no class names, and kpts engines are drawn as boxes only. `--stage parse|decode|infer|draw|full|bench` runs a prefix of the pipeline, for locating the bottleneck. `--help` lists the rest.

The app is a consumer of the public API (`dfine_seg.hpp`), like `dfine_seg_cam`: each worker owns a slot, hands it the decoded NV12 frame where NVDEC's copy left it (`dfine_seg_infer_async`, no conversion on the app's side), and paints the slot's device results (`dfine_seg_dets`, `dfine_seg_masks`, `dfine_seg_sem`) onto the output frame. `--resize u8` (the default, as in the core) rounds the resize to the engine input to uint8, like training; `--resize float` keeps the bilinear result, bit-exact with `TRTModel.gpu_run` and with the input this app built itself before it used the API.

## building for another GPU

CUDA architecture is baked in at compile time and a build does **not** run on an older arch (the embedded PTX only JITs forward). By default the build targets the GPU of the machine it runs on (CMake >= 3.24 `native`, else `nvidia-smi`); to build for another one:

```bash
make cpp CUDA_ARCH=87     # Jetson Orin;  89 = Ada,  86 = Ampere,  120 = RTX 50xx
```

On a Jetson (JetPack 7), install `cmake` (`sudo apt install cmake`); the build finds `nvcc` in `/usr/local/cuda` when it is not on the `PATH`, and links JetPack's TensorRT.

Everything else is ordinary ABI matching: the engine itself is GPU- and TensorRT-version specific (build it on the target), and the `.so` must find the same TensorRT major version it was built against.

## TensorRT version

`make cpp` links the TensorRT runtime in the repo's `.venv` (the `[trt]` extra), so it loads the engines `dfine export` builds there. The wheel ships no headers: the first configure downloads that version's from the [NVIDIA/TensorRT](https://github.com/NVIDIA/TensorRT) tag into `cpp/build`. Without a venv runtime (e.g. on a Jetson) it uses the system TensorRT and its headers (`libnvinfer-headers-dev`, part of JetPack).

To build against another TensorRT, or offline, pass `-DTRT_INCLUDE_DIR=<headers>` and/or `-DTRT_LIB_DIR=<runtime>` to `cmake -S cpp -B cpp/build`. CMake caches these paths: delete `cpp/build` when switching TensorRT versions.

## parity

Core results are identical with the Python wrappers on the same frame, verified per task on 38 COCO / Cityscapes frames at conf 0.05 (`tests/parity.py`, `tests/README.md`). With `DFINE_SEG_RESIZE_FLOAT`, against `TRTModel.gpu_run`: detect, segment and kpts boxes, scores, labels and keypoints bit-identical (3871 / 3642 / 2961 detections), `dfine_seg_upsample_masks` 0 differing pixels vs `TRTModel.process_masks` + `cleanup_masks`, sem_seg label map 100 % agreement - for RGB and BGR inputs, host or device. With `DFINE_SEG_RESIZE_U8` the engine input is bit-identical to torch's bilinear resize rounded to uint8; against OpenCV's resize (`__call__`) 9 % of input values differ by one level, never more. `dfine_seg_crop_masks` equals the same region of `dfine_seg_upsample_masks` pixel for pixel (0 of 3642 masks differ, plus 2619 synthetic boxes crossing the image border). YUYV input equals RGB input after the same conversion, bit for bit (`dfine_seg_cam --format`). Tiled results matched Python's `Tiler` exactly across all four tasks without resizing; resized tiles can differ because the Python wrapper uses OpenCV for resizing. The video app with `--resize float` writes byte-identical `--dump` / `--dump-input` / `--dump-map` output to its pre-API version, except that boxes of clips it downscales can differ in the last printed digit (boxes are now scaled from source pixels).
