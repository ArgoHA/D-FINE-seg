# dfine_seg_ros

A ROS 2 node that runs D-FINE-seg TensorRT engines on a V4L2 camera: detection, instance segmentation, semantic segmentation and keypoints, one or several models per node. It is a thin layer over the C++ core ([`cpp/`](../../cpp/README.md)), which does the GPU work.

```
camera (V4L2 YUYV into GPU-mapped pages: no copies)
  -> per model, in order: CUDA graph (YUYV -> RGB -> resize -> TensorRT) -> results in host memory
  -> publisher thread: stamps and publishes, only topics with subscribers
  -> debug thread: JPEG previews at 5 Hz, only while subscribed
```

Publishing has its own thread, so a slow `publish()` never stalls the camera loop.

## Build

You need ROS 2 (tested on Jazzy and Humble), the CUDA toolkit and TensorRT; on a Jetson, JetPack provides both. Clone the repository into a colcon workspace: colcon builds the core (`dfine_seg`), `dfine_seg_msgs` and `dfine_seg_ros`.

```bash
cd ~/ros2_ws/src && git clone https://github.com/ArgoHA/D-FINE-seg
cd ~/ros2_ws && colcon build --packages-up-to dfine_seg_ros --cmake-args -DCMAKE_BUILD_TYPE=Release
```

TensorRT comes from the repo's `.venv` if there is one, else from the system ([details](../../cpp/README.md#tensorrt-version)). Export each engine on the target with `dfine export`: engines are tied to the GPU and the TensorRT version.

The C++ core does not support `train.keep_ratio: True` yet: it stretches each frame to the engine's input size, with no letterbox. Use models trained with `keep_ratio: False` (the default).

## Run

```bash
ros2 launch dfine_seg_ros dfine_seg.launch.py params_file:=/path/to/params.yaml
# one model, no params file:
ros2 run dfine_seg_ros dfine_seg_node --ros-args -p model.engine:=/path/to/model.engine
```

[`config/example.yaml`](config/example.yaml) lists every parameter with its default. Each model's parameters sit under its name:

```yaml
dfine_seg:
  ros__parameters:
    models: [terrain, objects]       # run in this order on each frame
    terrain:
      engine: /models/terrain_sem_seg.engine
    objects:
      engine: /models/coco_segment.engine
      every_n: 2                     # every second frame
      conf: 0.4
    camera_info_file: /config/my_camera.yaml
```

Each model's results are published as soon as it finishes. Two models of the same task need different `ns` values, or their topics collide. If a frame's models take longer than the frame period, the node warns and moves on to the newest frame.

## Topics

The task follows the engine. Topics are named after the Python API's result keys, under the node's name plus the model's `ns`.

| topic | type | when |
|---|---|---|
| `~/<ns>sem_seg` | `sensor_msgs/Image` mono8: class ids on the engine's grid, 255 for classes left out by `classes` | sem_seg engines |
| `~/<ns>sem_seg_probs` | `sensor_msgs/Image` 32FC<C>: softmax, `[h, w, C]` | sem_seg engines exported with `export.sem_seg_probs` |
| `~/<ns>sem_seg/camera_info` | `sensor_msgs/CameraInfo` | calibration rescaled to the sem_seg grid (needs `camera_info_file`) |
| `~/<ns>detections` | [`dfine_seg_msgs/Detections`](../dfine_seg_msgs/msg/Detections.msg) | detect, segment and kpts engines |
| `~/camera_info` | `sensor_msgs/CameraInfo` | calibration at camera resolution (needs `camera_info_file`) |
| `~/image/compressed`, `~/overlay/compressed` | `sensor_msgs/CompressedImage` | JPEG previews at `debug_rate_hz`, while subscribed |

`Detections` holds `boxes`, `labels`, `scores`, `kpts` and `masks`, in camera pixels. Each mask is cropped to its box (`mask_rois[i]` gives its place in the image), a few percent of a full-size mask with the same pixels. Masks over `mask_budget_mb` per frame are dropped with a warning.

Messages are stamped with the frame's start of exposure plus `time_offset_ms`, so all results of one frame share a stamp. That is the driver's timestamp: uvcvideo cameras report the start of exposure, and the node warns if a camera reports something else.

## Performance

Jetson Orin Nano Super, 1920x1200 camera at 30 fps, a 768x480 sem_seg S then a 640x640 COCO detector S: start of exposure to results is 33.5 ms for sem_seg and 44.3 ms for detections, about 18 ms of it the camera's USB transfer. No dropped frames.

## Tools

- `latency_probe`: a topic's stamp -> callback latency and rate (`-p type:=detections` for `Detections`).
- `tools/bench.sh PARAMS [FRAMES] [TOPIC]`: runs the node for a fixed number of frames with a subscriber, and prints both sides' timings.
- `file:=frame.yuyv`: replays one raw YUYV frame instead of the camera; `period_ms:=0.0` runs it flat out. Save a frame with `v4l2-ctl --set-fmt-video=width=1920,height=1200,pixelformat=YUYV --stream-mmap --stream-count=1 --stream-to=frame.yuyv`.
- `dump_dir` (with `file:=`): writes the first frame's tensors. `tools/compare_dump.py` compares two dumps bit for bit, e.g. against `dfine_seg_cam --dump`.

## Notes

- `cuda_sync: spin` gives the lowest latency but keeps a CPU core busy; `block` sleeps.
- `reliable: false` (the default) publishes best effort, depth 5.
- Set Fast DDS transports (`FASTDDS_BUILTIN_TRANSPORTS`) the same way for every ROS process on the machine: a LARGE_DATA participant and a default one discover each other but exchange no data.
- If the camera disappears, the node reopens it every second. A fatal CUDA or engine error exits the process, and the launch file respawns it (`respawn:=false` turns that off: launch would also restart a `bench_frames` run that finished).
