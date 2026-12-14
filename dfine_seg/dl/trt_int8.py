"""`dfine trt-int8`: an INT8 TensorRT engine, `model_int8.engine`, next to the fp16 `model.engine`.

TensorRT 11 builds INT8 only from explicit quantization: QuantizeLinear / DequantizeLinear (Q/DQ)
pairs in the ONNX graph (implicit calibration was removed). This script:
  1. runs the fp32 `model.onnx` from `dfine export` on random train images (onnxruntime, CPU) and
     takes the 99.99th percentile of |x| at the input of each convolution as its INT8 range,
  2. quantizes those inputs per tensor and the conv weights per output channel (symmetric INT8),
     saves that graph as `model_int8.onnx` (portable: build it for another GPU, no recalibration)
     and builds `model_int8.engine` from it. Everything else runs in fp16.
Only convolutions are INT8 (backbone, encoder, mask / semantic heads): the transformer decoder
stays fp16. `dfine bench` reports the engine next to the fp16 one ("TensorRT INT8").
On TensorRT 11.5 it keeps fp16 accuracy but runs slower than fp16 (S to L models, RTX 5070 Ti):
TensorRT leaves the quantize steps as separate kernels.
"""

import random
from pathlib import Path
from typing import Dict, List, Optional

import hydra
import numpy as np
import onnx
import torch
from loguru import logger
from omegaconf import DictConfig
from onnx import helper, numpy_helper

from dfine_seg.config.resolve import CONFIG_NAME, config_dir
from dfine_seg.dl.dataset import Loader
from dfine_seg.dl.export import export_to_tensorrt
from dfine_seg.dl.utils import get_latest_experiment_name, train_data_path

PERCENTILE = 99.99  # max |x| clips worse: F1 0.642 vs 0.691 (fp16 0.692), Cityscapes S detect
N_BINS = 2048
CHECK_IMAGES = 32  # check_engine compares the engine with the fp32 graph on these
CHECKED = ("labels", "boxes", "scores", "sem_seg")  # the outputs it compares


def calibration_images(cfg: DictConfig, n: int) -> List[np.ndarray]:
    """n random train images as [1, C, H, W] engine inputs (val preprocessing, no augs), kept
    as uint8 (the fp32 input is k / 255, so this is exact at a quarter of the memory)."""
    loader = Loader(
        root_path=train_data_path(cfg),  # under train.tiling: tiles, as the model sees
        img_size=tuple(cfg.train.img_size),
        batch_size=1,
        num_workers=0,
        cfg=cfg,
    )
    dataset = loader._make_dataset("train", mode="val")
    picked = random.Random(0).sample(range(len(dataset)), min(n, len(dataset)))
    data = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, picked),
        batch_size=None,  # items as the dataset returns them; a skipped image is None
        num_workers=cfg.train.num_workers,
    )
    return [(it[0][None] * 255).round().byte().numpy() for it in data if it is not None]


def _convs_to_quantize(model: onnx.ModelProto) -> List[onnx.NodeProto]:
    """Convs with constant weights, except: the first conv (it reads the image), convs with
    fewer than 16 channels (no faster INT8 kernel) and stride-2 depthwise convs (a few
    downsampling layers): with those in INT8, TensorRT 11.5 picks a kernel in about half the
    builds that makes the engine output garbage (RTX 5070 Ti)."""
    weights = {w.name: w for w in model.graph.initializer}
    graph_inputs = {i.name for i in model.graph.input}
    convs = []
    for node in model.graph.node:
        if node.op_type != "Conv" or node.input[1] not in weights or node.input[0] in graph_inputs:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        out_ch, in_ch_per_group = weights[node.input[1]].dims[:2]
        depthwise = attrs.get("group", 1) > 1
        if out_ch < 16 or (not depthwise and in_ch_per_group < 16):
            continue
        if depthwise and max(attrs.get("strides", [1])) > 1:
            continue
        convs.append(node)
    return convs


def _calibrate(
    model: onnx.ModelProto, tensors: List[str], images: List[np.ndarray]
) -> tuple[Dict[str, float], List[List[np.ndarray]]]:
    """-> ({tensor: the PERCENTILE of |x| over the images}, the CHECKED graph outputs of the
    first CHECK_IMAGES images). Two passes: the max of |x| fixes each histogram's range."""
    import onnxruntime as ort

    probed = onnx.ModelProto()
    probed.CopyFrom(model)
    for t in tensors:
        probed.graph.output.append(helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(probed.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = sess.get_inputs()[0].name
    n_out = len(model.graph.output)
    checked = {i: o.name for i, o in enumerate(model.graph.output) if o.name in CHECKED}

    amax = dict.fromkeys(tensors, 0.0)
    reference = []
    for i, x in enumerate(images):
        outs = sess.run(None, {feed: x / np.float32(255)})
        if i < CHECK_IMAGES:
            reference.append({name: outs[j] for j, name in checked.items()})
        for t, v in zip(tensors, outs[n_out:]):
            amax[t] = max(amax[t], float(np.abs(v).max()))
    hist = {t: np.zeros(N_BINS, np.int64) for t in tensors}
    for x in images:
        for t, v in zip(tensors, sess.run(tensors, {feed: x / np.float32(255)})):
            hist[t] += np.histogram(np.abs(v), N_BINS, (0, amax[t] or 1))[0]
    ranges = {}
    for t in tensors:
        cdf = np.cumsum(hist[t]) / max(hist[t].sum(), 1)
        ranges[t] = (np.searchsorted(cdf, PERCENTILE / 100) + 1) / N_BINS * amax[t]
    return ranges, reference


def quantize(
    model: onnx.ModelProto, images: List[np.ndarray]
) -> tuple[onnx.ModelProto, List[List[np.ndarray]]]:
    """-> (the fp32 graph with INT8 Q/DQ on the chosen convs, fp32 outputs of the first images)."""
    convs = _convs_to_quantize(model)
    acts = sorted({n.input[0] for n in convs})
    logger.info(f"Calibrating {len(acts)} conv inputs on {len(images)} train images (CPU)")
    ranges, reference = _calibrate(model, acts, images)

    weights = {w.name: w for w in model.graph.initializer}
    zero = "int8_zero_point"
    inits = [numpy_helper.from_array(np.zeros((), np.int8), zero)]
    dq_of = {}  # activation -> its DequantizeLinear output, made before the first consumer
    nodes = []
    quantized = {id(n) for n in convs}
    for node in model.graph.node:
        if id(node) in quantized:
            x, w = node.input[0], node.input[1]
            if x not in dq_of:
                k = len(dq_of)
                s, q, dq_of[x] = f"int8_act{k}_scale", f"int8_act{k}", f"int8_act{k}_dq"
                inits.append(numpy_helper.from_array(np.float32(max(ranges[x], 1e-8) / 127), s))
                nodes.append(helper.make_node("QuantizeLinear", [x, s, zero], [q]))
                nodes.append(helper.make_node("DequantizeLinear", [q, s, zero], [dq_of[x]]))
            # per output channel, int8 in the graph
            wf = numpy_helper.to_array(weights[w]).astype(np.float32)
            scale = np.maximum(np.abs(wf).reshape(len(wf), -1).max(1), 1e-8) / 127
            wq = np.round(wf / scale.reshape(-1, *[1] * (wf.ndim - 1))).astype(np.int8)
            name = f"int8_{node.name or len(nodes)}_w"
            inits += [
                numpy_helper.from_array(wq, name),
                numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"),
                numpy_helper.from_array(np.zeros(len(wq), np.int8), f"{name}_zero_point"),
            ]
            nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    [name, f"{name}_scale", f"{name}_zero_point"],
                    [f"{name}_dq"],
                    axis=0,
                )
            )
            node.input[0], node.input[1] = dq_of[x], f"{name}_dq"
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(inits)
    used = {i for n in model.graph.node for i in n.input}
    kept = [w for w in model.graph.initializer if w.name in used]  # drop the fp32 conv weights
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model, reference


def _score_gap(out: Dict[str, np.ndarray], ref: Dict[str, np.ndarray]) -> Optional[float]:
    """Mean over the fp32 graph's confident detections (score >= 0.5) of how far the engine's
    score for the same object (same label, IoU >= 0.5, any query) is from it; a missed object
    counts its whole score. None if the fp32 graph found nothing confident."""
    from torchvision.ops import box_iou

    keep = ref["scores"][0] >= 0.5
    if not keep.any():
        return None
    iou = box_iou(torch.from_numpy(ref["boxes"][0][keep]), torch.from_numpy(out["boxes"][0]))
    same = ref["labels"][0][keep][:, None] == out["labels"][0][None]
    matched = np.where((iou.numpy() >= 0.5) & same, out["scores"][0][None], 0).max(1)
    return float(np.abs(ref["scores"][0][keep] - matched).mean())


def check_engine(engine_path: Path, images: List[np.ndarray], reference, names: List[str]):
    """Compare the engine with the fp32 graph on the first images; raise if it is broken.

    A failing check means TensorRT picked a bad kernel, not a calibration problem. Score gap
    measured on 32 images (Cityscapes S detect / segment, COCO-pose S kpts): fp16 0.002-0.014,
    working INT8 0.016-0.046, builds with a bad kernel (F1 0.633 vs 0.691) 0.104-0.162.
    sem_seg: working INT8 engines change 1-2% of the pixels (no bad build seen)."""
    from dfine_seg.infer.trt_model import TRTModel

    m = TRTModel(str(engine_path), apply_nms=False)
    diffs = []
    for x, ref in zip(images, reference):
        with torch.cuda.stream(m._stream):
            x = torch.from_numpy(x).to(m._input_tensor.device) / 255
            outs = m._predict(x, actual_batch=1)
            out = {n: o.cpu().numpy() for n, o in zip(names, outs) if n in ref}
        if "sem_seg" in ref:
            diffs.append(float((out["sem_seg"] != ref["sem_seg"]).mean()))
        elif (gap := _score_gap(out, ref)) is not None:
            diffs.append(gap)
    if "sem_seg" in names:
        what, limit = "share of pixels that change label", 0.05
    else:
        what, limit = "score gap on confident detections", 0.08
    diff = float(np.mean(diffs)) if diffs else 0.0
    logger.info(f"INT8 engine vs fp32 graph: {diff:.4f} {what} (limit {limit})")
    if diff > limit:
        raise RuntimeError(
            f"{engine_path.name} disagrees with the fp32 graph ({diff:.3f} {what}, limit "
            f"{limit}): TensorRT built it with a bad kernel. Build it again: `dfine trt-int8`."
        )


@hydra.main(version_base=None, config_path=config_dir(), config_name=CONFIG_NAME)
def main(cfg: DictConfig):
    cfg.exp = get_latest_experiment_name(cfg.exp, cfg.train.path_to_save)
    save_dir = Path(cfg.train.path_to_save)
    onnx_path = save_dir / "model.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"{onnx_path} not found: run `dfine export` first")
    model = onnx.load(onnx_path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if not all(d.dim_value for d in dims[2:]):
        raise ValueError(
            f"{onnx_path.name} has a dynamic H/W input; TensorRT needs the static graph: "
            "export with export.dynamic_input=False"
        )
    names = [o.name for o in model.graph.output]

    images = calibration_images(cfg, cfg.export.get("trt_int8_calib_images", 256))
    model, reference = quantize(model, images)
    int8_onnx = save_dir / "model_int8.onnx"
    onnx.save(model, int8_onnx)

    logger.info("Building the INT8 TensorRT engine")
    engine_path = export_to_tensorrt(int8_onnx, half=True, max_batch_size=cfg.export.max_batch_size)
    check_engine(engine_path, images[: len(reference)], reference, names)
    logger.info(f"INT8 engine saved: {engine_path}. Compare it with fp16: `dfine bench`")


if __name__ == "__main__":
    main()
