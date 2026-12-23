"""Inverted (crossed FDR edges) or zero-area boxes never leave the Python postprocess paths."""

import numpy as np
import pytest
import torch

SIZES = [(64, 64)]
# Only query 2 is a real box. Its top-K position (0) differs from its query index (2), and
# its class is 1, so indexing a per-query mask by top-K position or class picks a wrong box.
SCORES = [0.6, 0.9, 0.95, 0.7, 0.8]
LABELS = [1, 0, 1, 0, 1]
# normalized cxcywh, as raw-output backends get them
RAW_BOXES = [
    [0.5, 0.5, -0.1, 0.2],  # negative width
    [0.5, 0.5, 0.2, -0.1],  # negative height
    [0.5, 0.5, 0.2, 0.2],
    [0.5, 0.5, 0.2, 0.0],  # zero height
    [1.5, 0.5, 0.2, 0.2],  # outside the frame: clipped to zero width
]
# absolute xyxy in input space, as postprocessed graphs (ONNX, TRT, CoreML) return them
GRAPH_BOXES = [
    [35.0, 26.0, 29.0, 38.0],  # x2 < x1
    [26.0, 35.0, 38.0, 29.0],  # y2 < y1
    [25.6, 25.6, 38.4, 38.4],
    [26.0, 32.0, 38.0, 32.0],  # zero height
    [70.0, 26.0, 80.0, 38.0],  # outside the frame: clipped to zero width (keep_ratio clips)
]
VALID_BOX = [25.6, 25.6, 38.4, 38.4]

# Each inference wrapper keeps its own copy of the shared pre/postprocess helpers (users copy
# one file into their app), so helper tests run every copy.
INFER_MODULES = [
    "torch_model",
    "torch_compile_model",
    "onnx_model",
    "ov_model",
    "trt_model",
    "coreml_model",
    "litert_model",
]


def infer_attr(module, name):
    """`name` from dfine_seg.infer.<module>; skipped when that backend is not installed."""
    return getattr(pytest.importorskip(f"dfine_seg.infer.{module}"), name)


def _wrapper(module, cls_name, **attrs):
    cls = getattr(pytest.importorskip(module), cls_name)
    m = cls.__new__(cls)
    m.device, m.n_outputs, m.sem_seg, m.has_masks, m.has_kpts = "cpu", 2, False, False, False
    m.labels_to_use, m.apply_nms, m.nms_iou_thresh = [], True, 0.7
    m.output_names = ["labels", "boxes", "scores"]
    for k, v in attrs.items():
        setattr(m, k, v)
    m.conf_thresh = m._prep_conf(0.5)
    return m


def _raw_logits():
    logits = torch.full((1, len(SCORES), 2), -20.0)  # sigmoid ~0 for the off-label class
    logits[0, range(len(SCORES)), LABELS] = torch.logit(torch.tensor(SCORES))
    return logits


def _graph_outputs():
    labels = np.array([LABELS], dtype=np.int64)
    return labels, np.array([GRAPH_BOXES], np.float32), np.array([SCORES], np.float32)


def _torch_like(module, cls_name):
    m = _wrapper(module, cls_name, keep_ratio=False)
    outputs = {"pred_logits": _raw_logits(), "pred_boxes": torch.tensor([RAW_BOXES])}
    return m._preds_postprocess(outputs, SIZES, SIZES)[0]


def _numpy_raw(module, cls_name):
    m = _wrapper(module, cls_name, keep_ratio=False)
    outputs = [_raw_logits().numpy(), np.array([RAW_BOXES], np.float32)]
    return m._postprocess(outputs, SIZES, SIZES)[0]


def _graph(module, cls_name, as_torch=False):
    m = _wrapper(module, cls_name, keep_ratio=True)
    outputs = _graph_outputs()
    if as_torch:  # TRT hands over torch tensors
        outputs = [torch.from_numpy(o) for o in outputs]
    return m._postprocess(list(outputs), SIZES, SIZES)[0]


CASES = {
    "torch": lambda: _torch_like("dfine_seg.infer.torch_model", "TorchModel"),
    "torch_compile": lambda: _torch_like(
        "dfine_seg.infer.torch_compile_model", "TorchCompileModel"
    ),
    "openvino": lambda: _numpy_raw("dfine_seg.infer.ov_model", "OVModel"),
    "litert": lambda: _numpy_raw("dfine_seg.infer.litert_model", "LiteRTModel"),
    "onnx": lambda: _graph("dfine_seg.infer.onnx_model", "ONNXModel"),
    "coreml": lambda: _graph("dfine_seg.infer.coreml_model", "CoreMLModel"),
    "tensorrt": lambda: _graph("dfine_seg.infer.trt_model", "TRTModel", as_torch=True),
}


@pytest.mark.parametrize("backend", CASES)
def test_wrappers_drop_invalid_boxes(backend):
    out = CASES[backend]()
    assert out["scores"].tolist() == pytest.approx([0.95])
    assert out["labels"].tolist() == [1]
    assert out["boxes"].tolist() == [pytest.approx(VALID_BOX)]


def test_val_postprocess_drops_invalid_boxes_from_map_arrays():
    from dfine_seg.dl.train import Trainer

    outputs = {"pred_logits": _raw_logits(), "pred_boxes": torch.tensor([RAW_BOXES])}
    out = Trainer.preds_postprocess(
        torch.zeros(1, 3, 64, 64),
        outputs,
        torch.tensor([[64.0, 64.0]]),
        num_labels=2,
        keep_ratio=False,
        conf_thresh=0.5,
    )[0]
    assert out["scores"].tolist() == pytest.approx([0.95])
    assert out["labels"].tolist() == [1]
    assert out["boxes"].tolist() == [pytest.approx(VALID_BOX)]
    # the mAP arrays keep both classes of the valid query (the off-label one near 0), only it
    assert out["all_labels"].tolist() == [1, 0]
    assert out["all_boxes"].tolist() == [pytest.approx(VALID_BOX)] * 2
