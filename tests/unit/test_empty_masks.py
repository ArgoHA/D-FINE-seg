"""A segment result keeps its `masks` key when nothing is detected: [0, H, W], not missing."""

import numpy as np
import pytest
import torch

from tests.unit.test_inverted_boxes import (
    GRAPH_BOXES,
    LABELS,
    RAW_BOXES,
    SCORES,
    SIZES,
    _raw_logits,
    _wrapper,
)

MASKS = np.zeros((1, len(SCORES), 16, 16), np.float32)  # [B, Q, Hm, Wm]


def _segment_wrapper(module, cls_name, output_names, binarize=True, keep_ratio=False):
    m = _wrapper(module, cls_name, keep_ratio=keep_ratio, has_masks=True)
    m.output_names, m.binarize_masks, m.mask_threshold = output_names, binarize, 0.5
    m.conf_thresh = m._prep_conf(0.99)  # above every score: nothing is kept
    return m


def _torch_like(module, cls_name, binarize=True):
    m = _segment_wrapper(module, cls_name, ["labels", "boxes", "scores"], binarize)
    outputs = {
        "pred_logits": _raw_logits(),
        "pred_boxes": torch.tensor([RAW_BOXES]),
        "pred_masks": torch.from_numpy(MASKS),
    }
    return m._preds_postprocess(outputs, SIZES, SIZES)[0]


def _numpy_raw(module, cls_name):
    m = _segment_wrapper(module, cls_name, ["logits", "boxes", "masks"])
    outputs = [_raw_logits().numpy(), np.array([RAW_BOXES], np.float32), MASKS]
    return m._postprocess(outputs, SIZES, SIZES)[0]


def _graph(module, cls_name, as_torch=False):
    m = _segment_wrapper(module, cls_name, ["labels", "boxes", "scores", "masks"], keep_ratio=True)
    outputs = [
        np.array([LABELS], np.int64),
        np.array([GRAPH_BOXES], np.float32),
        np.array([SCORES], np.float32),
        MASKS,
    ]
    if as_torch:  # TRT hands over torch tensors
        outputs = [torch.from_numpy(o) for o in outputs]
    return m._postprocess(outputs, SIZES, SIZES)[0]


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
def test_segment_without_detections_has_empty_masks(backend):
    out = CASES[backend]()
    assert len(out["labels"]) == 0
    assert out["masks"].shape == (0, *SIZES[0])
    assert out["masks"].dtype == torch.uint8


def test_empty_masks_are_float_without_binarize():
    out = _torch_like("dfine_seg.infer.torch_model", "TorchModel", binarize=False)
    assert out["masks"].shape == (0, *SIZES[0])
    assert out["masks"].dtype == torch.float32
