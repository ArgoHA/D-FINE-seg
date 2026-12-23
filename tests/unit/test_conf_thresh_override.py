"""Pin the per-call conf_thresh override of every inference wrapper's postprocess."""

import numpy as np
import pytest
import torch

from tests.unit.test_inverted_boxes import _wrapper

SCORES = [0.9, 0.6, 0.3, 0.7]
LABELS = [0, 1, 0, 1]
SIZES = [(64, 64)]


def _logits():
    logits = torch.full((1, 4, 2), -20.0)  # sigmoid ~0 for the off-label class
    logits[0, range(4), LABELS] = torch.logit(torch.tensor(SCORES))
    return logits


RAW_BOXES = torch.tensor([[[0.1 + i * 0.2, 0.5, 0.05, 0.05] for i in range(4)]])  # norm cxcywh
GRAPH_BOXES = np.array([[[i * 10, 0, i * 10 + 5, 5] for i in range(4)]], dtype=np.float32)


def _model(module, cls_name, conf_thresh):
    m = _wrapper(f"dfine_seg.infer.{module}", cls_name, keep_ratio=False, apply_nms=False)
    m.conf_thresh = m._prep_conf(conf_thresh)
    return m


def _torch_like(module, cls_name):
    def build(conf_thresh):
        m = _model(module, cls_name, conf_thresh)
        outputs = {"pred_logits": _logits(), "pred_boxes": RAW_BOXES}
        return lambda **kw: m._preds_postprocess(outputs, SIZES, SIZES, **kw)[0]["scores"]

    return build


def _raw(module, cls_name):  # OpenVINO / LiteRT: raw head outputs as numpy
    def build(conf_thresh):
        m = _model(module, cls_name, conf_thresh)
        outputs = [_logits().numpy(), RAW_BOXES.numpy()]
        return lambda **kw: m._postprocess(outputs, SIZES, SIZES, **kw)[0]["scores"]

    return build


def _graph(module, cls_name, as_torch=False):  # fused postprocess: labels, boxes, scores
    def build(conf_thresh):
        m = _model(module, cls_name, conf_thresh)
        outputs = [np.array([LABELS]), GRAPH_BOXES, np.array([SCORES], dtype=np.float32)]
        if as_torch:  # TRT hands over torch tensors
            outputs = [torch.from_numpy(o) for o in outputs]
        return lambda **kw: m._postprocess(outputs, SIZES, SIZES, **kw)[0]["scores"]

    return build


BUILDERS = {
    "torch": _torch_like("torch_model", "TorchModel"),
    "torch_compile": _torch_like("torch_compile_model", "TorchCompileModel"),
    "openvino": _raw("ov_model", "OVModel"),
    "litert": _raw("litert_model", "LiteRTModel"),
    "onnx": _graph("onnx_model", "ONNXModel"),
    "coreml": _graph("coreml_model", "CoreMLModel"),
    "tensorrt": _graph("trt_model", "TRTModel", as_torch=True),
}


@pytest.mark.parametrize("backend", BUILDERS)
@pytest.mark.parametrize("init", [0.5, [0.5, 0.5]])
def test_call_threshold_overrides_init(backend, init):
    run = BUILDERS[backend](init)
    assert sorted(run().tolist()) == pytest.approx([0.6, 0.7, 0.9])
    assert sorted(run(conf_thresh=0.2).tolist()) == pytest.approx(sorted(SCORES))
    assert sorted(run(conf_thresh=torch.tensor(0.65)).tolist()) == pytest.approx([0.7, 0.9])
    # per-class: class 0 at 0.95 drops 0.9 and 0.3; class 1 at 0.65 keeps only 0.7
    assert run(conf_thresh=[0.95, 0.65]).tolist() == pytest.approx([0.7])
    assert sorted(run().tolist()) == pytest.approx([0.6, 0.7, 0.9])  # override did not persist
