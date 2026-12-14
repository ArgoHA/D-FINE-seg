"""`dfine trt-int8`: the Q/DQ graph it builds the INT8 engine from (no GPU needed)."""

import numpy as np
import pytest

pytest.importorskip("pandas")  # dl/trt_int8 pulls the training stack
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxconverter_common")


def _conv_graph():
    """image -> conv 3->16 -> relu -> conv 16->32 -> relu -> stride-2 depthwise -> conv 32->16"""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    convs = [  # name, weight shape, attributes
        ("first", (16, 3, 3, 3), dict(pads=[1] * 4)),
        ("mid", (32, 16, 3, 3), dict(pads=[1] * 4)),
        ("dw_s2", (32, 1, 3, 3), dict(pads=[1] * 4, strides=[2, 2], group=32)),
        ("last", (16, 32, 1, 1), {}),
    ]
    nodes, inits, x = [], [], "image"
    for name, shape, attrs in convs:
        w = (rng.standard_normal(shape) / np.sqrt(np.prod(shape[1:]))).astype(np.float32)
        inits.append(numpy_helper.from_array(w, f"{name}_w"))
        nodes.append(helper.make_node("Conv", [x, f"{name}_w"], [name], name=name, **attrs))
        x = name
        if name in ("first", "mid"):
            nodes.append(helper.make_node("Relu", [x], [f"{name}_relu"]))
            x = f"{name}_relu"
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info(x, TensorProto.FLOAT, [1, 16, 16, 16])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)


def test_quantized_graph_tracks_fp32():
    from dfine_seg.dl.export import _fp16_with_fp32_io
    from dfine_seg.dl.trt_int8 import quantize

    rng = np.random.default_rng(1)
    images = [rng.integers(0, 256, (1, 3, 32, 32), dtype=np.uint8) for _ in range(8)]
    fp32 = _conv_graph()
    q, reference = quantize(_conv_graph(), images)

    # INT8 on "mid" and "last" only: "first" reads the image, "dw_s2" trips a TensorRT bug
    producer = {o: n.op_type for n in q.graph.node for o in n.output}
    convs = [n for n in q.graph.node if n.op_type == "Conv"]
    int8 = {n.name for n in convs if producer.get(n.input[0]) == "DequantizeLinear"}
    assert int8 == {"mid", "last"}
    assert not any(i.name in ("mid_w", "last_w") for i in q.graph.initializer)  # int8 weights
    assert len(reference) == 8

    x = rng.integers(0, 256, (1, 3, 32, 32), dtype=np.uint8) / np.float32(255)
    run = lambda m: ort.InferenceSession(  # noqa: E731
        m.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"image": x})[0]
    a, b = run(fp32).ravel(), run(q).ravel()
    assert a @ b / np.linalg.norm(a) / np.linalg.norm(b) > 0.99
    _fp16_with_fp32_io(q)  # the graph TensorRT gets: fp16 elsewhere, strict type check


def test_score_gap_counts_missed_and_relabelled_objects():
    from dfine_seg.dl.trt_int8 import _score_gap

    ref = {
        "labels": np.array([[0, 1, 2]]),
        "boxes": np.array([[[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 60, 60]]], np.float32),
        "scores": np.array([[0.9, 0.8, 0.3]], np.float32),  # the 0.3 one is not checked
    }
    assert _score_gap(ref, ref) == 0
    shifted = {**ref, "scores": ref["scores"] - 0.1}
    assert _score_gap(shifted, ref) == pytest.approx(0.1)
    relabelled = {**ref, "labels": np.array([[0, 2, 2]])}
    assert _score_gap(relabelled, ref) == pytest.approx(0.8 / 2)  # the second box is missed
    moved = {**ref, "boxes": ref["boxes"] + 15}
    assert _score_gap(moved, ref) == pytest.approx((0.9 + 0.8) / 2)
    assert _score_gap(ref, {**ref, "scores": np.array([[0.4, 0.3, 0.2]])}) is None
