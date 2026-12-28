"""`dfine_seg.export()`: config-free export from a checkpoint, the path `dfine export` maps onto."""

from pathlib import Path

import pytest
import torch

from tests.unit.test_ckpt_inspect import fake_sd

pytest.importorskip("pandas")  # dl/export pulls the training stack


def test_top_level_name_is_the_export_function():
    import dfine_seg
    from dfine_seg.dl.export import export

    assert dfine_seg.export is export


def test_unknown_format_is_refused(tmp_path):
    from dfine_seg import export

    with pytest.raises(ValueError, match="unknown export format"):
        export(tmp_path / "missing.pt", ["onnx", "tflite"])


def test_task_mismatch_is_refused(tmp_path):
    from dfine_seg import export

    p = tmp_path / "sem.pt"
    torch.save(fake_sd(task="sem_seg", num_classes=19), p)
    with pytest.raises(ValueError, match="sem_seg checkpoint, not detect"):
        export(p, task="detect")


def _n_spec(sd, **overrides):
    from dfine_seg.api.ckpt import describe

    return {**describe(sd), "img_size": (320, 320), **overrides}


def test_detect_from_segment_weights_leaves_the_mask_head_behind():
    from dfine_seg.dl.export import prepare_model
    from dfine_seg.model.dfine import build_model

    sd = build_model("n", 3, enable_mask_head=True, device="cpu", task="segment").state_dict()
    model = prepare_model(_n_spec(sd, task="detect"), sd, "cpu")
    assert not any(k.startswith("decoder.mask") for k in model.state_dict())


def test_weights_missing_from_the_checkpoint_are_refused():
    from dfine_seg.dl.export import prepare_model
    from dfine_seg.model.dfine import build_model

    sd = build_model("n", 3, enable_mask_head=False, device="cpu").state_dict()
    spec = _n_spec(sd)
    del sd["decoder.enc_bbox_head.layers.0.weight"]
    with pytest.raises(ValueError, match="does not match"):
        prepare_model(spec, sd, "cpu")


def test_img_size_precedence(tmp_path):
    """explicit argument -> checkpoint meta -> sidecar config.yaml -> 640."""
    from dfine_seg.dl.export import _resolve
    from dfine_seg.model.utils import save_checkpoint

    p = tmp_path / "model.pt"
    torch.save(fake_sd(), p)
    assert _resolve(p, None, None)[1]["img_size"] == (640, 640)
    (tmp_path / "config.yaml").write_text("train:\n  img_size: [480, 800]\n")
    assert _resolve(p, None, None)[1]["img_size"] == (480, 800)
    save_checkpoint(p, fake_sd(), {"img_size": [320, 384]})
    assert _resolve(p, None, None)[1]["img_size"] == (320, 384)
    assert _resolve(p, None, (256, 512))[1]["img_size"] == (256, 512)
    assert _resolve(p, None, 416)[1]["img_size"] == (416, 416)


def _config(tmp_path, *overrides):
    from hydra import compose, initialize_config_dir

    from dfine_seg.config.resolve import DEFAULT_CONFIG

    run = tmp_path / "run"
    run.mkdir()
    with initialize_config_dir(config_dir=str(DEFAULT_CONFIG.parent), version_base=None):
        cfg = compose(
            config_name=DEFAULT_CONFIG.stem,
            overrides=[f"train.root={tmp_path}", f"train.path_to_save={run}", *overrides],
        )
    return cfg, run


def test_config_maps_onto_export(tmp_path, monkeypatch):
    """`dfine export` is export() with the config's values, writing run/model.*."""
    from dfine_seg.dl import export as mod

    cfg, run = _config(tmp_path, "export.formats=null", "export.max_batch_size=4")
    torch.save(fake_sd(num_classes=len(cfg.train.label_to_name)), run / "model.pt")
    calls = {}
    monkeypatch.setattr(mod, "export", lambda ckpt, formats, **kw: calls.update(kw, ckpt=ckpt))
    mod.run_from_config(cfg)

    assert calls["ckpt"] == run / "model.pt"
    assert (Path(calls["output_dir"]), calls["name"]) == (run, "model")
    assert calls["max_batch_size"] == 4 and calls["half"] is True and calls["parity"] is True
    assert list(calls["img_size"]) == list(cfg.train.img_size) and calls["task"] == "detect"


def test_config_without_cuda_exports_on_cpu_and_skips_tensorrt(tmp_path, monkeypatch):
    """The CUDA defaults still export on a CPU-only machine; TensorRT alone cannot."""
    from dfine_seg.dl import export as mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = {}
    monkeypatch.setattr(mod, "export", lambda ckpt, formats, **kw: calls.update(kw, f=formats))
    cfg, run = _config(tmp_path, "train.device=cuda", "export.formats=null")
    torch.save(fake_sd(num_classes=len(cfg.train.label_to_name)), run / "model.pt")
    mod.run_from_config(cfg)
    assert calls["device"] == "cpu" and calls["f"] == ["onnx", "openvino", "coreml"]

    (tmp_path / "trt").mkdir()
    cfg, run = _config(tmp_path / "trt", "export.formats=[tensorrt]")
    torch.save(fake_sd(num_classes=len(cfg.train.label_to_name)), run / "model.pt")
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        mod.run_from_config(cfg)


def test_trained_run_must_match_its_config(tmp_path):
    """Export builds what the weights are; a config edited after training would make bench and
    infer read the wrong class names, so the mismatch is refused."""
    from dfine_seg.dl.export import run_from_config

    cfg, run = _config(tmp_path)
    torch.save(fake_sd(num_classes=len(cfg.train.label_to_name) + 1), run / "model.pt")
    with pytest.raises(ValueError, match="Export with the config model.pt was trained with"):
        run_from_config(cfg)


def _topk_graph(op: str = "Sigmoid"):
    """x [1, 8] -> op -> TopK(3) -> graph outputs scores (fp32) and idx (int64)."""
    from onnx import TensorProto, helper

    k = helper.make_tensor("k", TensorProto.INT64, [1], [3])
    nodes = [
        helper.make_node(op, ["x"], ["s"], domain="" if op == "Sigmoid" else "bogus"),
        helper.make_node("TopK", ["s", "k"], ["scores", "idx"]),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [1, 3]),
        ],
        [k],
    )
    opsets = [helper.make_opsetid("", 19), helper.make_opsetid("bogus", 1)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=10)  # onnxruntime 1.21 max


def test_fp16_conversion_keeps_fp32_outputs():
    """keep_io_types alone leaves a TopK graph output (scores) in fp16, which a client reading
    fp32 (the C++ core) turns into garbage scores."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxconverter_common")
    import numpy as np

    from dfine_seg.dl.export import _fp16_with_fp32_io

    fp16 = _fp16_with_fp32_io(_topk_graph())
    assert [o.type.tensor_type.elem_type for o in fp16.graph.output] == [
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.INT64,
    ]
    x = np.random.default_rng(0).standard_normal((1, 8)).astype(np.float32)
    sess = ort.InferenceSession(fp16.SerializeToString(), providers=["CPUExecutionProvider"])
    scores, idx = sess.run(None, {"x": x})
    want = 1 / (1 + np.exp(-x[0]))
    assert scores.dtype == np.float32 and idx[0].tolist() == np.argsort(-want)[:3].tolist()
    np.testing.assert_allclose(scores[0], want[idx[0]], atol=1e-3)


@pytest.mark.parametrize("fill", [None, 2.5])
def test_fp16_conversion_constant_of_shape(fill):
    """A ConstantOfShape with no `value` (fp32 zeros) stays in a dynamic-batch kpts graph; the
    converter typed its output fp16 and the strict type check failed."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxconverter_common")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from dfine_seg.dl.export import _fp16_with_fp32_io

    value = {} if fill is None else {"value": numpy_helper.from_array(np.array([fill], np.float32))}
    # named nodes: the converter derives its Cast names from them
    nodes = [
        helper.make_node("Shape", ["x"], ["s"], name="shape"),
        helper.make_node("ConstantOfShape", ["s"], ["c"], name="fill", **value),
        helper.make_node("Add", ["x", "c"], ["y"], name="add"),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=10)
    fp16 = _fp16_with_fp32_io(model)
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    sess = ort.InferenceSession(fp16.SerializeToString(), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(sess.run(None, {"x": x})[0], x + (fill or 0.0))


def test_fp16_conversion_keeps_clamp_bounds():
    """The converter's default max_finite_val (1e4) rewrote the decoder's clamp(+-65504) to
    +-1e4, which clipped the N kpts decoder (activations ~19k) and broke its fp16 engine."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxconverter_common")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from dfine_seg.dl.export import _fp16_with_fp32_io

    bounds = [
        numpy_helper.from_array(np.array(v, np.float32), name)
        for name, v in (("lo", -65504.0), ("hi", 65504.0))
    ]
    graph = helper.make_graph(
        [helper.make_node("Clip", ["x", "lo", "hi"], ["y"], name="clamp")],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=bounds,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=10)
    fp16 = _fp16_with_fp32_io(model)
    got = {i.name: numpy_helper.to_array(i).item() for i in fp16.graph.initializer}
    assert got == {"lo": -65504.0, "hi": 65504.0}


@pytest.mark.gpu
@pytest.mark.parametrize("half", [False, True])
def test_tensorrt_parse_failure_raises(tmp_path, half):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("tensorrt")
    from dfine_seg.dl.export import export_to_tensorrt

    bad = tmp_path / "bad.onnx"
    onnx.save(_topk_graph("NotAnOp"), bad)  # valid ONNX, op unknown to TensorRT
    with pytest.raises(RuntimeError, match="TensorRT could not parse"):
        export_to_tensorrt(bad, half=half, max_batch_size=1)


def _relu_onnx(path: Path, shape) -> Path:
    """[N, 3, H, W] -> Relu, saved; a str in `shape` is a dynamic axis."""
    from onnx import TensorProto, helper, save

    io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("x", "y")]
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", io[:1], io[1:])
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]), path)
    return path


@pytest.mark.parametrize(
    "shape, kwargs, match",
    [
        ([1, 3, 32, 32], {"formats": ["onnx"]}, "only builds a TensorRT engine"),
        ([1, 3, 32, 32], {"parity": True}, r"\['parity'\] apply to \.pt checkpoints"),
        ([1, 3, 32, 32], {"img_size": 640}, r"\['img_size'\] apply to \.pt checkpoints"),
        ([1, 3, 32, 32], {"output_dir": "out"}, r"\['output_dir'\] apply to \.pt checkpoints"),
        ([1, 3, "h", "w"], {}, "dynamic input size"),
        (["b", 3, 32, 32], {}, "dynamic batch axis"),
        ([1, 3, 32, 32], {"max_batch_size": 4}, "static batch of 1"),
    ],
)
def test_onnx_input_only_builds_a_matching_engine(tmp_path, shape, kwargs, match):
    """An exported .onnx skips torch: anything that needs the checkpoint, or that the graph's
    fixed shapes contradict, is refused before TensorRT is touched."""
    pytest.importorskip("onnx")
    from dfine_seg import export

    kwargs = {"formats": "tensorrt", **kwargs}
    with pytest.raises(ValueError, match=match):
        export(_relu_onnx(tmp_path / "m.onnx", shape), **kwargs)


@pytest.mark.gpu
def test_engine_from_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("tensorrt")
    from dfine_seg import export

    onnx_path = _relu_onnx(tmp_path / "m.onnx", [1, 3, 32, 32])
    paths = export(onnx_path, "tensorrt")
    assert paths == {"tensorrt": tmp_path / "m.engine"}
    assert paths["tensorrt"].stat().st_size > 0


@pytest.mark.slow
def test_export_needs_only_the_checkpoint(tmp_path):
    """No config and no run dir: the input size comes from the checkpoint's own meta. OpenVINO's
    raw-head intermediate must not be left behind as <name>.onnx."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    pytest.importorskip("openvino")
    from dfine_seg import export
    from dfine_seg.model.dfine import build_model
    from dfine_seg.model.utils import save_checkpoint

    sd = build_model("n", 3, enable_mask_head=False, device="cpu").state_dict()
    save_checkpoint(tmp_path / "w.pt", sd, {"img_size": [320, 384]})
    out = tmp_path / "out"
    paths = export(tmp_path / "w.pt", ["openvino"], device="cpu", output_dir=out, name="w.v2")

    assert paths == {"openvino": out / "w.v2.xml"}
    assert sorted(p.name for p in out.iterdir()) == ["w.v2.bin", "w.v2.xml"]

    paths = export(tmp_path / "w.pt", "onnx", device="cpu")
    assert paths == {"onnx": tmp_path / "w.onnx"}
    sess = ort.InferenceSession(str(paths["onnx"]), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].shape == [1, 3, 320, 384]
    assert [o.name for o in sess.get_outputs()] == ["labels", "boxes", "scores"]


@pytest.mark.slow
def test_openvino_ir_samples_with_grid_sample(tmp_path):
    """OpenVINO keeps GridSample (faster there); the standalone ONNX graph keeps the gathers
    that TensorRT needs. Numerics: test_grid_sample_export_matches_eager_in_openvino."""
    ov = pytest.importorskip("openvino")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from dfine_seg import export
    from dfine_seg.model.dfine import build_model
    from dfine_seg.model.utils import save_checkpoint

    sd = build_model("n", 3, enable_mask_head=False, device="cpu").state_dict()
    save_checkpoint(tmp_path / "w.pt", sd, {"img_size": [320, 384]})
    paths = export(tmp_path / "w.pt", ["openvino", "onnx"], device="cpu", parity=False)

    ir_ops = {op.get_type_name() for op in ov.Core().read_model(paths["openvino"]).get_ops()}
    assert "GridSample" in ir_ops and "GatherND" not in ir_ops
    onnx_ops = {n.op_type for n in onnx.load(paths["onnx"]).graph.node}
    assert "GridSample" not in onnx_ops and "GatherND" in onnx_ops


def test_onnx_keeps_the_zero_pad_in_front_of_maxpool(tmp_path):
    """onnxsim and ONNX Runtime (Pad_Fusion) fold Pad(0) into MaxPool, whose own padding is -inf: the
    stem's border then differs from torch wherever its input is negative."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from dfine_seg.dl.export import export_to_onnx
    from dfine_seg.model.arch.hgnetv2 import StemBlock

    torch.manual_seed(0)
    stem = StemBlock(3, 8, 8, use_lab=True).eval()
    torch.nn.init.constant_(stem.stem1.lab.bias, -1.0)
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        path = export_to_onnx(stem, tmp_path / "stem.pt", x, 1, False, False, "input", ["out"])
        ref = stem(x)
    sess = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"], disabled_optimizers=["Pad_Fusion"]
    )
    out = torch.from_numpy(sess.run(None, {"input": x.numpy()})[0])
    assert (out - ref).abs().max() < 1e-4
