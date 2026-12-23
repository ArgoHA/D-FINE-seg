"""The exported graph samples with gathers instead of GridSample (TensorRT mis-executes the
latter); both paths must compute the same thing."""

import pytest
import torch
import torch.nn.functional as F

from dfine_seg.model.arch.utils import bilinear_gather, deformable_attention_core_func_v2


def test_bilinear_gather_matches_grid_sample():
    torch.manual_seed(0)
    n, c, h, w = 3, 5, 7, 11  # non-square: catches swapped axes
    value = torch.randn(n, c, h, w)
    # beyond [0, 1] on purpose: out-of-image corners must contribute zeros
    locations = torch.rand(n, 13, 4, 2) * 1.4 - 0.2
    locations[0, 0] = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.5 / w, 0.5 / h], [-1.0, 2.0]])

    want = F.grid_sample(
        value, 2 * locations - 1, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    got = bilinear_gather(value.flatten(2), locations, h, w)

    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_bilinear_gather_nan_location_samples_zero():
    """An fp16 engine can produce NaN offsets: that must not become an out-of-range index."""
    locations = torch.full((1, 1, 2, 2), 0.5)
    locations[0, 0, 0, 0] = float("nan")

    got = bilinear_gather(torch.ones(1, 3, 4 * 6), locations, 4, 6)

    torch.testing.assert_close(got[..., 0], torch.zeros(1, 3, 1))
    torch.testing.assert_close(got[..., 1], torch.ones(1, 3, 1))


def test_bilinear_gather_exports_to_valid_onnx():
    """The unit tests above never run the exporter, and a static-shape graph once came out
    invalid (dangling Clip input) while the dynamic one was fine."""
    onnx = pytest.importorskip("onnx")  # the [export] extra
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    class Sampler(torch.nn.Module):
        def forward(self, value, locations):
            return bilinear_gather(value.flatten(2), locations, value.shape[2], value.shape[3])

    torch.manual_seed(0)
    value, locations = torch.randn(2, 4, 7, 11), torch.rand(2, 5, 3, 2) * 1.4 - 0.2
    program = torch.onnx.export(Sampler(), (value, locations), dynamo=True, opset_version=19)
    onnx.checker.check_model(program.model_proto, full_check=True)

    session = ort.InferenceSession(program.model_proto.SerializeToString())
    feeds = dict(zip([i.name for i in session.get_inputs()], (value.numpy(), locations.numpy())))
    want = F.grid_sample(value, 2 * locations - 1, align_corners=False)
    torch.testing.assert_close(
        torch.from_numpy(session.run(None, feeds)[0]), want, atol=1e-5, rtol=1e-5
    )


def test_exported_attention_core_matches_eager(monkeypatch):
    torch.manual_seed(0)
    bs, heads, c, lq = 2, 4, 8, 9
    shapes, points = [[8, 12], [4, 6], [2, 3]], [3, 6, 3]
    value = [torch.randn(bs, heads, c, h * w) for h, w in shapes]
    locations = torch.rand(bs, lq, heads, sum(points), 2) * 1.2 - 0.1
    weights = torch.rand(bs, lq, heads, sum(points)).softmax(-1)

    eager = deformable_attention_core_func_v2(value, shapes, locations, weights, points)
    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
    exported = deformable_attention_core_func_v2(value, shapes, locations, weights, points)

    torch.testing.assert_close(exported, eager, atol=1e-5, rtol=1e-5)


def test_export_with_grid_sample_skips_the_gathers(monkeypatch):
    """The OpenVINO export keeps GridSample; every other export (TensorRT, .onnx) gathers."""
    from dfine_seg.model.arch import utils

    calls = []
    gather = utils.bilinear_gather
    monkeypatch.setattr(utils, "bilinear_gather", lambda *a: calls.append(1) or gather(*a))
    monkeypatch.setattr(torch.onnx, "is_in_onnx_export", lambda: True)
    shapes, points = [[8, 12], [4, 6]], [3, 3]
    value = [torch.randn(1, 2, 4, h * w) for h, w in shapes]
    locations = torch.rand(1, 5, 2, sum(points), 2)
    weights = torch.rand(1, 5, 2, sum(points)).softmax(-1)

    with utils.export_with_grid_sample():
        deformable_attention_core_func_v2(value, shapes, locations, weights, points)
    assert not calls
    deformable_attention_core_func_v2(value, shapes, locations, weights, points)
    assert len(calls) == len(shapes)  # the switch resets after the block


def test_grid_sample_export_matches_eager_in_openvino(tmp_path):
    """The OpenVINO path: the attention core exported with GridSample, run by OpenVINO."""
    ov = pytest.importorskip("openvino")
    pytest.importorskip("onnxscript")
    from dfine_seg.model.arch.utils import export_with_grid_sample

    shapes, points = [[8, 12], [4, 6]], [3, 3]

    class Core(torch.nn.Module):
        def forward(self, v0, v1, locations, weights):
            return deformable_attention_core_func_v2([v0, v1], shapes, locations, weights, points)

    torch.manual_seed(0)
    inputs = (
        *(torch.randn(1, 2, 4, h * w) for h, w in shapes),
        torch.rand(1, 5, 2, sum(points), 2) * 1.2 - 0.1,  # some points fall outside the map
        torch.rand(1, 5, 2, sum(points)).softmax(-1),
    )
    with export_with_grid_sample():
        program = torch.onnx.export(Core(), inputs, dynamo=True, opset_version=19)
    assert "GridSample" in {n.op_type for n in program.model_proto.graph.node}
    program.save(tmp_path / "core.onnx")

    # f32 as in ov_model.py: ARM CPUs default to f16 inference
    compiled = ov.Core().compile_model(
        str(tmp_path / "core.onnx"), "CPU", {"INFERENCE_PRECISION_HINT": "f32"}
    )
    got = compiled([t.numpy() for t in inputs])
    torch.testing.assert_close(torch.from_numpy(got[0]), Core()(*inputs), atol=1e-5, rtol=1e-5)
