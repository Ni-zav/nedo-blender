"""Device parity, selection and recovery tests for NeDO inference."""
import numpy as np
import pytest

from nedo_sim.core import LearnedOptimizer, MeshGraph, NedoSolver, SimConfig, build_cloth_model
from nedo_sim.core import gpu, weights
from nedo_sim.core.native_bridge import get_native_backend


def make_solver():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="f")
    model = build_cloth_model(x, np.array([[0, 1, 2]], dtype="i"))
    return NedoSolver(model, LearnedOptimizer(*weights.load_weights()), SimConfig(inference_device="AUTO"))


def test_checkpoint_integrity(monkeypatch):
    old, _ = weights.load_weights()
    for name in ("2026-12-08", "2026-12-28"):
        updated, _ = weights.load_weights(checkpoint=name)
        assert not np.array_equal(old["input_encoder.0.weight"], updated["input_encoder.0.weight"])
    monkeypatch.setitem(weights.BUNDLED_CHECKSUMS, "2026-12-28", "corrupt")
    with pytest.raises(ValueError, match="integrity"):
        weights.load_weights(weights.default_weights_path("2026-12-28"))


@pytest.mark.parametrize("failure", ["init", "nonfinite", "wrong"])
@pytest.mark.parametrize("with_native", [True, False])
def test_fallback_retries_same_iteration_once(monkeypatch, failure, with_native):
    solver = make_solver()
    native = solver._native if with_native else None
    grad = np.arange(9, dtype="f").reshape(3, 3)
    history = solver.network.initial_history(3)
    attempts = []

    class Broken:
        def encode(self, features):
            return np.full_like(grad, np.nan if failure == "nonfinite" else 2), np.zeros((1, 96), "f")

    def create(*args):
        attempts.append(1)
        if failure == "init":
            raise RuntimeError("offline")
        return Broken()

    monkeypatch.setattr(gpu, "create_encoder", create)
    expected = solver._cpu_forward(grad, history, native)
    for _ in range(2):
        actual = solver._forward(grad, history, native)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1].log_scale, expected[1].log_scale)
    assert attempts == [1] and "fell back" in solver.device_warning
    solver.config.inference_device = "CPU"
    monkeypatch.setattr(gpu, "create_encoder", lambda *args: None)
    solver._forward(grad, history, native)
    assert not solver.device_warning


@pytest.mark.parametrize("checkpoint", sorted(weights.BUNDLED_CHECKSUMS))
@pytest.mark.parametrize("device", ["metal", "cpu", "cuda"])
def test_gpu_parity(checkpoint, device):
    native = get_native_backend()
    if device == "metal":
        if native is None or not hasattr(native.lib, "metal_create"):
            pytest.skip("Requires Metal wheel")
    else:
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Requires CUDA")
    # This sequence exposed non-finite values with Metal fast math.
    n = 50000 if device == "metal" else 317
    rng = np.random.default_rng(3)
    graph = MeshGraph.build(rng.integers(n, size=(n * 3, 2), dtype=np.int32), n)
    net = LearnedOptimizer(*weights.load_weights(checkpoint=checkpoint))
    if device == "metal":
        try:
            encoder = gpu.MetalEncoder(net, graph, native)
        except RuntimeError as exc:
            if "No Metal Performance Shaders device" in str(exc):
                pytest.skip(str(exc))
            raise
    else:
        encoder = gpu.TorchEncoder(net, graph, device)
    pins = np.arange(n) % 11 == 0
    hist = net.initial_history(n)
    for _ in range(2):
        grad = rng.normal(size=(n, 3)).astype("f")
        x, raw = net.node_features(grad, hist, pins)
        update, state = net.finish(raw, hist, *encoder.encode(x))
        if native:
            ref, hist = native.network_forward(net, grad, hist, pins, graph)
        else:
            ref, hist = net.forward(grad, hist, pins, graph)
        assert np.isfinite(update).all()
        np.testing.assert_allclose(update, ref, atol=1e-7, rtol=1e-4)
        np.testing.assert_allclose(state.log_scale, hist.log_scale, atol=2e-5)


@pytest.mark.parametrize("native", [True, None])
def test_auto_rechecks_sustained_slowdown(monkeypatch, native):
    solver = make_solver()
    clock = [0.0]
    gpu_duration = [0.001]
    prediction = (np.zeros((3, 3), "f"), solver.network.initial_history(3))

    def cpu(*args):
        clock[0] += 0.003
        return prediction

    def accelerator(*args):
        clock[0] += gpu_duration[0]
        return prediction

    monkeypatch.setattr(gpu, "create_encoder", lambda *args: object())
    monkeypatch.setattr(solver, "_gpu_forward", accelerator)
    monkeypatch.setattr(solver, "_cpu_forward", cpu)
    monkeypatch.setattr("nedo_sim.core.solver.time.perf_counter", lambda: clock[0])
    solver._forward(None, None, native)
    assert solver._encoder is not None
    gpu_duration[0] = 0.01
    for _ in range(8):
        solver._forward(None, None, native)
    assert solver._encoder is None and not solver.device_warning


def test_auto_ignores_cpu_only_torch_without_warning(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if name == "torch" else None)

    solver = make_solver()
    grad = np.arange(9, dtype="f").reshape(3, 3)
    history = solver.network.initial_history(3)

    solver._forward(grad, history, None)
    assert solver._encoder is None and not solver.device_warning

    solver.config.inference_device = "CUDA"
    solver._forward(grad, history, None)
    assert solver._encoder is None and "No CUDA device" in solver.device_warning


@pytest.mark.parametrize("device", ["metal", "cpu", "cuda"])
def test_gpu_per_component_parity(device):
    native = get_native_backend()
    if device == "metal":
        if native is None or not hasattr(native.lib, "metal_create") or not native.supports_component_scaling:
            pytest.skip("Requires Metal wheel with component scaling")
    else:
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Requires CUDA")

    rng = np.random.default_rng(19)
    # Three disconnected components of unequal sizes (including > 128 vertices to span multiple chunks)
    sizes = (150, 290, 73)
    edge_parts = []
    offset = 0
    for sz in sizes:
        chain = np.stack([np.arange(sz - 1, dtype=np.int32), np.arange(1, sz, dtype=np.int32)], axis=-1)
        extra = rng.integers(sz, size=(sz * 2, 2), dtype=np.int32)
        edge_parts.append(np.concatenate([chain, extra], axis=0) + offset)
        offset += sz
    n = offset
    graph = MeshGraph.build(np.concatenate(edge_parts, axis=0), n, split_components=True)
    assert graph.num_components == 3
    net = LearnedOptimizer(*weights.load_weights(checkpoint="2026-12-28"))

    if device == "metal":
        try:
            encoder = gpu.MetalEncoder(net, graph, native)
        except RuntimeError as exc:
            if "No Metal Performance Shaders device" in str(exc):
                pytest.skip(str(exc))
            raise
    else:
        encoder = gpu.TorchEncoder(net, graph, device)

    pins = np.arange(n) % 17 == 0
    hist = net.initial_history(n, components=3)
    for _ in range(2):
        grad = rng.normal(size=(n, 3)).astype("f")
        grad[:sizes[0]] *= 25.0
        grad[sizes[0] + sizes[1]:] *= 0.05
        x, raw = net.node_features(
            grad, hist, pins, component_ids=graph.component_ids, num_components=graph.num_components
        )
        update, state = net.finish(raw, hist, *encoder.encode(x), component_ids=graph.component_ids)
        if native and native.supports_component_scaling:
            ref, hist = native.network_forward(net, grad, hist, pins, graph)
        else:
            ref, hist = net.forward(grad, hist, pins, graph)
        assert np.isfinite(update).all() and state.log_scale.shape == (3, 3)
        np.testing.assert_allclose(update, ref, atol=1e-7, rtol=1e-4)
        np.testing.assert_allclose(state.log_scale, hist.log_scale, atol=2e-5)


def test_auto_select_supports_per_component_history(monkeypatch):
    # Two disconnected triangles -> 2 components
    x = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [5, 0, 0], [6, 0, 0], [5, 1, 0],
    ], dtype="f")
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype="i")
    model = build_cloth_model(x, faces)
    solver = NedoSolver(
        model,
        LearnedOptimizer(*weights.load_weights()),
        SimConfig(inference_device="AUTO", scale_scope="component"),
    )
    assert solver.graph.num_components == 2
    grad = np.arange(18, dtype="f").reshape(6, 3)
    hist = solver.network.initial_history(6, components=2)

    # Verify _select_auto handles (C, 3) log_scale without broadcast errors using exact CPU match
    expected = solver._cpu_forward(grad, hist, solver._native)
    monkeypatch.setattr(gpu, "create_encoder", lambda *args: object())
    monkeypatch.setattr(solver, "_gpu_forward", lambda g, h, n: expected)
    out = solver._forward(grad, hist, solver._native)
    assert out[1].log_scale.shape == (2, 3)
    assert not solver.device_warning
