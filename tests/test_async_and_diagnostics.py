#!/usr/bin/env python3
"""Tests for backend/BLAS diagnostics, AVX2/FMA C99 kernels, and Blender async session."""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo_sim.core import (
    LearnedOptimizer,
    MeshGraph,
    NedoSolver,
    SimConfig,
    build_cloth_model,
    load_weights,
)
from nedo_sim.core.energies import vertex_gradient_numpy
from nedo_sim.core.native_bridge import (
    get_active_backend_status,
    get_native_backend,
    get_native_load_error,
    numpy_backend_label,
    numpy_has_blas,
)


def test_diagnostics_and_blas_detection() -> None:
    has_blas = numpy_has_blas()
    assert isinstance(has_blas, bool)
    lbl = numpy_backend_label()
    if has_blas:
        assert lbl == "NumPy (BLAS)", f"Unexpected label: {lbl}"
    else:
        assert lbl == "NumPy (No BLAS — Slow)", f"Unexpected label: {lbl}"

    label_np, is_nat_np, warn_np = get_active_backend_status(use_native=False)
    assert is_nat_np is False
    assert label_np == lbl
    if not has_blas:
        assert "no BLAS" in warn_np

    native = get_native_backend()
    label_auto, is_nat_auto, warn_auto = get_active_backend_status(use_native=True)
    if native is not None:
        assert is_nat_auto is True
        assert label_auto == native.name
        assert warn_auto == ""
        assert get_native_load_error() == ""
    else:
        assert is_nat_auto is False
        assert get_native_load_error() != ""

    print(
        f"[Diag] has_blas={has_blas}, numpy_label='{lbl}', "
        f"auto=('{label_auto}', native={is_nat_auto})"
    )


def test_native_large_vertex_grad_and_gemm() -> None:
    native = get_native_backend()
    if native is None:
        print("[Native] Skipping large AVX2/vertex_grad parity (native not built)")
        return

    if platform.machine().lower() in ("amd64", "x86_64") and platform.system() in ("Windows", "Linux"):
        print(f"[Native] x64 kernel reported: {native.name}")

    rng = np.random.default_rng(77)
    # N > 2048 to exercise parallel nedo_vertex_grad worker and multi-threaded AVX2 GEMM
    n = 3072
    x = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)
    inertial = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)
    current = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)
    mass = rng.uniform(0.01, 0.5, n).astype(np.float32)
    wind = rng.normal(0.0, 0.2, (n, 3)).astype(np.float32)
    bp = rng.normal(0.0, 1.0, (n, 2, 3)).astype(np.float32)
    bd = rng.normal(0.0, 0.01, (n, 2, 3)).astype(np.float32)
    bn = rng.normal(0.0, 1.0, (n, 2, 3)).astype(np.float32)
    bn /= np.maximum(np.linalg.norm(bn, axis=-1, keepdims=True), 1e-6)
    gvec = np.array([0.0, -9.81, 0.0], dtype=np.float32)

    g_np = np.zeros((n, 3), dtype=np.float32)
    g_c = np.zeros((n, 3), dtype=np.float32)
    vertex_gradient_numpy(
        x, inertial, current, mass, 1.0 / 96.0, gvec, wind,
        bp, bd, bn, 0.05, 1500.0, 0.5, 0.01, g_np,
    )
    native.vertex_gradient(
        x, inertial, current, mass, 1.0 / 96.0, gvec, wind,
        bp, bd, bn, 0.05, 1500.0, 0.5, 0.01, g_c,
    )
    err_vg = float(np.max(np.abs(g_np - g_c)))
    rel_vg = err_vg / max(float(np.max(np.abs(g_np))), 1.0)
    assert rel_vg < 1e-5, f"Parallel vertex_grad mismatch: abs={err_vg}, rel={rel_vg}"

    # Multi-depth NN forward parity at N=3072
    weights, cfg = load_weights()
    w2 = dict(weights)
    for suffix in (
        "norm1.weight", "norm1.bias", "projection.weight", "projection.bias",
        "norm2.weight", "norm2.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
    ):
        w2[f"blocks.1.{suffix}"] = weights[f"blocks.0.{suffix}"]
    net2 = LearnedOptimizer(w2, dict(cfg, depth=2))
    edges = np.stack([np.arange(n - 1, dtype=np.int32), np.arange(1, n, dtype=np.int32)], axis=-1)
    graph = MeshGraph.build(edges, n)
    hist = net2.initial_history(n)
    pinned = np.zeros(n, dtype=bool)
    pinned[:10] = True
    grad = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)

    u_np, h_np = net2.forward(grad, hist, pinned, graph)
    u_c, h_c = native.network_forward(net2, grad, hist, pinned, graph)
    err_nn = float(np.max(np.abs(u_np - u_c)))
    assert err_nn < 1e-4, f"Large AVX2/FMA NN parity mismatch: {err_nn}"

    # Solver backend label consistency
    xs = np.linspace(-0.5, 0.5, 8, dtype=np.float32)
    gx, gz = np.meshgrid(xs, xs)
    rest = np.stack([gx.ravel(), np.ones(64, np.float32), gz.ravel()], axis=-1)
    faces = np.array([[0, 1, 8], [1, 9, 8]], dtype=np.int32)
    m = build_cloth_model(rest, faces, filter_rings=1)
    slv_np = NedoSolver(m, net2, SimConfig(use_native=False))
    assert slv_np.backend_name == numpy_backend_label()
    print(f"[Native] Parallel vertex_grad err={err_vg:.2e}, N={n} NN d2 err={err_nn:.2e}")


def test_blender_async_session_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping Blender async session test")
        return

    import nedo_sim
    nedo_sim.register()
    try:
        from nedo_sim.bridge import get_session

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.nedo.create_demo(demo_type="CLOTH_SPHERE")
        ctx = bpy.context
        ctx.scene.nedo_scene.substeps = 3
        ctx.scene.nedo_scene.iterations = 4

        sess = get_session()
        # Synchronous reference run (2 frames)
        sess.initialize(ctx.scene)
        sess.step_frame(ctx)
        sess.step_frame(ctx)
        sync_pos = next(iter(sess.entries.values())).state.positions.copy()

        # Asynchronous run (2 frames)
        sess.reset(ctx.scene, restore_meshes=True)
        sess.initialize(ctx.scene)
        for _ in range(2):
            assert sess.begin_frame_async(ctx)
            deadline = time.perf_counter() + 30.0
            while True:
                status, _ms = sess.poll_frame_async(ctx)
                if status == "FRAME_DONE":
                    break
                assert status in ("RUNNING", "SUBSTEP_DONE"), f"Unexpected status: {status}"
                assert time.perf_counter() < deadline, "Async frame timed out"
                time.sleep(0.002)
        async_pos = next(iter(sess.entries.values())).state.positions.copy()
        diff = float(np.max(np.abs(sync_pos - async_pos)))
        assert diff < 1e-6, f"Async vs sync mismatch: {diff}"

        # Cancellation test
        assert sess.begin_frame_async(ctx)
        sess.cancel_async(wait=True)
        assert not sess.is_async_busy

        # Synchronous and async-recorded PC2 bake sanity
        bake_ctx = sess.begin_bake(ctx, 1, 3, mode="POINT_CACHE")
        assert bake_ctx is not None
        sess.record_baked_frame(ctx, bake_ctx, 1)
        for f in (2, 3):
            ctx.scene.frame_set(f)
            assert sess.begin_frame_async(ctx)
            while True:
                st, _ = sess.poll_frame_async(ctx)
                if st == "FRAME_DONE":
                    break
                time.sleep(0.002)
            sess.record_baked_frame(ctx, bake_ctx, f)
        frames, _secs = sess.finish_bake(ctx, bake_ctx, restore=True)
        assert frames == 3
        print(f"[Blender] Async vs Sync parity OK (diff={diff:.2e}), cancel & PC2 bake OK")
    finally:
        nedo_sim.unregister()


if __name__ == "__main__":
    test_diagnostics_and_blas_detection()
    test_native_large_vertex_grad_and_gemm()
    test_blender_async_session_if_available()
    print("\nALL ASYNC & DIAGNOSTICS TESTS PASSED!")
