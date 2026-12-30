#!/usr/bin/env python3
"""Tests for backend/BLAS diagnostics, AVX2/FMA C99 kernels, and Blender async session."""
from __future__ import annotations

import platform
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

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


def test_native_loader_recovers_after_unavailable_wheel() -> None:
    from types import SimpleNamespace

    from nedo_sim.core import native_bridge

    name = "_nedo_blender_native"
    working = SimpleNamespace(
        **{kernel: lambda: None for kernel in native_bridge.NativeBackend._REQUIRED_KERNELS},
    )
    working.nedo_backend_info = lambda: "Native test backend"
    partial = SimpleNamespace(nedo_backend_info=working.nedo_backend_info)
    broken = SimpleNamespace(**vars(working))
    def fail_startup():
        raise RuntimeError("startup failed")

    broken.nedo_backend_info = fail_startup
    for unavailable, expected in (
        (None, "unavailable"), (partial, "incompatible"), (broken, "startup failed"),
    ):
        with (
            patch.dict(sys.modules, {name: unavailable}),
            patch.multiple(native_bridge, _CACHED_BACKEND=None, _RETRY_LOAD_AT=0.0, _LAST_LOAD_ERROR=""),
            patch.object(native_bridge, "monotonic", return_value=0.0) as clock,
        ):
            assert native_bridge.get_native_backend() is None
            assert expected in native_bridge.get_native_load_error()
            sys.modules[name] = working
            assert native_bridge.get_native_backend() is None
            clock.return_value = 6.0
            backend = native_bridge.get_native_backend()
            assert backend is not None and backend.name == "Native test backend"
            assert native_bridge.get_native_load_error() == ""
            assert native_bridge.get_native_backend() is backend
    print("[Diag] Missing and incompatible accelerator modules fall back and retry")


def test_native_loader_handles_initial_allocation_failure() -> None:
    from nedo_sim.core import native_bridge

    native = get_native_backend()
    if native is None:
        return
    with (
        patch.multiple(native_bridge, _CACHED_BACKEND=None, _RETRY_LOAD_AT=0.0, _LAST_LOAD_ERROR=""),
        patch.object(np, "empty", side_effect=MemoryError),
    ):
        label, is_native, _ = get_active_backend_status()
        assert not is_native and label.startswith("NumPy")
        assert "memory" in get_native_load_error().lower()
    print("[Diag] Allocation failure during native startup falls back to NumPy")


def test_native_contact_buffers_survive_allocation_failure() -> None:
    native = get_native_backend()
    if native is None:
        return

    backend = type(native)(native.lib)
    capacity = backend._max_pairs
    names = ("_vt_v_buf", "_vt_f_buf", "_ee_a_buf", "_ee_b_buf")
    old_buffers = [getattr(backend, name) for name in names]
    first_allocation = np.empty(capacity * 2, dtype=np.int32)
    with patch.object(np, "empty", side_effect=[first_allocation, MemoryError]):
        try:
            backend._grow_contact_buffers(capacity * 2)
        except MemoryError:
            pass
        else:
            raise AssertionError("Expected the injected allocation failure")
    assert backend._max_pairs == capacity
    assert all(getattr(backend, name) is original for name, original in zip(names, old_buffers))
    positions = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.04, 0]], dtype=np.float32)
    model = build_cloth_model(positions, np.array([[0, 1, 2]], dtype=np.int32), filter_rings=1)
    backend.detect_self_contacts(model.rest, model.faces, model.edges, model.vt_filter, model.ee_filter, 0.01)
    print("[Native] Contact buffers remain usable after a failed allocation")


def test_native_network_checks_csr_offsets() -> None:
    native = get_native_backend()
    if native is None:
        return

    network = LearnedOptimizer(*load_weights())
    graph = MeshGraph.build(np.array([[0, 1], [1, 2]], dtype=np.int32), 3)
    gradient = np.zeros((3, 3), dtype=np.float32)
    history = network.initial_history(3)
    pinned = np.zeros(3, dtype=bool)
    update, _ = native.network_forward(network, gradient, history, pinned, graph)
    assert np.isfinite(update).all()
    expected_update, expected_history = network.forward(gradient, history, pinned, graph)
    with patch.object(native.lib, "network_forward", side_effect=MemoryError):
        fallback_update, fallback_history = native.network_forward(network, gradient, history, pinned, graph)
    np.testing.assert_array_equal(fallback_update, expected_update)
    np.testing.assert_array_equal(fallback_history.log_scale, expected_history.log_scale)
    graph.row_ptr[1] = graph.row_ptr[-1] + 1
    try:
        native.network_forward(network, gradient, history, pinned, graph)
    except ValueError as exc:
        assert "row offsets" in str(exc)
    else:
        raise AssertionError("Expected the native wrapper to reject unordered graph offsets")
    print("[Native] Network wrapper rejects invalid CSR offsets and falls back on allocation failure")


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


def test_blender_baked_tearing_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping baked tearing test")
        return

    import nedo_sim
    nedo_sim.register()
    try:
        with tempfile.TemporaryDirectory() as cache_dir:
            for mode in ("POINT_CACHE", "SHAPE_KEYS"):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                ctx = bpy.context
                scene = ctx.scene
                settings = scene.nedo_scene
                settings.bake_start = 10
                settings.bake_end = 13
                settings.bake_mode = mode
                settings.cache_dir = cache_dir
                settings.substeps = 1
                settings.iterations = 1

                verts = [
                    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                    (4, 0, 0), (5, 0, 0), (4, 1, 0),
                    (8, 0, 0), (9, 0, 0), (8, 1, 0),
                ]
                mesh = bpy.data.meshes.new("Cloth")
                mesh.from_pydata(verts, [], [(0, 1, 2, 3), (4, 5, 6), (7, 8, 9)])
                cloth = bpy.data.objects.new("Cloth", mesh)
                scene.collection.objects.link(cloth)
                pins = cloth.vertex_groups.new(name="Pins")
                pins.add(list(range(len(verts))), 1.0, "REPLACE")
                cloth.nedo_obj.role = "CLOTH"
                cloth.nedo_obj.pin_group = pins.name
                cloth.nedo_obj.enable_tearing = True
                cloth.nedo_obj.tear_threshold = 1.5

                target = bpy.data.objects.new("Pin target", mesh.copy())
                scene.collection.objects.link(target)
                cloth.nedo_obj.pin_target_object = target
                target.shape_key_add(name="Basis")
                for vertex, tear_frame in ((1, 11), (5, 12)):
                    key = target.shape_key_add(name=f"Pull {vertex}")
                    key.data[vertex].co.x += 1.0
                    key.value = 0.0
                    key.keyframe_insert("value", frame=tear_frame - 1)
                    key.value = 1.0
                    key.keyframe_insert("value", frame=tear_frame)

                assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                for frame, expected in ((10, 3), (11, 2), (13, 1), (12, 1), (10, 3)):
                    scene.frame_set(frame)
                    evaluated = cloth.evaluated_get(ctx.evaluated_depsgraph_get())
                    assert len(evaluated.data.polygons) == expected, (mode, frame, expected)
                assert len(cloth.data.polygons) == 3

                # A rebake without tearing replaces the old mask.
                cloth.nedo_obj.enable_tearing = False
                assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                scene.frame_set(13)
                assert len(cloth.evaluated_get(ctx.evaluated_depsgraph_get()).data.polygons) == 3

                cloth.nedo_obj.enable_tearing = True
                assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
                scene.frame_set(13)
                assert len(cloth.evaluated_get(ctx.evaluated_depsgraph_get()).data.polygons) == 3
                assert cloth.data.attributes.get("nedo_tear_frame") is None
                print(f"[Blender] {mode} tearing, scrub, rebake, and clear OK")
    finally:
        nedo_sim.unregister()


def test_blender_timeline_workflows_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping timeline workflow tests")
        return

    import nedo_sim
    from nedo_sim.bridge import get_session
    from nedo_sim.operators import _live_timer_callback

    def sample(frame=None):
        if frame is not None:
            bpy.context.scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.objects["Pinned Cloth"].evaluated_get(dg).data
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        return coords.reshape(-1, 3)

    def open_file(path):
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        return bpy.context.scene

    def save_file(path):
        bpy.ops.wm.save_as_mainfile(filepath=str(path))

    nedo_sim.register()
    try:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            session = get_session()
            for backend in ("AUTO", "NUMPY"):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=7, y_subdivisions=7, size=1.2, location=(0, 0, 1))
                cloth = bpy.context.object
                cloth.name = "Pinned Cloth"
                cloth.nedo_obj.role = "CLOTH"
                pins = cloth.vertex_groups.new(name="Pins")
                edge_y = min(vertex.co.y for vertex in cloth.data.vertices)
                pins.add([v.index for v in cloth.data.vertices if v.co.y == edge_y], 1.0, "REPLACE")
                cloth.nedo_obj.pin_group = pins.name
                settings = bpy.context.scene.nedo_scene
                settings.backend = backend
                settings.bake_end = 11
                settings.cache_dir = str(temp)
                rest = sample(1)
                source = temp / f"source-{backend}.blend"
                save_file(source)
                open_file(source)

                # A single press must survive the first async timer tick after load.
                assert bpy.ops.nedo.play_live() == {"FINISHED"}
                deadline = time.monotonic() + 20
                while session.total_steps < 2:
                    assert _live_timer_callback() is not None and time.monotonic() < deadline
                    time.sleep(0.002)
                assert bpy.ops.nedo.play_live() == {"FINISHED"}
                paused = sample()
                assert not np.allclose(paused, rest)
                preview = temp / f"preview-{backend}.blend"
                save_file(preview)
                open_file(preview)
                np.testing.assert_array_equal(sample(), paused)
                assert bpy.ops.nedo.reset_sim() == {"FINISHED"}
                np.testing.assert_array_equal(sample(), rest)

                scene = open_file(source)
                scene.nedo_scene.sync_timeline = True
                sync_source = temp / f"sync-{backend}.blend"
                save_file(sync_source)
                open_file(sync_source)
                assert not np.allclose(sample(2), rest) and session.total_steps == 1
                forward = {frame: sample(frame) for frame in range(3, 11)}
                np.testing.assert_array_equal(sample(9), forward[9])
                assert session.total_steps == 8
                np.testing.assert_array_equal(sample(10), forward[10])
                np.testing.assert_array_equal(sample(1), rest)
                np.testing.assert_array_equal(sample(9), forward[9])

                for mode in ("POINT_CACHE", "SHAPE_KEYS"):
                    scene = open_file(source)
                    scene.nedo_scene.bake_mode = mode
                    assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                    reference = {frame: sample(frame) for frame in range(1, 12)}
                    scene = open_file(source)
                    scene.nedo_scene.bake_mode = mode
                    assert bpy.ops.nedo.step_once() == {"FINISHED"}
                    assert not np.allclose(sample(), rest)
                    assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                    np.testing.assert_array_equal(sample(1), reference[1])
                    np.testing.assert_array_equal(sample(2), reference[2])
                    for path in (preview, sync_source):
                        scene = open_file(path)
                        scene.nedo_scene.bake_mode = mode
                        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                        for frame in (2, 1, 10, 9, 11):
                            np.testing.assert_array_equal(sample(frame), reference[frame])
                    baked = temp / f"baked-{backend}-{mode}.blend"
                    save_file(baked)
                    open_file(baked)
                    for frame in (1, 2):
                        np.testing.assert_array_equal(sample(frame), reference[frame])
                    assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
                    assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
                    for frame in reference:
                        np.testing.assert_array_equal(sample(frame), reference[frame])
                print(f"[Blender] {backend}: first play, saved rest, replay, and both bake formats OK")
    finally:
        nedo_sim.unregister()


def test_blender_timeline_and_bake_recovery_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping timeline and bake recovery tests")
        return

    import nedo_sim
    from nedo_sim.bridge import get_session
    from nedo_sim.bridge.point_cache import read_pc2

    nedo_sim.register()
    try:
        with tempfile.TemporaryDirectory() as temp:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            session = get_session()
            scene.nedo_scene.cache_dir = temp
            scene.nedo_scene.substeps = 1
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
            cloth = ctx.object
            cloth.name = "Test Cloth"
            cloth.nedo_obj.role = "CLOTH"

            def seek(frame, subframe=0.0):
                bpy.context.scene.frame_set(frame, subframe=subframe)
                session.seek_timeline(bpy.context)

            seek(5)
            scene.frame_start = 3
            seek(5)
            assert session.total_steps == 2
            seek(6)
            from_new_start = session.entries[cloth.name].state.positions.copy()
            session.reset(scene)
            seek(6)
            np.testing.assert_array_equal(session.entries[cloth.name].state.positions, from_new_start)

            seek(4)
            step = session.step_frame

            def fail_replay(context):
                if context.scene.frame_current == 6:
                    raise RuntimeError("Test replay failure")
                return step(context)

            with patch.object(session, "step_frame", side_effect=fail_replay):
                np.testing.assert_raises_regex(RuntimeError, "Test replay failure", seek, 6, 0.375)
            assert scene.frame_current == 6 and scene.frame_subframe == 0.375
            seek(6, 0.375)
            np.testing.assert_array_equal(session.entries[cloth.name].state.positions, from_new_start)

            # Edits to a reopened preview become the rest coordinates for the next bake.
            preview = Path(temp) / "preview.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(preview))
            bpy.ops.wm.open_mainfile(filepath=str(preview), load_ui=False)
            ctx = bpy.context
            scene = ctx.scene
            cloth = scene.objects["Test Cloth"]
            cloth.data.vertices[0].co.z += 0.125
            cloth.data.update()
            edited = np.array([v.co[:] for v in cloth.data.vertices], dtype=np.float32)
            assert session.bake_to_point_cache(ctx, 3, 5)[0] == 3
            cache_path = Path(cloth.modifiers["NeDO_Cache"].filepath)
            np.testing.assert_array_equal(read_pc2(cache_path)[1][0], edited)
            saved_cache = cache_path.read_bytes()

            bake_step = session.step_bake_frame

            def fail_bake(context, bake_ctx, frame):
                if frame > bake_ctx.frame_start:
                    raise RuntimeError("Test bake failure")
                return bake_step(context, bake_ctx, frame)

            for mode in ("POINT_CACHE", "SHAPE_KEYS"):
                seek(6, 0.375)
                with patch.object(session, "step_bake_frame", side_effect=fail_bake):
                    np.testing.assert_raises_regex(
                        RuntimeError, "Test bake failure", session.bake_timeline, ctx, 3, 5, mode,
                    )
                assert not session.is_baking
                assert scene.frame_current == 6 and scene.frame_subframe == 0.375
                assert Path(cloth.modifiers["NeDO_Cache"].filepath) == cache_path
                assert cloth.data.shape_keys is None or not any(
                    key.name.startswith("NeDO_F") for key in cloth.data.shape_keys.key_blocks
                )
                assert cache_path.read_bytes() == saved_cache
                assert not list(Path(temp).glob(".nedo-*"))
                seek(4)
                assert cloth.name not in session.entries

            assert session.bake_to_point_cache(ctx, 3, 5)[0] == 3
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(2, 0, 0))
            other = ctx.object
            other.nedo_obj.role = "CLOTH"
            seek(4)
            assert set(session.entries) == {other.name}
            assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
            seek(5)
            assert set(session.entries) == {cloth.name, other.name}
            assert session.total_steps == 2

            bake_ctx = session.begin_bake(ctx, 3, 5, mode="POINT_CACHE")
            assert bake_ctx is not None
            try:
                assert bpy.ops.nedo.clear_bake() == {"CANCELLED"}
            finally:
                session.finish_bake(ctx, bake_ctx, keep_output=False)
            print("[Blender] Timeline replay, edited rest, failed bake cleanup, and Clear Bake recovery OK")
    finally:
        nedo_sim.unregister()


def test_blender_softbody_colliders_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping soft-body collider test")
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    nedo_sim.register()
    try:
        for backend, box, coupled in (("AUTO", False, False), ("AUTO", True, True), ("NUMPY", False, False)):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            scene.nedo_scene.backend = backend
            scene.nedo_scene.enable_self_collision = coupled
            if box:
                bpy.ops.mesh.primitive_cube_add(size=10, location=(0, 0, -5))
            else:
                bpy.ops.mesh.primitive_plane_add(size=10)
            ctx.object.nedo_obj.role = "COLLIDER"

            bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 1.75))
            softbody = ctx.object
            softbody.nedo_obj.role = "SOFTBODY"
            softbody.nedo_obj.tet_resolution = 4
            if coupled:
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, location=(5, 5, 3))
                ctx.object.nedo_obj.role = "CLOTH"

            session = get_session()
            session.initialize(scene)
            entry = session.entries[softbody.name]
            min_height = float("inf")
            for frame in range(1, 29):
                scene.frame_set(frame)
                session.step_frame(ctx)
                height = float(entry.state.positions[:, 1].min())
                assert np.isfinite(height) and height >= -1e-4, (backend, box, coupled, frame, height)
                min_height = min(min_height, height)

            assert min_height <= entry.solver.config.body_contact_radius, "Soft body never reached the collider"
            print(f"[Blender] {entry.solver.backend_name}: soft body held by {'cube' if box else 'plane'}")
    finally:
        nedo_sim.unregister()


def _evaluated_tree(obj, depsgraph):
    from mathutils.bvhtree import BVHTree

    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.data
    mesh.calc_loop_triangles()
    return BVHTree.FromPolygons(
        [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices],
        [tuple(triangle.vertices) for triangle in mesh.loop_triangles],
        all_triangles=True,
    )


def test_blender_cloth_collider_faces_if_available() -> None:
    try:
        import bpy
    except ImportError:
        print("[Blender] bpy not present; skipping cloth collider face test")
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    nedo_sim.register()
    try:
        for backend, asynchronous in (("AUTO", True), ("NUMPY", False)):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            scene.nedo_scene.backend = backend
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0, 0, 0.35))
            sphere = ctx.object
            sphere.nedo_obj.role = "COLLIDER"
            bpy.ops.mesh.primitive_grid_add(
                x_subdivisions=16, y_subdivisions=16, size=1.1, location=(0, 0, 0.85)
            )
            cloth = ctx.object
            cloth.nedo_obj.role = "CLOTH"

            session = get_session()
            assert session.initialize(scene) == 1
            entry = session.entries[cloth.name]
            assert entry.solver.config.enable_joint_body_dat
            assert not entry.solver.config.enable_self_collision
            collider = _evaluated_tree(sphere, ctx.evaluated_depsgraph_get())

            for frame in range(1, 17):
                if asynchronous:
                    assert session.begin_frame_async(ctx)
                    deadline = time.monotonic() + 30
                    while True:
                        status, _ = session.poll_frame_async(ctx)
                        if status == "FRAME_DONE":
                            break
                        assert status in ("RUNNING", "SUBSTEP_DONE"), status
                        assert time.monotonic() < deadline, (backend, frame)
                        time.sleep(0.001)
                else:
                    session.step_frame(ctx)
                ctx.view_layer.update()
                overlaps = _evaluated_tree(cloth, ctx.evaluated_depsgraph_get()).overlap(collider)
                assert not overlaps, (backend, frame, len(overlaps))

            assert entry.state.positions[:, 1].min() < 0.25, "Cloth did not drape around the sphere"
            pairs = entry.state.joint_body_dat.cloth_snapshot.contacts
            assert len(pairs.vertex_ids) == len(pairs.edge_a) == 0
            print(f"[Blender] {backend}: default cloth-collider DAT prevents sphere intersections")
    finally:
        nedo_sim.unregister()


def test_blender_animated_collider_carries_layers_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    nedo_sim.register()
    try:
        for backend in ("AUTO", "NUMPY"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            scene.nedo_scene.backend = backend
            scene.nedo_scene.enable_self_collision = True
            scene.nedo_scene.gravity = 0.0
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, -0.25))
            collider = ctx.object
            collider.nedo_obj.role = "COLLIDER"
            collider.keyframe_insert(data_path="location", frame=1)
            collider.location.z = 0.25
            collider.keyframe_insert(data_path="location", frame=2)

            layers = []
            for z in (0.0, 0.125):
                bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.4, location=(0, 0, z))
                ctx.object.nedo_obj.role = "CLOTH"
                layers.append(ctx.object)

            scene.frame_set(1)
            session = get_session()
            assert session.initialize(scene) == 2
            scene.frame_set(2)
            if backend == "AUTO":
                assert session.begin_frame_async(ctx)
                deadline = time.monotonic() + 30
                while True:
                    status, _ = session.poll_frame_async(ctx)
                    if status == "FRAME_DONE":
                        break
                    assert status in ("RUNNING", "SUBSTEP_DONE"), status
                    assert time.monotonic() < deadline
                    time.sleep(0.001)
            else:
                session.step_frame(ctx)
            depsgraph = ctx.evaluated_depsgraph_get()
            world_z = []
            for layer in layers:
                evaluated = layer.evaluated_get(depsgraph)
                world_z.append([(evaluated.matrix_world @ v.co).z for v in evaluated.data.vertices])
            assert min(world_z[0]) > 0.25, (backend, world_z[0])
            assert min(world_z[1]) > 0.25, (backend, world_z[1])
            assert np.mean(world_z[1]) > np.mean(world_z[0])
            assert not _evaluated_tree(layers[0], depsgraph).overlap(_evaluated_tree(layers[1], depsgraph)), backend
            print(f"[Blender] {backend}: animated collider carries both layers and preserves their order")
    finally:
        nedo_sim.unregister()


def test_blender_joint_body_live_changes_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    def triangles(mesh):
        mesh.calc_loop_triangles()
        return {tuple(sorted(tri.vertices)) for tri in mesh.loop_triangles}

    nedo_sim.register()
    try:
        for backend in ("AUTO", "NUMPY"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            settings = scene.nedo_scene
            settings.backend = backend
            settings.substeps = 1
            settings.iterations = 6

            bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -3))
            collider = ctx.object
            collider.nedo_obj.role = "COLLIDER"
            collider.hide_viewport = True
            mesh = bpy.data.meshes.new("Pinned quad")
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
            cloth = bpy.data.objects.new("Pinned quad", mesh)
            scene.collection.objects.link(cloth)
            cloth.nedo_obj.role = "CLOTH"
            pins = cloth.vertex_groups.new(name="Pins")
            pins.add([0], 1.0, "REPLACE")
            cloth.nedo_obj.pin_group = pins.name
            rest_triangles = triangles(mesh)
            attribute_name = "nedo_collision_diagonal"

            session = get_session()
            assert session.initialize(scene) == 1
            entry = session.entries[cloth.name]
            assert not entry.solver.config.enable_joint_body_dat
            assert not settings.enable_self_collision
            assert mesh.attributes.get(attribute_name) is None

            # Blender chooses the alternate diagonal for this deformed quad.
            mesh.vertices[3].co = (0.8, 0.25, 0)
            mesh.update()
            assert triangles(mesh) != rest_triangles

            cloth.location.z = 0.1
            collider.hide_viewport = False
            ctx.view_layer.update()
            if backend == "AUTO":
                assert session.begin_frame_async(ctx)
                deadline = time.monotonic() + 30
                while True:
                    status, _ = session.poll_frame_async(ctx)
                    if status == "FRAME_DONE":
                        break
                    assert status in ("RUNNING", "SUBSTEP_DONE"), status
                    assert time.monotonic() < deadline
                    time.sleep(0.001)
            else:
                session.step_frame(ctx)
            assert entry.solver.config.enable_joint_body_dat
            np.testing.assert_allclose(entry.state.positions[0], (0.0, 0.1, 0.0), atol=1e-7, rtol=0)
            graph = ctx.evaluated_depsgraph_get()
            evaluated = cloth.evaluated_get(graph)
            assert len(evaluated.data.polygons) == 2
            assert triangles(evaluated.data) == rest_triangles
            assert abs((evaluated.matrix_world @ evaluated.data.vertices[0].co).z - 0.1) < 1e-7

            initial_dat = entry.state.joint_body_dat
            assert initial_dat.snapshot is not None
            settings.query_radius = 0.024
            session.step_frame(ctx)
            radius_dat = entry.state.joint_body_dat
            assert radius_dat is not initial_dat and radius_dat.snapshot is not initial_dat.snapshot
            assert radius_dat.query_radius == settings.query_radius
            settings.dat_gamma = 0.60
            session.step_frame(ctx)
            assert entry.state.joint_body_dat is not radius_dat
            assert entry.state.joint_body_dat.gamma == settings.dat_gamma

            collider.hide_viewport = True
            ctx.view_layer.update()
            session.step_frame(ctx)
            assert cloth.data.attributes.get(attribute_name) is None
            collider.hide_viewport = False
            ctx.view_layer.update()
            session.step_frame(ctx)
            assert cloth.data.attributes.get(attribute_name) is not None
            settings.enable_dat = False
            session.step_frame(ctx)
            assert cloth.data.attributes.get(attribute_name) is None
            print(f"[Blender] {backend}: hard pin, collider visibility, and DAT settings passed")
    finally:
        nedo_sim.unregister()


def test_blender_point_contacts_keep_first_collider_motion_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    nedo_sim.register()
    try:
        for role in ("CLOTH", "SOFTBODY"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            scene = ctx.scene
            scene.nedo_scene.enable_self_collision = True
            bpy.ops.mesh.primitive_plane_add(size=2)
            collider = ctx.object
            collider.nedo_obj.role = "COLLIDER"
            if role == "CLOTH":
                for height in (0.02, 0.04):
                    bpy.ops.mesh.primitive_plane_add(size=0.2, location=(0, 0, height))
                    ctx.object.nedo_obj.role = role
            else:
                bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0, 0, 0.11))
                ctx.object.nedo_obj.role = role
                ctx.object.nedo_obj.tet_resolution = 2

            session = get_session()
            assert session.initialize(scene) == (2 if role == "CLOTH" else 1)
            collider.location.x = 0.10
            ctx.view_layer.update()
            session.step_frame(ctx)
            previous, current, _ = session.colliders.combined_mesh_substep(0, 1)
            np.testing.assert_allclose(current[:, 0] - previous[:, 0], 0.10, rtol=0, atol=1e-7)

            collider.hide_viewport = True
            ctx.view_layer.update()
            session.step_frame(ctx)
            collider.location.x = 0.5
            collider.hide_viewport = False
            ctx.view_layer.update()
            session.step_frame(ctx)
            previous, current, _ = session.colliders.combined_mesh_substep(0, 1)
            np.testing.assert_array_equal(previous, current)
        print("[Blender] Point contacts preserve first-frame motion and discard inactive collider poses")
    finally:
        nedo_sim.unregister()


def test_blender_bakes_preserve_linked_mesh_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    def coords(mesh):
        values = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", values)
        return values

    nedo_sim.register()
    try:
        for mode, publish in (
            ("POINT_CACHE", False), ("POINT_CACHE", True), ("SHAPE_KEYS", False), ("SHAPE_KEYS", True),
        ):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            ctx = bpy.context
            bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -3))
            collider = ctx.object
            collider.nedo_obj.role = "COLLIDER"
            collider.hide_viewport = True
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.5, location=(0, 0, 1))
            cloth = ctx.object
            cloth.nedo_obj.role = "CLOTH"
            source_mesh = cloth.data
            rest = coords(source_mesh)
            linked = bpy.data.objects.new("Linked object", source_mesh)
            ctx.scene.collection.objects.link(linked)
            session = get_session()

            with tempfile.TemporaryDirectory() as temp:
                ctx.scene.nedo_scene.cache_dir = temp
                bake = session.begin_bake(ctx, 1, 3, mode=mode)
                session.step_bake_frame(ctx, bake, 1)
                session.step_bake_frame(ctx, bake, 2)
                assert not np.array_equal(coords(cloth.data), rest)
                collider.hide_viewport = False
                ctx.view_layer.update()
                session.step_bake_frame(ctx, bake, 3)
                if publish:
                    assert session.finish_bake(ctx, bake)[0] == 3
                    assert cloth.data != source_mesh
                else:
                    old_name = cloth.name
                    private_name = cloth.data.name
                    cloth.name = "Renamed cloth"
                    replacement_mesh = bpy.data.meshes.new("Replacement mesh")
                    replacement = bpy.data.objects.new(old_name, replacement_mesh)
                    ctx.scene.collection.objects.link(replacement)
                    session.finish_bake(ctx, bake, keep_output=False)
                    assert replacement.data == replacement_mesh
                    assert bpy.data.meshes.get(private_name) is None
                assert linked.data == source_mesh
                np.testing.assert_array_equal(coords(linked.data), rest)
                assert linked.data.shape_keys is None
                if not publish:
                    assert cloth.data == source_mesh
                    assert cloth.modifiers.get("NeDO_Cache") is None
                elif mode == "POINT_CACHE":
                    assert cloth.modifiers.get("NeDO_Cache") is not None
                else:
                    assert "NeDO_F0003" in cloth.data.shape_keys.key_blocks
        print("[Blender] Point Cache and Shape Keys bakes preserve linked geometry")
    finally:
        nedo_sim.unregister()


def test_blender_preview_preserves_linked_mesh_in_other_scene_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    import nedo_sim
    from nedo_sim.bridge import get_session

    nedo_sim.register()
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ctx = bpy.context
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.5, location=(0, 0, 1))
        cloth = ctx.object
        cloth.nedo_obj.role = "CLOTH"
        original = cloth.data
        rest = [tuple(vertex.co) for vertex in original.vertices]
        other_scene = bpy.data.scenes.new("Other scene")
        linked = bpy.data.objects.new("Linked object", original)
        other_scene.collection.objects.link(linked)

        bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -3))
        collider = ctx.object
        collider.nedo_obj.role = "COLLIDER"
        collider.hide_viewport = True
        session = get_session()
        assert session.initialize(ctx.scene) == 1
        session.step_frame(ctx)
        assert cloth.data != original
        assert [tuple(vertex.co) for vertex in cloth.data.vertices] != rest
        collider.hide_viewport = False
        ctx.view_layer.update()
        session.step_frame(ctx)
        session.reset(ctx.scene)
        assert linked.data == original
        assert [tuple(vertex.co) for vertex in original.vertices] == rest
        assert [tuple(vertex.co) for vertex in cloth.data.vertices] == rest
        print("[Blender] Preview and Reset preserve linked geometry in another scene")
    finally:
        nedo_sim.unregister()


def test_blender_collider_bvh_refreshes_after_diagonal_change_if_available() -> None:
    try:
        import bpy
    except ImportError:
        return

    from nedo_sim.bridge.blender_mesh import ColliderManager, blender_to_nedo

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = bpy.context
    mesh = bpy.data.meshes.new("Nonplanar collider")
    mesh.from_pydata([(-1, -1, 0), (1, -1, 1), (1, 1, 0), (-1, 1, -0.2)], [], [(0, 1, 2, 3)])
    collider = bpy.data.objects.new("Nonplanar collider", mesh)
    ctx.scene.collection.objects.link(collider)
    modifier = collider.modifiers.new("Triangulate", "TRIANGULATE")
    modifier.quad_method = "FIXED"
    manager = ColliderManager()
    manager.begin_frame([collider], ctx.evaluated_depsgraph_get())
    probe = blender_to_nedo(np.array([[0, 0, 0.3]], dtype=np.float32))
    original, _, _ = manager.query(probe, [collider], cull_radius=1.0)

    modifier.quad_method = "FIXED_ALTERNATE"
    depsgraph = ctx.evaluated_depsgraph_get()
    manager.begin_frame([collider], depsgraph)
    updated, _, _ = manager.query(probe, [collider], cull_radius=1.0)
    fresh = ColliderManager()
    fresh.begin_frame([collider], depsgraph)
    expected, _, _ = fresh.query(probe, [collider], cull_radius=1.0)
    assert not np.allclose(original, expected)
    np.testing.assert_allclose(updated, expected, atol=1e-7, rtol=0)

    # Verify NativeColliderBvh matches Blender BVHTree fallback on static & animated collider queries
    native = get_native_backend()
    if native is None or not native.supports_collider_bvh:
        print("[Blender] Point contacts use the changed collider triangles (BVHTree only; native collider BVH unavailable)")
        return

    from nedo_sim.core.native_bridge import NativeColliderBvh

    native_mgr = ColliderManager(use_native=True)
    bvh_mgr = ColliderManager(use_native=False)
    native_mgr.begin_frame([collider], depsgraph)
    bvh_mgr.begin_frame([collider], depsgraph)
    assert isinstance(native_mgr._frame_data[0][6], NativeColliderBvh), "Expected NativeColliderBvh backend"
    assert not isinstance(bvh_mgr._frame_data[0][6], NativeColliderBvh), "Expected Blender BVHTree fallback"
    p_nat, d_nat, n_nat = native_mgr.query(probe, [collider], cull_radius=1.0)
    p_bvh, d_bvh, n_bvh = bvh_mgr.query(probe, [collider], cull_radius=1.0)
    np.testing.assert_allclose(p_nat, p_bvh, atol=1e-5)
    np.testing.assert_allclose(d_nat, d_bvh, atol=1e-5)
    np.testing.assert_allclose(n_nat, n_bvh, atol=1e-5)

    # Animated collider translation: both backends carry the contact identically
    collider.location.z += 0.08
    ctx.view_layer.update()
    depsgraph = ctx.evaluated_depsgraph_get()
    native_mgr.begin_frame([collider], depsgraph)
    bvh_mgr.begin_frame([collider], depsgraph)
    assert isinstance(native_mgr._frame_data[0][6], NativeColliderBvh)
    p_nat2, d_nat2, n_nat2 = native_mgr.query(probe, [collider], cull_radius=1.0, substep_alpha=0.5, inv_substeps=0.5)
    p_bvh2, d_bvh2, n_bvh2 = bvh_mgr.query(probe, [collider], cull_radius=1.0, substep_alpha=0.5, inv_substeps=0.5)
    np.testing.assert_allclose(p_nat2, p_bvh2, atol=1e-5)
    np.testing.assert_allclose(d_nat2, d_bvh2, atol=1e-5)
    np.testing.assert_allclose(n_nat2, n_bvh2, atol=1e-5)
    print("[Blender] Point contacts use the changed collider triangles (Native & BVHTree parity OK)")


def test_bvh_exact_contact_parity() -> None:
    native = get_native_backend()
    if native is None:
        print("[BVH] Skipping exact BVH contact parity (native not built)")
        return

    rng = np.random.default_rng(123)
    n_side = 15
    xs = np.linspace(0.0, 0.6, n_side, dtype=np.float32)
    gx, gz = np.meshgrid(xs, xs)
    v_layer = np.stack([gx.ravel(), np.zeros(n_side * n_side, dtype=np.float32), gz.ravel()], axis=-1)
    f_list = []
    for r_idx in range(n_side - 1):
        for c_idx in range(n_side - 1):
            a = r_idx * n_side + c_idx
            b = a + 1
            c = a + n_side
            d = c + 1
            f_list.append([a, c, b])
            f_list.append([b, c, d])
    f_layer = np.array(f_list, dtype=np.int32)

    v2 = v_layer.copy()
    v2[:, 1] += 0.012
    verts = np.concatenate([v_layer, v2], axis=0) + rng.normal(0.0, 0.008, (len(v_layer) * 2, 3)).astype(np.float32)
    faces = np.concatenate([f_layer, f_layer + len(v_layer)], axis=0)
    m = build_cloth_model(verts, faces, filter_rings=2)

    radius = 0.025
    pairs = native.detect_self_contacts(verts, m.faces, m.edges, m.vt_filter, m.ee_filter, radius)
    vt_bvh = set(zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist()))
    ee_bvh = set(zip(pairs.edge_a.tolist(), pairs.edge_b.tolist()))

    # Brute-force exact AABB distance-filtered oracle
    t_pts = verts[m.faces]
    t_mn, t_mx = t_pts.min(axis=1), t_pts.max(axis=1)
    vt_filt_set = set(m.vt_filter.tolist())
    vt_ref: set[tuple[int, int]] = set()
    n_faces = len(m.faces)
    for fid in range(n_faces):
        gap = np.maximum(np.maximum(t_mn[fid] - verts, verts - t_mx[fid]), 0.0)
        hits = np.nonzero(np.sum(gap * gap, axis=-1) <= radius * radius)[0]
        for vid in hits.tolist():
            if vid * n_faces + fid not in vt_filt_set:
                vt_ref.add((vid, fid))

    e_pts = verts[m.edges]
    e_mn, e_mx = e_pts.min(axis=1), e_pts.max(axis=1)
    ee_filt_set = set(m.ee_filter.tolist())
    ee_ref: set[tuple[int, int]] = set()
    n_edges = len(m.edges)
    for ea in range(n_edges - 1):
        gap = np.maximum(np.maximum(e_mn[ea] - e_mx[ea + 1 :], e_mn[ea + 1 :] - e_mx[ea]), 0.0)
        hits = np.nonzero(np.sum(gap * gap, axis=-1) <= radius * radius)[0]
        for off in hits.tolist():
            eb = ea + 1 + off
            if ea * n_edges + eb not in ee_filt_set:
                ee_ref.add((ea, eb))

    assert vt_bvh == vt_ref, f"BVH VT mismatch: missing={len(vt_ref - vt_bvh)}, extra={len(vt_bvh - vt_ref)}"
    assert ee_bvh == ee_ref, f"BVH EE mismatch: missing={len(ee_ref - ee_bvh)}, extra={len(ee_bvh - ee_ref)}"
    print(f"[BVH] Exact AABB oracle parity OK (VT={len(vt_bvh)}, EE={len(ee_bvh)}, diff=0)")

    if native.supports_surface_contacts:
        nv, nf = len(v_layer), len(f_layer)
        ne = int(np.searchsorted(m.edges[:, 0], nv))
        for include_self in (False, True):
            pairs = native.detect_self_contacts(
                verts, m.faces, m.edges, m.vt_filter, m.ee_filter, radius,
                surface_split=(nv, nf, ne, include_self),
            )
            expected_vt = {
                (v, f) for v, f in vt_ref
                if (v < nv) != (f < nf) or (include_self and v < nv and f < nf)
            }
            expected_ee = {(a, b) for a, b in ee_ref if a < ne and (include_self or b >= ne)}
            assert set(zip(pairs.vertex_ids.tolist(), pairs.face_ids.tolist())) == expected_vt
            assert set(zip(pairs.edge_a.tolist(), pairs.edge_b.tolist())) == expected_ee
        print("[BVH] Surface-split contact parity OK (include_self=False/True, diff=0)")


def test_multilayer_zero_interpenetration_if_available() -> None:
    try:
        import bpy
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
    except ImportError:
        print("[Blender] bpy not present; skipping multi-layer zero-interpenetration test")
        return

    import nedo_sim
    nedo_sim.register()
    try:
        from nedo_sim.bridge import get_session

        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.nedo.create_demo(demo_type="MULTI_LAYER")
        ctx = bpy.context
        scene = ctx.scene
        sc = scene.nedo_scene
        sc.substeps = 4
        sc.iterations = 6
        sc.enable_self_collision = True
        sc.enable_dat = True
        sc.backend = "AUTO"

        sess = get_session()
        sess.initialize(scene)
        entries = list(sess.entries.values())
        assert len(entries) == 2
        e0, e1 = entries[0], entries[1]
        f0 = [tuple(int(x) for x in face) for face in e0.solver.model.faces]
        f1 = [tuple(int(x) for x in face) for face in e1.solver.model.faces]

        max_overlaps = 0
        for f in range(1, 29):
            scene.frame_set(f)
            sess.step_frame(ctx)
            b0 = BVHTree.FromPolygons([Vector(v) for v in e0.state.positions], f0)
            b1 = BVHTree.FromPolygons([Vector(v) for v in e1.state.positions], f1)
            ov = b0.overlap(b1)
            max_overlaps = max(max_overlaps, len(ov))
            assert len(ov) == 0, f"Multi-layer interpenetration at frame {f}: {len(ov)} triangle overlaps"
            assert np.all(np.isfinite(e0.state.positions)) and np.all(np.isfinite(e1.state.positions))

        sess.reset(scene, restore_meshes=False)
        print(f"[Blender] MULTI_LAYER 28-frame zero-interpenetration OK (max_tri_overlaps={max_overlaps})")
    finally:
        nedo_sim.unregister()


if __name__ == "__main__":
    test_diagnostics_and_blas_detection()
    test_native_loader_recovers_after_unavailable_wheel()
    test_native_loader_handles_initial_allocation_failure()
    test_native_contact_buffers_survive_allocation_failure()
    test_native_network_checks_csr_offsets()
    test_native_large_vertex_grad_and_gemm()
    test_bvh_exact_contact_parity()
    test_blender_async_session_if_available()
    test_blender_timeline_workflows_if_available()
    test_blender_timeline_and_bake_recovery_if_available()
    test_blender_baked_tearing_if_available()
    test_blender_softbody_colliders_if_available()
    test_blender_cloth_collider_faces_if_available()
    test_blender_animated_collider_carries_layers_if_available()
    test_blender_joint_body_live_changes_if_available()
    test_blender_point_contacts_keep_first_collider_motion_if_available()
    test_blender_collider_bvh_refreshes_after_diagonal_change_if_available()
    test_blender_bakes_preserve_linked_mesh_if_available()
    test_blender_preview_preserves_linked_mesh_in_other_scene_if_available()
    test_multilayer_zero_interpenetration_if_available()
    print("\nALL ASYNC & DIAGNOSTICS TESTS PASSED!")
