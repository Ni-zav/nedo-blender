#!/usr/bin/env python3
"""Verification suite: finite-difference gradient checks, C vs NumPy parity, stability & speed."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo_sim.core import (
    CoupledSolverGroup,
    LearnedOptimizer,
    MeshGraph,
    NedoSolver,
    SimConfig,
    SimControl,
    build_cloth_model,
    build_tet_model,
    load_weights,
)
from nedo_sim.core.energies import (
    attachment_gradient_numpy,
    cloth_bending_energy_numpy,
    cloth_bending_gradient_numpy,
    cloth_stretching_energy_numpy,
    cloth_stretching_gradient_numpy,
    lame_parameters,
    stretching_coefficients,
    tet_elasticity_energy_numpy,
    tet_elasticity_gradient_numpy,
)
from nedo_sim.core.native_bridge import get_native_backend


def make_grid(nx: int, ny: int, size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-size * 0.5, size * 0.5, nx, dtype=np.float32)
    zs = np.linspace(-size * 0.5, size * 0.5, ny, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    verts = np.stack([xx.ravel(), np.full(nx * ny, 1.0, dtype=np.float32), zz.ravel()], axis=-1)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v0 = i * ny + j
            v1 = (i + 1) * ny + j
            v2 = (i + 1) * ny + (j + 1)
            v3 = i * ny + (j + 1)
            faces.append([v0, v1, v2])
            faces.append([v0, v2, v3])
    return verts, np.array(faces, dtype=np.int32)


def make_unit_cube_tets() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float32) * 0.25
    # 5-tet decomposition of a cube
    tets = np.array([
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [4, 5, 6, 1],
        [4, 6, 7, 3],
        [1, 3, 4, 6],
    ], dtype=np.int32)
    return verts, tets


def finite_diff_grad(energy_fn, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    fd = np.zeros_like(x, dtype=np.float64)
    for i in range(len(x)):
        for c in range(3):
            xp = x.astype(np.float64).copy()
            xm = x.astype(np.float64).copy()
            xp[i, c] += eps
            xm[i, c] -= eps
            fd[i, c] = (energy_fn(xp) - energy_fn(xm)) / (2.0 * eps)
    return fd


def test_finite_difference_gradients() -> None:
    rng = np.random.default_rng(42)
    verts, faces = make_grid(4, 4, size=0.6)
    model = build_cloth_model(verts, faces, filter_rings=1)
    x = (verts + rng.normal(0.0, 0.03, verts.shape)).astype(np.float32)

    # 1. Cloth stretching gradient
    g_stretch = np.zeros_like(x)
    cloth_stretching_gradient_numpy(x, model.faces, model.dm_inverse, model.face_area, 10.0, 20.0, g_stretch)
    fd_stretch = finite_diff_grad(
        lambda p: cloth_stretching_energy_numpy(p, model.faces, model.dm_inverse, model.face_area, 10.0, 20.0), x
    )
    err_s = float(np.max(np.abs(g_stretch - fd_stretch))) / max(float(np.max(np.abs(fd_stretch))), 1.0)
    print(f"[FD] Cloth stretching rel_err = {err_s:.2e}")
    assert err_s < 1e-3, f"Stretching gradient mismatch: {err_s}"

    # 2. Cloth bending gradient
    w_bend = (model.hinge_length * 0.05).astype(np.float32)
    g_bend = np.zeros_like(x)
    cloth_bending_gradient_numpy(x, model.bending_indices, w_bend, g_bend)
    fd_bend = finite_diff_grad(
        lambda p: cloth_bending_energy_numpy(p, model.bending_indices, w_bend), x
    )
    err_b = float(np.max(np.abs(g_bend - fd_bend))) / max(float(np.max(np.abs(fd_bend))), 1.0)
    print(f"[FD] Cloth bending    rel_err = {err_b:.2e}")
    assert err_b < 2e-3, f"Bending gradient mismatch: {err_b}"

    # 3. Volumetric 3D Stable Neo-Hookean tet gradient
    t_verts, t_cells = make_unit_cube_tets()
    t_model = build_tet_model(t_verts, t_cells, filter_rings=1)
    xt = (t_verts + rng.normal(0.0, 0.02, t_verts.shape)).astype(np.float32)
    mu, lam = lame_parameters(10000.0, 0.35, True)
    g_tet = np.zeros_like(xt)
    tet_elasticity_gradient_numpy(xt, t_model.tets, t_model.tet_dm_inverse, t_model.tet_volume, mu, lam, g_tet)
    fd_tet = finite_diff_grad(
        lambda p: tet_elasticity_energy_numpy(p, t_model.tets, t_model.tet_dm_inverse, t_model.tet_volume, mu, lam), xt
    )
    err_t = float(np.max(np.abs(g_tet - fd_tet))) / max(float(np.max(np.abs(fd_tet))), 1.0)
    print(f"[FD] Tet elasticity   rel_err = {err_t:.2e}")
    assert err_t < 1e-3, f"Tet gradient mismatch: {err_t}"


def test_native_vs_numpy_parity() -> None:
    native = get_native_backend()
    assert native is not None, "Native C99 library not built!"
    print(f"[Native] Loaded: {native.name}")

    rng = np.random.default_rng(123)
    verts, faces = make_grid(12, 12, size=1.0)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    pinned[11] = True
    model = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1)
    x = (verts + rng.normal(0.0, 0.015, verts.shape)).astype(np.float32)
    w_bend = (model.hinge_length * 0.002).astype(np.float32)

    # Cloth elasticity parity
    g_np = np.zeros_like(x)
    cloth_stretching_gradient_numpy(x, model.faces, model.dm_inverse, model.face_area, 10.0, 20.0, g_np)
    cloth_bending_gradient_numpy(x, model.bending_indices, w_bend, g_np)

    g_c = np.zeros_like(x)
    bulk, slope = stretching_coefficients(10.0, 20.0)
    native.cloth_elasticity_gradient(
        x, model.faces, model.dm_inverse, model.face_area,
        model.bending_indices, w_bend, 10.0, bulk, slope, g_c
    )
    diff_cloth = float(np.max(np.abs(g_np - g_c)))
    print(f"[Parity] Cloth grad max_diff   = {diff_cloth:.2e}")
    assert diff_cloth < 1e-4, f"Cloth C vs NumPy mismatch: {diff_cloth}"

    # Tet elasticity parity
    tv, tc = make_unit_cube_tets()
    tm = build_tet_model(tv, tc, filter_rings=1)
    xt = (tv + rng.normal(0.0, 0.02, tv.shape)).astype(np.float32)
    mu, lam = lame_parameters(50000.0, 0.4, True)
    gt_np = np.zeros_like(xt)
    gt_c = np.zeros_like(xt)
    tet_elasticity_gradient_numpy(xt, tm.tets, tm.tet_dm_inverse, tm.tet_volume, mu, lam, gt_np)
    native.tet_gradient(xt, tm.tets, tm.tet_dm_inverse, tm.tet_volume, mu, lam, gt_c)
    diff_tet = float(np.max(np.abs(gt_np - gt_c)))
    print(f"[Parity] Tet grad max_diff     = {diff_tet:.2e}")
    assert diff_tet < 1e-3, f"Tet C vs NumPy mismatch: {diff_tet}"

    # 113K-parameter Network forward parity
    weights, cfg = load_weights()
    net = LearnedOptimizer(weights, cfg)
    graph = MeshGraph.build(model.edges, len(verts))
    hist = net.initial_history(len(verts))
    grad = rng.normal(0.0, 1.0, (len(verts), 3)).astype(np.float32)

    u_np, h_np = net.forward(grad, hist, pinned, graph)
    u_c, h_c = native.network_forward(net, grad, hist, pinned, graph)
    diff_u = float(np.max(np.abs(u_np - u_c)))
    diff_ls = float(np.max(np.abs(h_np.log_scale - h_c.log_scale)))
    print(f"[Parity] NN update max_diff    = {diff_u:.2e}, log_scale diff = {diff_ls:.2e}")
    assert diff_u < 1e-5 and diff_ls < 1e-5, f"NN parity mismatch: {diff_u}, {diff_ls}"


def test_simulation_and_benchmark() -> None:
    weights, cfg = load_weights()
    net = LearnedOptimizer(weights, cfg)

    # 33x33 = 1,089 vertices, 2,048 triangles
    verts, faces = make_grid(33, 33, size=1.0)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    pinned[32] = True
    model = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1)
    pin_targets = verts[pinned].copy()

    for use_native in (False, True):
        sim_cfg = SimConfig(
            iterations=6,
            dt=1.0 / 240.0,
            enable_self_collision=False,
            use_native=use_native,
        )
        solver = NedoSolver(model, net, sim_cfg)
        state = solver.create_state()
        ctrl = SimControl(pin_targets=pin_targets)

        # Warmup
        solver.step(state, ctrl)
        t0 = time.perf_counter()
        n_steps = 30
        for _ in range(n_steps):
            solver.step(state, ctrl)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_steps

        assert np.all(np.isfinite(state.positions)), "NaN/Inf in cloth simulation!"
        drop_y = float(verts[:, 1].mean() - state.positions[:, 1].mean())
        print(
            f"[Bench] {solver.backend_name:34s} | 1089 verts, 2048 tris, 6 iters: "
            f"{elapsed_ms:6.2f} ms/substep | avg_drop={drop_y:.4f}m | max_edge={state.max_edge_ratio:.3f}"
        )
        assert drop_y > 0.005, f"Cloth did not fall under gravity: {drop_y}"
        assert state.max_edge_ratio < 1.3, f"Cloth over-stretched: {state.max_edge_ratio}"


def test_extended_features_fd_and_parity() -> None:
    native = get_native_backend()
    assert native is not None, "Native C99 library must be built!"

    rng = np.random.default_rng(77)
    verts, faces = make_grid(4, 4, size=0.6)
    model = build_cloth_model(verts, faces, filter_rings=1)
    x = (verts + rng.normal(0.0, 0.03, verts.shape)).astype(np.float32)

    # 1. Non-zero rest dihedral angles FD + C parity
    rest_ang = rng.uniform(-0.8, 0.8, size=len(model.bending_indices)).astype(np.float32)
    w_bend = (model.hinge_length * 0.05).astype(np.float32)
    g_b_np = np.zeros_like(x)
    cloth_bending_gradient_numpy(x, model.bending_indices, w_bend, g_b_np, rest_angles=rest_ang)
    fd_b = finite_diff_grad(
        lambda p: cloth_bending_energy_numpy(p, model.bending_indices, w_bend, rest_angles=rest_ang), x
    )
    err_b = float(np.max(np.abs(g_b_np - fd_b))) / max(float(np.max(np.abs(fd_b))), 1.0)
    assert err_b < 2e-3, f"Non-zero rest angle FD mismatch: {err_b}"

    # 2. Per-face heterogeneous cloth stiffness FD + C parity
    f_scales = rng.uniform(0.2, 2.5, size=len(model.faces)).astype(np.float32)
    face_mu = (10.0 * f_scales).astype(np.float32)
    face_ka = (20.0 * f_scales).astype(np.float32)
    face_bulk = (face_mu + face_ka).astype(np.float32)
    face_slope = ((face_bulk * np.float32(1e-10 - 1.0) - face_mu) / np.float32(2e-10)).astype(np.float32)

    g_s_np = np.zeros_like(x)
    cloth_stretching_gradient_numpy(
        x, model.faces, model.dm_inverse, model.face_area, 10.0, 20.0, g_s_np,
        face_mu=face_mu, face_bulk=face_bulk, face_slope=face_slope,
    )
    fd_s = finite_diff_grad(
        lambda p: cloth_stretching_energy_numpy(
            p, model.faces, model.dm_inverse, model.face_area, 10.0, 20.0,
            face_mu=face_mu, face_bulk=face_bulk, face_slope=face_slope,
        ), x
    )
    err_s = float(np.max(np.abs(g_s_np - fd_s))) / max(float(np.max(np.abs(fd_s))), 1.0)
    assert err_s < 1e-3, f"Heterogeneous cloth FD mismatch: {err_s}"

    g_ex_np = g_s_np + g_b_np
    g_ex_c = np.zeros_like(x)
    bulk, slope = stretching_coefficients(10.0, 20.0)
    native.cloth_elasticity_gradient(
        x, model.faces, model.dm_inverse, model.face_area,
        model.bending_indices, w_bend, 10.0, bulk, slope, g_ex_c,
        face_mu=face_mu, face_bulk=face_bulk, face_slope=face_slope, rest_angle=rest_ang,
    )
    diff_cloth_ex = float(np.max(np.abs(g_ex_np - g_ex_c)))
    assert diff_cloth_ex < 1e-4, f"Cloth _ex C vs NumPy mismatch: {diff_cloth_ex}"

    # 3. Per-tet stiffness scale FD + C parity
    tv, tc = make_unit_cube_tets()
    t_scale = rng.uniform(0.3, 3.0, size=len(tc)).astype(np.float32)
    tm = build_tet_model(tv, tc, filter_rings=1, tet_stiffness_scale=t_scale)
    xt = (tv + rng.normal(0.0, 0.02, tv.shape)).astype(np.float32)
    mu, lam = lame_parameters(20000.0, 0.35, True)
    gt_np = np.zeros_like(xt)
    gt_c = np.zeros_like(xt)
    tet_elasticity_gradient_numpy(xt, tm.tets, tm.tet_dm_inverse, tm.tet_volume, mu, lam, gt_np, stiffness_scale=tm.tet_stiffness_scale)
    native.tet_gradient(xt, tm.tets, tm.tet_dm_inverse, tm.tet_volume, mu, lam, gt_c, stiffness_scale=tm.tet_stiffness_scale)
    fd_t = finite_diff_grad(
        lambda p: tet_elasticity_energy_numpy(p, tm.tets, tm.tet_dm_inverse, tm.tet_volume, mu, lam, stiffness_scale=tm.tet_stiffness_scale), xt
    )
    err_t = float(np.max(np.abs(gt_np - fd_t))) / max(float(np.max(np.abs(fd_t))), 1.0)
    diff_tet_ex = float(np.max(np.abs(gt_np - gt_c)))
    assert err_t < 1e-3 and diff_tet_ex < 1e-3, f"Tet _ex mismatch: fd={err_t}, c={diff_tet_ex}"

    # 4. Attachment spring gradient FD check
    att_ids = np.array([0, 3, 7], dtype=np.int32)
    att_tgt = (x[att_ids] + rng.normal(0.0, 0.05, (3, 3))).astype(np.float32)
    g_att = np.zeros_like(x)
    attachment_gradient_numpy(x, att_ids, att_tgt, 250.0, g_att)
    fd_att = finite_diff_grad(
        lambda p: 0.5 * 250.0 * float(np.sum((p[att_ids] - att_tgt.astype(np.float64)) ** 2)), x
    )
    err_att = float(np.max(np.abs(g_att - fd_att))) / max(float(np.max(np.abs(fd_att))), 1.0)
    assert err_att < 1e-3, f"Attachment gradient FD mismatch: {err_att}"

    # 5. Multi-depth (depth=2) NN parity via nedo_network_forward_dn
    weights, cfg = load_weights()
    w2 = dict(weights)
    for suffix in (
        "norm1.weight", "norm1.bias", "projection.weight", "projection.bias",
        "norm2.weight", "norm2.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
    ):
        w2[f"blocks.1.{suffix}"] = weights[f"blocks.0.{suffix}"]
    cfg2 = dict(cfg, depth=2)
    net2 = LearnedOptimizer(w2, cfg2)
    graph = MeshGraph.build(model.edges, len(verts))
    hist = net2.initial_history(len(verts))
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    grad = rng.normal(0.0, 1.0, (len(verts), 3)).astype(np.float32)
    u_np, h_np = net2.forward(grad, hist, pinned, graph)
    u_c, h_c = native.network_forward(net2, grad, hist, pinned, graph)
    diff_u2 = float(np.max(np.abs(u_np - u_c)))
    diff_ls2 = float(np.max(np.abs(h_np.log_scale - h_c.log_scale)))
    assert diff_u2 < 1e-5 and diff_ls2 < 1e-5, f"Depth=2 NN parity mismatch: {diff_u2}, {diff_ls2}"
    print(
        f"[Ex] FD & C99 parity OK (cloth_ex={diff_cloth_ex:.2e}, tet_ex={diff_tet_ex:.2e}, "
        f"rest_ang_fd={err_b:.2e}, d2_nn={diff_u2:.2e})"
    )


def test_per_component_scaling_parity() -> None:
    from unittest.mock import patch

    native = get_native_backend()
    assert native is not None and native.supports_component_scaling, "Native component scaling not available!"
    rng = np.random.default_rng(2026)

    # Three disconnected cloth patches with different vertex counts
    v1, f1 = make_grid(4, 4, size=0.3)
    v2, f2 = make_grid(6, 5, size=0.5)
    v3, f3 = make_grid(3, 3, size=0.2)
    v2[:, 0] += 1.0
    v3[:, 0] -= 1.0
    verts = np.concatenate([v1, v2, v3], axis=0)
    faces = np.concatenate([f1, f2 + len(v1), f3 + len(v1) + len(v2)], axis=0)
    model = build_cloth_model(verts, faces, filter_rings=1)
    graph = MeshGraph.build(model.edges, len(verts), split_components=True)
    assert graph.num_components == 3
    assert graph.component_lengths.tolist() == [len(v1), len(v2), len(v3)]

    weights, cfg = load_weights()
    net = LearnedOptimizer(weights, cfg)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[[0, len(v1), len(v1) + len(v2)]] = True

    hist_np = net.initial_history(len(verts), components=3)
    hist_c = net.initial_history(len(verts), components=3)
    for step in range(3):
        grad = rng.normal(0.0, 1.0, (len(verts), 3)).astype(np.float32)
        grad[:len(v1)] *= 50.0
        grad[len(v1) + len(v2):] *= 0.05
        u_np, hist_np = net.forward(grad, hist_np, pinned, graph)
        with patch.object(net, "forward", side_effect=AssertionError("Native network_forward fell back to NumPy")):
            u_c, hist_c = native.network_forward(net, grad, hist_c, pinned, graph)
        diff_u = float(np.max(np.abs(u_np - u_c)))
        diff_ls = float(np.max(np.abs(hist_np.log_scale - hist_c.log_scale)))
        assert diff_u < 1e-5 and diff_ls < 1e-5, f"Step {step} comp parity mismatch: {diff_u}, {diff_ls}"

        # Also check direct C network_features with component_ids
        f_np, r_np = net.node_features(
            grad, hist_np, pinned, component_ids=graph.component_ids, num_components=graph.num_components
        )
        f_c = np.empty_like(f_np)
        r_c = np.empty_like(r_np)
        native.lib.network_features(
            len(verts),
            (grad, hist_np.last_gradient, hist_np.last_update, hist_np.log_scale,
             np.ascontiguousarray(pinned, dtype=np.uint8), r_c, f_c),
            graph.num_components,
            graph.component_ids,
        )
        assert float(np.max(np.abs(f_np - f_c))) < 1e-5
        assert float(np.max(np.abs(r_np - r_c))) == 0.0

    # Heap path (> 64 components): 70 disconnected triangles
    n_tri = 70
    tri_edges = np.concatenate([
        np.array([[3 * i, 3 * i + 1], [3 * i + 1, 3 * i + 2], [3 * i + 2, 3 * i]], dtype=np.int32)
        for i in range(n_tri)
    ])
    g70 = MeshGraph.build(tri_edges, n_tri * 3, split_components=True)
    assert g70.num_components == n_tri
    h70 = net.initial_history(n_tri * 3, components=n_tri)
    p70 = np.zeros(n_tri * 3, dtype=bool)
    grad70 = rng.normal(0.0, 1.0, (n_tri * 3, 3)).astype(np.float32)
    u70_np, h70_np = net.forward(grad70, h70, p70, g70)
    with patch.object(net, "forward", side_effect=AssertionError("Native network_forward fell back to NumPy")):
        u70_c, h70_c = native.network_forward(net, grad70, h70, p70, g70)
    assert float(np.max(np.abs(u70_np - u70_c))) < 1e-5
    assert float(np.max(np.abs(h70_np.log_scale - h70_c.log_scale))) < 1e-5
    print("[Parity] Per-component scaling C vs NumPy OK (C=3 & C=70)")


def test_phase1_bucketed_contacts_and_collider_bvh_parity() -> None:
    from nedo_sim.core.collision import (
        ContactPairs,
        ContactSnapshot,
        JointBodyDAT,
        cloth_contact_gradient_numpy,
        dat_project_numpy,
        triangle_closest_point_batch,
    )

    native = get_native_backend()
    assert native is not None
    assert native.supports_bucketed_contacts, "Native bucketed contacts not enabled!"
    assert native.supports_collider_bvh, "Native collider BVH not enabled!"

    rng = np.random.default_rng(77)
    v0, f0 = make_grid(12, 12, size=0.35)
    v1 = v0.copy()
    v1[:, 1] += 0.0025
    verts = np.concatenate([v0, v1], axis=0)
    faces = np.concatenate([f0, f0 + len(v0)], axis=0)
    model = build_cloth_model(verts, faces, filter_rings=2)

    qrad = 0.024
    pairs = native.detect_self_contacts(
        model.rest, model.faces, model.edges, model.vt_filter, model.ee_filter, qrad
    )
    assert pairs.bucket_ends is not None and pairs.bucket_ends.shape == (32,)
    assert abs(pairs.bucket_radius - qrad) < 1e-7
    assert np.all(np.diff(pairs.bucket_ends[:16]) >= 0) and int(pairs.bucket_ends[15]) <= len(pairs.vertex_ids)
    assert np.all(np.diff(pairs.bucket_ends[16:32]) >= 0) and int(pairs.bucket_ends[31]) <= len(pairs.edge_a)

    pairs_nobkt = ContactPairs(pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b)
    snap_bkt = ContactSnapshot(model.rest.copy(), pairs)
    snap_full = ContactSnapshot(model.rest.copy(), pairs_nobkt)

    # Check exact parity across zero drift, small drift, moderate drift, and >query_radius drift
    for drift in (0.0, 0.001, 0.004, 0.030):
        x = (model.rest + rng.uniform(-drift, drift, model.rest.shape)).astype(np.float32)
        g_bkt = np.zeros_like(x)
        g_full = np.zeros_like(x)
        g_np = np.zeros_like(x)
        native.cloth_contact_gradient(
            x, model.rest, model.faces, model.edges, pairs,
            0.004, 1500.0, 0.5, 0.01, 1.0 / 120.0, 1e-5, g_bkt, reference=model.rest,
        )
        native.cloth_contact_gradient(
            x, model.rest, model.faces, model.edges, pairs_nobkt,
            0.004, 1500.0, 0.5, 0.01, 1.0 / 120.0, 1e-5, g_full,
        )
        cloth_contact_gradient_numpy(
            x, model.rest, model.faces, model.edges, pairs_nobkt,
            0.004, 1500.0, 0.5, 0.01, 1.0 / 120.0, 1e-5, g_np,
        )
        max_g = float(np.max(np.abs(g_full))) if len(g_full) else 0.0
        diff_cf = float(np.max(np.abs(g_bkt - g_full)))
        diff_np = float(np.max(np.abs(g_bkt - g_np)))
        assert diff_cf <= 1e-5 * (1.0 + max_g), f"Bucketed vs full contact_grad mismatch at drift={drift}: {diff_cf}"
        assert diff_np <= 1e-3 * (1.0 + max_g), f"Bucketed vs NumPy contact_grad mismatch at drift={drift}: {diff_np}"

        for step_mag in (0.0, 0.0008, 0.004, 0.030):
            prop = (x + rng.uniform(-step_mag, step_mag, x.shape)).astype(np.float32) if step_mag > 0 else x.copy()
            p_bkt, r_bkt = native.dat_project(snap_bkt, prop, x, model.faces, model.edges, qrad, 0.85)
            p_full, r_full = native.dat_project(snap_full, prop, x, model.faces, model.edges, qrad, 0.85)
            p_np, r_np = dat_project_numpy(snap_full, prop, x, model.faces, model.edges, qrad, 0.85)
            assert r_bkt == r_full == r_np, f"DAT refresh mismatch at drift={drift}, step={step_mag}"
            assert float(np.max(np.abs(p_bkt - p_full))) < 1e-6
            assert float(np.max(np.abs(p_bkt - p_np))) < 1e-4

    # JointBodyDAT bucket preservation & cross_contact_gradient parity
    body_v, body_f = make_grid(6, 6, size=0.35)
    body_v[:, 1] -= 0.003
    jdat = JointBodyDAT(
        model.rest, model.faces, model.edges, model.vt_filter, model.ee_filter,
        body_v, body_f, query_radius=qrad,
    )
    comb = np.concatenate([model.rest, body_v], axis=0)
    jdat.detect(comb, native=native)
    for subset in (jdat.snapshot.contacts, jdat.cloth_snapshot.contacts, jdat.cross_pairs):
        assert subset.bucket_ends is not None and subset.bucket_radius == qrad
        assert np.all(np.diff(subset.bucket_ends[:16]) >= 0)
        assert np.all(np.diff(subset.bucket_ends[16:32]) >= 0)
    g_j_c = np.zeros_like(model.rest)
    g_j_np = np.zeros_like(model.rest)
    jdat.cross_contact_gradient(
        model.rest, body_v, model.rest, body_v, 0.005, 1000.0, 0.5, 0.01, 1.0 / 120.0, g_j_c, native=native
    )
    jdat.cross_contact_gradient(
        model.rest, body_v, model.rest, body_v, 0.005, 1000.0, 0.5, 0.01, 1.0 / 120.0, g_j_np, native=None
    )
    assert float(np.max(np.abs(g_j_c - g_j_np))) < 1e-3

    # NativeColliderBvh vs brute-force triangle closest point oracle (outside, inside, edge, corner, refit)
    cube_v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float32)
    cube_t = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    bvh = native.create_collider_bvh(cube_v, cube_t)
    qpts = rng.uniform(-0.2, 1.2, (256, 3)).astype(np.float32)
    reach = 0.25
    pts, nrm, fids, dist = bvh.query(qpts, reach)
    # Brute-force closest distance per query point
    ta, tb, tc = cube_v[cube_t[:, 0]], cube_v[cube_t[:, 1]], cube_v[cube_t[:, 2]]
    for i in range(len(qpts)):
        p_rep = np.broadcast_to(qpts[i], (len(cube_t), 3))
        cl_all, _ = triangle_closest_point_batch(ta, tb, tc, p_rep)
        d_all = np.linalg.norm(p_rep - cl_all, axis=-1)
        d_min = float(d_all.min())
        if d_min <= reach - 1e-5:
            assert fids[i] >= 0
            assert abs(float(dist[i]) - d_min) < 1e-5
            assert abs(float(np.linalg.norm(nrm[i])) - 1.0) < 1e-5
            # Signed orientation: outside cube => dot(q - pt, n) >= 0; strictly inside => <= 0
            inside = bool(np.all((qpts[i] > 1e-4) & (qpts[i] < 1.0 - 1e-4)))
            outside = bool(np.any((qpts[i] < -1e-4) | (qpts[i] > 1.0 + 1e-4)))
            signed = float(np.dot(qpts[i] - pts[i], nrm[i]))
            if outside:
                assert signed >= -1e-5, f"Outside normal flipped at {qpts[i]}: {signed}"
            if inside:
                assert signed <= 1e-5, f"Inside normal flipped at {qpts[i]}: {signed}"
        elif d_min > reach + 1e-5:
            assert fids[i] == -1

    # Animated refit check
    shift = np.array([0.35, -0.20, 0.15], dtype=np.float32)
    bvh.refit(cube_v + shift)
    pts2, nrm2, fids2, dist2 = bvh.query(qpts + shift, reach)
    assert np.array_equal(fids >= 0, fids2 >= 0)
    hit = fids >= 0
    np.testing.assert_allclose(pts2[hit] - shift, pts[hit], atol=1e-5)
    assert float(np.min(np.sum(nrm2[hit] * nrm[hit], axis=-1))) > 0.9999
    away = hit & (dist > 1e-3)
    np.testing.assert_allclose(nrm2[away], nrm[away], atol=2e-4)
    np.testing.assert_allclose(dist2[hit], dist[hit], atol=1e-5)

    # Regression: thin triangle (area^2 < 1e-12) bucketed DAT and collider BVH precision
    thin_tri = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.005, 0.0, 0.00005]], dtype=np.float32)
    thin_pts = np.tile(np.array([[0.005, 0.00001, 0.000025]], dtype=np.float32), (65, 1))
    thin_pos = np.concatenate([thin_tri, thin_pts], axis=0)
    thin_faces = np.array([[0, 1, 2]], dtype=np.int32)
    thin_edges = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32)
    thin_vtf = np.array([0, 1, 2], dtype=np.int64)
    thin_eef = np.empty(0, dtype=np.int64)
    thin_pairs = native.detect_self_contacts(thin_pos, thin_faces, thin_edges, thin_vtf, thin_eef, 0.012)
    thin_prop = thin_pos.copy()
    thin_prop[3:, 1] = -0.00001
    thin_p_bkt, thin_r_bkt = native.dat_project(
        ContactSnapshot(thin_pos.copy(), thin_pairs), thin_prop, thin_pos, thin_faces, thin_edges, 0.012, 0.85
    )
    thin_p_full, thin_r_full = native.dat_project(
        ContactSnapshot(thin_pos.copy(), ContactPairs(thin_pairs.vertex_ids, thin_pairs.face_ids, thin_pairs.edge_a, thin_pairs.edge_b)),
        thin_prop, thin_pos, thin_faces, thin_edges, 0.012, 0.85,
    )
    assert thin_r_bkt == thin_r_full
    assert float(np.min(thin_p_bkt[3:, 1])) > 0.0, f"Thin-triangle bucketed DAT crossed plane: {thin_p_bkt[3, 1]}"
    np.testing.assert_allclose(thin_p_bkt, thin_p_full, atol=1e-7)
    thin_bvh = native.create_collider_bvh(thin_tri, thin_faces)
    _, _, tfids, tdists = thin_bvh.query(thin_pts[:1], 0.012)
    assert int(tfids[0]) == 0 and abs(float(tdists[0]) - 0.00001) < 1e-6

    # Regression: large common translation from high-magnitude reference coordinates
    tri_large = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.25]], dtype=np.float32)
    pts_large = np.tile(np.array([[0.3671875, 0.2890625, 0.2578125]], dtype=np.float32), (65, 1))
    x_large = np.concatenate([tri_large, pts_large], axis=0)
    ref_large = (x_large + np.float32(100000.0)).astype(np.float32)
    p_large = native.detect_self_contacts(ref_large, thin_faces, thin_edges, thin_vtf, thin_eef, 0.012)
    g_lb = np.zeros_like(x_large)
    g_lf = np.zeros_like(x_large)
    native.cloth_contact_gradient(
        x_large, x_large, thin_faces, thin_edges, p_large,
        0.004, 1000.0, 0.0, 0.01, 1.0 / 120.0, 1e-5, g_lb, reference=ref_large,
    )
    native.cloth_contact_gradient(
        x_large, x_large, thin_faces, thin_edges,
        ContactPairs(p_large.vertex_ids, p_large.face_ids, p_large.edge_a, p_large.edge_b),
        0.004, 1000.0, 0.0, 0.01, 1.0 / 120.0, 1e-5, g_lf,
    )
    assert float(np.linalg.norm(g_lf[3:])) > 1e-2
    np.testing.assert_allclose(g_lb, g_lf, atol=1e-5)

    # Regression: in-place mutation of writable filter array (>128 keys) invalidates cached filter table
    n_v_mut = 600
    mut_pos = np.zeros((n_v_mut, 3), dtype=np.float32)
    mut_pos[0] = (0.0, 0.0, 0.0)
    mut_pos[1] = (0.01, 0.0, 0.0)
    mut_pos[2] = (0.0, 0.0, 0.01)
    mut_pos[3:] = (0.002, 0.001, 0.002)
    mut_keys = np.arange(0, 512, 2, dtype=np.int64)
    p_mut1 = native.detect_self_contacts(mut_pos, thin_faces, thin_edges, mut_keys, thin_eef, 0.02)
    v_set1 = set(p_mut1.vertex_ids.tolist())
    assert 2 not in v_set1 and 3 in v_set1
    mut_keys[1] = 3
    p_mut2 = native.detect_self_contacts(mut_pos, thin_faces, thin_edges, mut_keys, thin_eef, 0.02)
    v_set2 = set(p_mut2.vertex_ids.tolist())
    assert 2 in v_set2 and 3 not in v_set2

    print("[Parity] Phase 1 16-bucket contacts, JointBodyDAT buckets & NativeColliderBvh OK")


if __name__ == "__main__":
    test_finite_difference_gradients()
    test_native_vs_numpy_parity()
    test_extended_features_fd_and_parity()
    test_per_component_scaling_parity()
    test_phase1_bucketed_contacts_and_collider_bvh_parity()
    test_simulation_and_benchmark()
    print("\nALL CORE VERIFICATION TESTS PASSED!")
