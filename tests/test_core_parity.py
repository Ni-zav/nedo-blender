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


if __name__ == "__main__":
    test_finite_difference_gradients()
    test_native_vs_numpy_parity()
    test_extended_features_fd_and_parity()
    test_simulation_and_benchmark()
    print("\nALL CORE VERIFICATION TESTS PASSED!")
