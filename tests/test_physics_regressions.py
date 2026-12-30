#!/usr/bin/env python3
"""Comprehensive P1 physics & collision regression suite (C vs NumPy parity, DAT, multi-layer, stitch, softbody, plasticity, tearing)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo_sim.bridge.point_cache import PC2Writer, read_pc2
from nedo_sim.core import (
    CoupledSolverGroup,
    LearnedOptimizer,
    NedoSolver,
    SimConfig,
    SimControl,
    build_cloth_model,
    build_tet_model,
    load_weights,
)
from nedo_sim.core.collision import (
    ContactPairs,
    ContactSnapshot,
    JointBodyDAT,
    _query_aabb_pairs,
    closest_point_edge_edge_batch,
    cloth_contact_gradient_numpy,
    dat_project_numpy,
    detect_self_contacts_numpy,
)
from nedo_sim.core.native_bridge import get_native_backend
from tests.test_core_parity import make_grid, make_unit_cube_tets


def test_collision_and_dat_c_vs_numpy_parity() -> None:
    native = get_native_backend()
    assert native is not None, "Native C99 library must be built"

    # Two close parallel cloth sheets separated by 6mm
    v1, f1 = make_grid(8, 8, size=0.4)
    v2, f2 = make_grid(8, 8, size=0.4)
    v2[:, 1] += 0.006
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    model = build_cloth_model(verts, faces, filter_rings=1)

    pairs_np = detect_self_contacts_numpy(
        verts, model.faces, model.edges, model.vt_filter, model.ee_filter, query_radius=0.015
    )
    pairs_c = native.detect_self_contacts(
        verts, model.faces, model.edges, model.vt_filter, model.ee_filter, query_radius=0.015
    )
    assert len(pairs_c.vertex_ids) > 0, "C detector found no VT pairs between 6mm sheets"
    assert len(pairs_np.vertex_ids) > 0, "NumPy detector found no VT pairs"

    # Compare cloth contact gradient on identical pairs
    g_np = np.zeros_like(verts)
    g_c = np.zeros_like(verts)
    prev = verts.copy()
    prev[len(v1):, 0] -= 0.002  # Lateral slip to exercise friction
    cloth_contact_gradient_numpy(
        verts, prev, model.faces, model.edges, pairs_c,
        radius=0.01, stiffness=1000.0, friction=0.6, friction_eps=0.01, dt=1/300, edge_eps=1e-5, grad=g_np
    )
    native.cloth_contact_gradient(
        verts, prev, model.faces, model.edges, pairs_c,
        radius=0.01, stiffness=1000.0, friction=0.6, friction_eps=0.01, dt=1/300, edge_eps=1e-5, grad=g_c
    )
    diff_cg = float(np.max(np.abs(g_np - g_c)))
    print(f"[P1] Contact grad C vs NumPy max_diff = {diff_cg:.2e}")
    assert diff_cg < 1e-3, f"Contact grad mismatch: {diff_cg}"

    # Compare DAT projection when top sheet tries to cross through bottom sheet!
    proposed = verts.copy()
    proposed[len(v1):, 1] -= 0.020  # Try to jump 20mm downward through the 6mm gap!
    snap = ContactSnapshot(verts.copy(), pairs_c)
    p_np, r_np = dat_project_numpy(snap, proposed, verts, model.faces, model.edges, query_radius=0.015, gamma=0.85)
    p_c, r_c = native.dat_project(snap, proposed, verts, model.faces, model.edges, query_radius=0.015, gamma=0.85)
    diff_dat = float(np.max(np.abs(p_np - p_c)))
    # Top sheet must remain STRICTLY above bottom sheet (penetration-free truncation!)
    min_top_y = float(p_c[len(v1):, 1].min())
    max_bot_y = float(p_c[:len(v1), 1].max())
    print(f"[P1] DAT C vs NumPy max_diff = {diff_dat:.2e} | gap after truncation = {(min_top_y - max_bot_y)*1000:.2f} mm")
    assert diff_dat < 1e-4, f"DAT mismatch: {diff_dat}"
    assert min_top_y > max_bot_y, f"DAT failed to prevent crossing: top={min_top_y}, bot={max_bot_y}"


def test_multilayer_cloth_non_crossing() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    v1, f1 = make_grid(7, 7, size=0.4)
    v2, f2 = make_grid(7, 7, size=0.4)
    v1[:, 1] = 0.50
    v2[:, 1] = 0.52
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    # Pin bottom sheet corners so top sheet falls onto it
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[[0, 6, 42, 48]] = True
    model = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1)
    cfg = SimConfig(
        dt=1/240, iterations=6, enable_self_collision=True, enable_dat=True,
        cloth_contact_radius=0.004, cloth_contact_stiffness=2000.0, query_radius=0.02,
    )
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    ctrl = SimControl(pin_targets=verts[pinned].copy())
    for _ in range(30):
        solver.step(state, ctrl)
    assert np.all(np.isfinite(state.positions))
    # Top sheet center should stay above bottom sheet center
    top_mean = float(state.positions[len(v1):, 1].mean())
    bot_mean = float(state.positions[:len(v1), 1].mean())
    print(f"[P1] Multi-layer cloth separation: top_y={top_mean:.4f}, bot_y={bot_mean:.4f}")
    assert top_mean > bot_mean, "Top cloth layer passed through bottom layer!"


def test_stitching_pulls_panels_together() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    v1, f1 = make_grid(5, 5, size=0.2)
    v2, f2 = make_grid(5, 5, size=0.2)
    v1[:, 0] -= 0.14
    v2[:, 0] += 0.14
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    # Stitch right edge of panel 1 to left edge of panel 2
    s_idx = np.array([[20 + j, len(v1) + j, len(v1) + j] for j in range(5)], dtype=np.int32)
    s_rat = np.zeros(5, dtype=np.float32)
    model = build_cloth_model(verts, faces, stitches=(s_idx, s_rat), filter_rings=1)
    cfg = SimConfig(dt=1/240, gravity=0.0, iterations=8, stitch_stiffness=50.0, enable_self_collision=False)
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    init_gap = float(np.linalg.norm(state.positions[20] - state.positions[len(v1)]))
    for _ in range(25):
        solver.step(state, SimControl())
    final_gap = float(np.linalg.norm(state.positions[20] - state.positions[len(v1)]))
    print(f"[P1] Stitching gap: {init_gap:.4f}m -> {final_gap:.4f}m")
    assert final_gap < init_gap * 0.5, f"Stitching did not pull panels together: {init_gap} -> {final_gap}"


def test_softbody_and_plasticity() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    tv, tc = make_unit_cube_tets()
    tv[:, 1] += 0.30
    model = build_tet_model(tv, tc, filter_rings=1)
    cfg = SimConfig(
        dt=1/240, iterations=10, young_modulus=40000.0, poisson_ratio=0.4,
        enable_self_collision=False, enable_plasticity=True, plastic_yield=0.05, plastic_rate=0.1,
    )
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    # Ground plane collider at y = 0
    bp = np.zeros((len(tv), 1, 3), dtype=np.float32)
    bd = np.zeros_like(bp)
    bn = np.zeros_like(bp)
    bn[:, :, 1] = 1.0
    ctrl = SimControl(body_points=bp, body_disp=bd, body_normals=bn)
    for _ in range(40):
        solver.step(state, ctrl)
    assert np.all(np.isfinite(state.positions))
    assert float(state.positions[:, 1].min()) > -0.02, "Soft body tunneled through ground!"
    print(f"[P1] Soft body + plasticity OK (min_y={state.positions[:, 1].min():.4f}m)")


def test_softbody_impact_projection() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, tets = make_unit_cube_tets()
    verts *= 8.0
    verts[:, 1] += 0.06
    model = build_tet_model(verts, tets)
    points = verts.copy()
    points[:, 1] = 0.0
    normals = np.zeros_like(points)
    normals[:, 1] = 1.0
    control = SimControl(body_points=points, body_disp=np.zeros_like(points), body_normals=normals)

    for use_native in (False, True):
        cfg = SimConfig(dt=0.01, enable_self_collision=False, use_native=use_native)
        solver = NedoSolver(model, net, cfg)
        for stiffness in (2000.0, 0.0):
            cfg.body_contact_stiffness = stiffness
            state = solver.create_state()
            state.velocity[:, 1] = -8.0
            solver.step(state, control)
            min_height = float(state.positions[:, 1].min())
            if stiffness > 0.0:
                assert 0.0 <= min_height <= cfg.body_contact_radius, min_height
            else:
                assert min_height < 0.0, min_height
        print(f"[P1] {solver.backend_name}: soft body impact and disabled contact OK")


def test_optimizer_step_scale_stays_bounded() -> None:
    """A collider that keeps overtaking layered cloth must not grow the shared step size without limit."""
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(9, 9, size=0.4)
    verts[:, 1] = 0.002
    model = build_cloth_model(verts, faces, pinned=np.zeros(len(verts), dtype=bool))
    extent = float(np.linalg.norm(np.ptp(model.rest, axis=0)))
    # A round patch of the ground rises under the middle of the cloth at 0.5 m per frame.
    patch = np.linalg.norm(model.rest[:, [0, 2]], axis=1) < 0.08
    normals = np.zeros_like(model.rest)
    normals[:, 1] = 1.0
    substeps, rise = 4, 0.5 / 4

    for use_native in (False, True):
        cfg = SimConfig(dt=1.0 / (24 * substeps), use_native=use_native)
        solver = NedoSolver(model, net, cfg)
        state = solver.create_state()
        height, peak = 0.0, -np.inf
        for step in range(40 * substeps):
            moving = step >= 8 * substeps
            height += rise if moving else 0.0
            points = state.positions.copy()
            points[:, 1] = np.where(patch, height, 0.0)
            disp = np.zeros_like(points)
            disp[patch, 1] = rise if moving else 0.0
            solver.step(state, SimControl(body_points=points, body_disp=disp, body_normals=normals))
            peak = max(peak, float(state.history.log_scale.max()))
        assert np.all(np.isfinite(state.positions)), solver.backend_name
        assert np.exp(peak) <= extent * (1.0 + 1e-4), (solver.backend_name, np.exp(peak), extent)
        print(f"[P1] {solver.backend_name}: step scale stays within the rest extent ({np.exp(peak):.3f} <= {extent:.3f} m)")


def test_tearing_deactivates_overstretched_faces() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(5, 5, size=0.4)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[:5] = True
    pinned[-5:] = True
    model = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1)
    cfg = SimConfig(dt=1/240, gravity=0.0, iterations=6, enable_self_collision=False, enable_tearing=True, tear_threshold=1.3)
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    targets = verts[pinned].copy()
    targets[5:, 0] += 0.35  # Pull right side far apart to trigger tearing
    for _ in range(10):
        solver.step(state, SimControl(pin_targets=targets))
    torn = int(np.count_nonzero(~state.active_faces))
    print(f"[P1] Tearing deactivated {torn}/{len(faces)} over-stretched triangles OK")
    assert torn > 0, "Expected over-stretched triangles to tear"


def test_stitched_cloth_with_self_collision_and_dat() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    v1, f1 = make_grid(5, 5, size=0.2)
    v2, f2 = make_grid(5, 5, size=0.2)
    v1[:, 0] -= 0.14
    v2[:, 0] += 0.14
    verts = np.concatenate([v1, v2], axis=0)
    faces = np.concatenate([f1, f2 + len(v1)], axis=0)
    s_idx = np.array([[20 + j, len(v1) + j, len(v1) + j] for j in range(5)], dtype=np.int32)
    s_rat = np.zeros(5, dtype=np.float32)
    model = build_cloth_model(verts, faces, stitches=(s_idx, s_rat), filter_rings=2)
    cfg = SimConfig(
        dt=1/240, gravity=0.0, iterations=8, stitch_stiffness=80.0,
        enable_self_collision=True, enable_dat=True, query_radius=0.02,
    )
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    init_gap = float(np.linalg.norm(state.positions[20] - state.positions[len(v1)]))
    for _ in range(30):
        solver.step(state, SimControl())
    final_gap = float(np.linalg.norm(state.positions[20] - state.positions[len(v1)]))
    print(f"[v1.4] Stitched cloth + SelfCol + DAT gap: {init_gap:.4f}m -> {final_gap:.4f}m")
    assert final_gap < init_gap * 0.5, f"DAT blocked stitch closure: {init_gap} -> {final_gap}"


def test_cloth_stretch_and_crease_plasticity() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(5, 5, size=0.4)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[:5] = True
    model = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1)
    cfg = SimConfig(
        dt=1/240, gravity=9.81, iterations=8, enable_self_collision=False,
        enable_plasticity=True, plastic_yield=0.02, plastic_rate=0.25,
    )
    solver = NedoSolver(model, net, cfg)
    state = solver.create_state()
    dm_init = state.dm_inv_runtime.copy()
    ang_init = state.rest_angles_runtime.copy()
    targets = verts[pinned].copy()
    for _ in range(35):
        solver.step(state, SimControl(pin_targets=targets))
    ang_shift = float(np.max(np.abs(state.rest_angles_runtime - ang_init)))
    print(f"[v1.4] Cloth crease plasticity max angle shift = {ang_shift:.4f} rad")
    assert ang_shift > 1e-3, f"Expected permanent cloth crease shift, got {ang_shift}"
    assert state.dm_inv_runtime.shape == dm_init.shape


def test_gradient_clip_bounds_outliers_and_keeps_overtaken_cloth_intact() -> None:
    """Clipping outlier vertex gradients keeps cloth edges near rest when a collider overtakes the cloth."""
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(13, 13, size=0.4)
    verts[:, 1] = 0.002
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    model = build_cloth_model(verts, faces, pinned=pinned)
    pin = int(np.flatnonzero(model.pinned)[0])

    # The clip is off by default and only rescales rows above the limit.
    solver = NedoSolver(model, net, SimConfig(use_native=False))
    grad = np.ones((len(verts), 3), dtype=np.float32)
    free = int(np.flatnonzero(~model.pinned)[0])
    grad[free] = (0.0, 4000.0, 0.0)
    grad[pin] = (9000.0, 0.0, 0.0)
    before = grad.copy()
    assert np.array_equal(solver._clip_gradient(grad), before)
    solver.config.gradient_clip = 100.0
    clipped = solver._clip_gradient(grad.copy())
    limit = 100.0 * float(np.sqrt(3.0))
    np.testing.assert_allclose(np.linalg.norm(clipped[free]), limit, rtol=1e-5)
    np.testing.assert_allclose(clipped[free] / limit, (0.0, 1.0, 0.0), atol=1e-6)
    untouched = np.ones(len(verts), dtype=bool)
    untouched[[free, pin]] = False
    assert np.array_equal(clipped[untouched], before[untouched])
    # A gradient too large for a float32 norm is clipped, not zeroed.
    huge = before.copy()
    huge[free] = (0.0, 2e19, 0.0)
    np.testing.assert_allclose(solver._clip_gradient(huge)[free], (0.0, limit, 0.0), rtol=1e-5)

    # A round patch of the ground rises under the middle of the cloth at 0.5 m per frame for 8 frames.
    model = build_cloth_model(verts, faces, pinned=np.zeros(len(verts), dtype=bool))
    patch = np.linalg.norm(model.rest[:, [0, 2]], axis=1) < 0.072
    normals = np.zeros_like(model.rest)
    normals[:, 1] = 1.0
    edges = model.edges
    substeps, rise = 4, 0.5 / 4
    for use_native in (False, True):
        cfg = SimConfig(dt=1.0 / (24 * substeps), use_native=use_native, gradient_clip=300.0)
        solver = NedoSolver(model, net, cfg)
        state = solver.create_state()
        height, worst = 0.0, 0.0
        for step in range(36 * substeps):
            moving = 8 * substeps <= step < 16 * substeps
            height += rise if moving else 0.0
            points = state.positions.copy()
            points[:, 1] = np.where(patch, height, 0.0)
            disp = np.zeros_like(points)
            disp[patch, 1] = rise if moving else 0.0
            solver.step(state, SimControl(body_points=points, body_disp=disp, body_normals=normals))
            assert np.all(np.isfinite(state.positions)), solver.backend_name
            length = np.linalg.norm(state.positions[edges[:, 1]] - state.positions[edges[:, 0]], axis=1)
            worst = max(worst, float(np.max(length / model.rest_edge_length)))
        assert worst < 10.0, (solver.backend_name, worst)
        print(f"[P1] {solver.backend_name}: gradient clip keeps overtaken cloth intact (max stretch {worst:.2f}x)")


def test_joint_body_dat_prevents_tunneling() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    c_verts, c_faces = make_grid(4, 4, size=0.4)
    c_verts[:, 1] = 0.0
    count = len(c_verts)
    rest = np.concatenate([c_verts, c_verts + np.array([3, 0, 0], dtype=np.float32)])
    pinned = np.zeros(len(rest), dtype=bool)
    pinned[count] = True
    model = build_cloth_model(rest, np.concatenate([c_faces, c_faces + count]), pinned=pinned, filter_rings=1)

    # The finite plane sweeps 40 cm in a substep, far beyond the DAT budget.
    b_prev, b_faces = make_grid(2, 2, size=1.0)
    for use_native in (False, True):
        for direction in (-1.0, 1.0):
            b_prev[:, 1] = -direction * 0.2
            b_next = b_prev.copy()
            b_next[:, 1] = direction * 0.2
            cfg = SimConfig(
                dt=1/96, gravity=0.0, iterations=6, enable_self_collision=True, enable_dat=True,
                enable_joint_body_dat=True, query_radius=0.012, use_native=use_native,
            )
            solver = NedoSolver(model, net, cfg)
            state = solver.create_state()
            solver.step(
                state,
                SimControl(
                    pin_targets=rest[pinned].copy(),
                    body_mesh_prev_verts=b_prev,
                    body_mesh_verts=b_next,
                    body_mesh_faces=b_faces,
                ),
            )
            gap = (state.positions[:count, 1] - b_next[0, 1]) * direction
            assert np.all(gap > 0.0), (solver.backend_name, direction, gap)
            np.testing.assert_allclose(state.positions[count:], rest[count:], atol=1e-3)
            np.testing.assert_array_equal(state.positions[pinned], rest[pinned])
    print("[DAT] Translating plane preserves both sides and respects its finite extent")


def test_joint_body_dat_checks_prescribed_pin_sweeps() -> None:
    weights, network_config = load_weights()
    weights["direction_head.2.weight"].fill(0)
    weights["direction_head.2.bias"].fill(0)
    network = LearnedOptimizer(weights, network_config)
    triangle = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0, 0.04]], dtype=np.float32)
    layer = triangle + np.array([0, 0.0025, 0], dtype=np.float32)
    rest = np.concatenate([triangle, layer])
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    pinned = np.array([True, True, True, False, False, False])
    model = build_cloth_model(rest, faces, pinned=pinned)
    for use_native in (False, True):
        cfg = SimConfig(
            use_native=use_native, gravity=0, iterations=1,
            enable_joint_body_dat=True, cloth_contact_stiffness=0.0,
        )
        solver = NedoSolver(model, network, cfg)
        distant_body = triangle + np.array([0, -3, 0], dtype=np.float32)
        blocked_target = triangle + np.array([0, 0.004, 0], dtype=np.float32)
        clear_target = triangle + np.array([0, -0.1, 0], dtype=np.float32)
        state = solver.create_state()
        solver.step(state, SimControl(
            pin_targets=blocked_target, body_mesh_verts=distant_body, body_mesh_faces=faces[:1],
        ))
        assert state.positions[3:, 1].min() > state.positions[:3, 1].max(), solver.backend_name
        solver.step(state, SimControl(
            pin_targets=clear_target, body_mesh_verts=distant_body, body_mesh_faces=faces[:1],
        ))
        np.testing.assert_array_equal(state.positions[pinned], clear_target)

        cfg.enable_self_collision = False
        state = solver.create_state()
        solver.step(state, SimControl(
            pin_targets=blocked_target, body_mesh_verts=layer, body_mesh_faces=faces[:1],
        ))
        assert state.positions[:3, 1].max() < layer[0, 1], solver.backend_name

        # A pin layer can clear the path for a moving collider.
        cfg.enable_self_collision = True
        carry_rest = np.concatenate([triangle, triangle + np.array([0, 0.1, 0], dtype=np.float32)])
        carry_pins = ~pinned
        carry_model = build_cloth_model(carry_rest, faces, pinned=carry_pins)
        carry_solver = NedoSolver(carry_model, network, cfg)
        carry_state = carry_solver.create_state()
        collider = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], dtype=np.float32)
        lifted = triangle + np.array([0, 0.5, 0], dtype=np.float32)
        carry_solver.step(carry_state, SimControl(
            pin_targets=lifted,
            body_mesh_prev_verts=collider + np.array([0, -0.2, 0], dtype=np.float32),
            body_mesh_verts=collider + np.array([0, 0.2, 0], dtype=np.float32),
            body_mesh_faces=faces[:1],
        ))
        assert carry_state.positions[~carry_pins, 1].min() > 0.2, solver.backend_name
        np.testing.assert_array_equal(carry_state.positions[carry_pins], lifted)

        # The same carry must stop when a stationary face blocks the cloth.
        stationary = collider + np.array([0, 0.15, 0], dtype=np.float32)
        body_previous = np.concatenate([collider + np.array([0, -0.2, 0], dtype=np.float32), stationary])
        body_next = np.concatenate([collider + np.array([0, 0.2, 0], dtype=np.float32), stationary])
        for pins_must_move in (False, True):
            cloth_model = carry_model if pins_must_move else build_cloth_model(triangle, faces[:1])
            blocked_solver = NedoSolver(cloth_model, network, cfg)
            blocked_state = blocked_solver.create_state()
            blocked_solver.step(blocked_state, SimControl(
                pin_targets=lifted if pins_must_move else None,
                body_mesh_prev_verts=body_previous, body_mesh_verts=body_next, body_mesh_faces=faces,
            ))
            assert blocked_state.positions[:3, 1].max() < stationary[0, 1], solver.backend_name
    print("[DAT] Pin sweeps preserve layer and collider separation and reach clear targets")


def test_self_collision_refreshes_after_mode_change() -> None:
    weights, network_config = load_weights()
    weights["direction_head.2.weight"].fill(0)
    weights["direction_head.2.bias"].fill(0)
    network = LearnedOptimizer(weights, network_config)
    triangle = np.array([[0, 0, 0], [0.04, 0, 0], [0, 0, 0.04]], dtype=np.float32)
    rest = np.concatenate([triangle, triangle + np.array([0, 0.0025, 0], dtype=np.float32)])
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    model = build_cloth_model(rest, faces)
    body = triangle + np.array([0, -3, 0], dtype=np.float32)
    control = SimControl(body_mesh_verts=body, body_mesh_faces=faces[:1])
    for use_native in (False, True):
        for start_with_joint_dat in (False, True):
            cfg = SimConfig(
                enable_self_collision=False, enable_joint_body_dat=start_with_joint_dat,
                use_native=use_native, initialization="inertial", gravity=0.0,
                iterations=1, cloth_contact_stiffness=0.0,
            )
            solver = NedoSolver(model, network, cfg)
            state = solver.create_state()
            solver.step(state, control)
            cfg.enable_joint_body_dat = False
            cfg.enable_self_collision = True
            # The layers would cross without DAT, within one contact snapshot's budget.
            state.velocity[3:, 1] = -0.004 / cfg.dt
            solver.step(state, control)
            gap = state.positions[3:, 1].min() - state.positions[:3, 1].max()
            assert gap > 0, (solver.backend_name, start_with_joint_dat, gap)
            assert state.joint_body_dat is None
    print("[DAT] Self-collision checks resume when the contact mode changes")


def test_swept_broad_phase_matches_exhaustive_overlap() -> None:
    rng = np.random.default_rng(74)
    points = rng.uniform(-4.0, 4.0, (129, 3)).astype(np.float32)
    starts = rng.uniform(-6.0, 6.0, (173, 3)).astype(np.float32)
    ends = starts + rng.uniform(-5.0, 5.0, starts.shape)
    lo = np.minimum(starts, ends) - 0.1
    hi = np.maximum(starts, ends) + 0.1
    vertices, faces = _query_aabb_pairs(points, points, lo, hi)
    expected = np.nonzero(np.all((lo <= points[:, None]) & (points[:, None] <= hi), axis=-1))
    np.testing.assert_array_equal(np.sort(vertices * len(lo) + faces), expected[0] * len(lo) + expected[1])
    print("[DAT] Swept broad phase matches exhaustive overlap")


def test_joint_body_dat_numpy_matches_native_euclidean_cutoff() -> None:
    """NumPy cross-contact filtering must match the native squared Euclidean AABB cutoff."""
    # Cloth triangle near (1, 0, 0); collider triangle starts at (1.0096, 0.0096, 0).
    # Each axis gap is 0.0096 < 0.012, but sqrt(0.0096^2 + 0.0096^2) = 0.01358 > 0.012.
    cloth_verts = np.array([[1.0, 0.0, 0.0], [0.9, 0.0, 0.0], [1.0, -0.1, 0.0]], dtype=np.float32)
    cloth_faces = np.array([[0, 1, 2]], dtype=np.int32)
    body_verts = np.array(
        [[1.0096, 0.0096, 0.0], [1.1096, 0.0096, 0.0], [1.0096, 0.1096, 0.0]], dtype=np.float32
    )
    body_faces = np.array([[0, 1, 2]], dtype=np.int32)
    model = build_cloth_model(cloth_verts, cloth_faces, filter_rings=1)
    jdat = JointBodyDAT(
        model.rest, model.faces, model.edges, model.vt_filter, model.ee_filter,
        body_verts, body_faces, query_radius=0.012, enable_self_collision=False,
    )
    combined = np.concatenate([cloth_verts, body_verts], axis=0)
    np_snap = jdat.detect(combined, native=None)
    assert len(np_snap.contacts.vertex_ids) == 0 and len(np_snap.contacts.edge_a) == 0

    native = get_native_backend()
    if native is not None and native.supports_surface_contacts:
        nat_snap = jdat.detect(combined, native=native)
        assert len(nat_snap.contacts.vertex_ids) == 0 and len(nat_snap.contacts.edge_a) == 0

        # Shift collider inside Euclidean cutoff (gap = (0.007, 0.007, 0) -> dist 0.0099 < 0.012)
        body_close = body_verts - np.array([0.0026, 0.0026, 0.0], dtype=np.float32)
        comb_close = np.concatenate([cloth_verts, body_close], axis=0)
        np_close = jdat.detect(comb_close, native=None).contacts
        nat_close = jdat.detect(comb_close, native=native).contacts
        assert set(zip(np_close.vertex_ids.tolist(), np_close.face_ids.tolist())) == set(
            zip(nat_close.vertex_ids.tolist(), nat_close.face_ids.tolist())
        )
        assert set(zip(np_close.edge_a.tolist(), np_close.edge_b.tolist())) == set(
            zip(nat_close.edge_a.tolist(), nat_close.edge_b.tolist())
        )
        assert len(np_close.vertex_ids) > 0 and len(np_close.edge_a) > 0

        # Exact float32 boundary cutoff (0.007^2 differs between float64->float32 and float32*float32)
        body_exact = cloth_verts.copy()
        body_exact[:, 1] += np.float32(0.007)
        jdat_exact = JointBodyDAT(
            model.rest, model.faces, model.edges, model.vt_filter, model.ee_filter,
            body_exact, body_faces, query_radius=0.007, enable_self_collision=False,
        )
        comb_exact = np.concatenate([cloth_verts, body_exact], axis=0)
        np_exact = jdat_exact.detect(comb_exact, native=None).contacts
        nat_exact = jdat_exact.detect(comb_exact, native=native).contacts
        assert len(np_exact.vertex_ids) > 0 and len(np_exact.edge_a) > 0
        assert set(zip(np_exact.vertex_ids.tolist(), np_exact.face_ids.tolist())) == set(
            zip(nat_exact.vertex_ids.tolist(), nat_exact.face_ids.tolist())
        )
        assert set(zip(np_exact.edge_a.tolist(), np_exact.edge_b.tolist())) == set(
            zip(nat_exact.edge_a.tolist(), nat_exact.edge_b.tolist())
        )
    print("[DAT] NumPy cross-contact detection matches native squared Euclidean AABB cutoff")


def test_joint_body_dat_preserves_swept_cloth_layers() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    cloth, faces = make_grid(4, 4, size=0.4)
    body_start, body_faces = make_grid(2, 2, size=1.0)
    count = len(cloth)
    for use_native in (False, True):
        for direction in (-1.0, 1.0):
            body_start[:, 1] = -direction * 0.25
            body_end = body_start.copy()
            body_end[:, 1] = direction * 0.25
            for top_height in (0.125, 0.250002):
                rest = np.concatenate([cloth, cloth])
                rest[:count, 1] = 0.0
                rest[count:, 1] = direction * top_height
                model = build_cloth_model(rest, np.concatenate([faces, faces + count]), filter_rings=1)
                cfg = SimConfig(
                    dt=1/96, gravity=0.0, iterations=6, enable_self_collision=True, enable_dat=True,
                    enable_joint_body_dat=True, query_radius=0.012, use_native=use_native,
                )
                solver = NedoSolver(model, net, cfg)
                state = solver.create_state()
                solver.step(state, SimControl(
                    body_mesh_prev_verts=body_start, body_mesh_verts=body_end, body_mesh_faces=body_faces,
                ))
                layers = [
                    NedoSolver(build_cloth_model(vertices, faces, filter_rings=1), net, cfg)
                    for vertices in (rest[:count], rest[count:])
                ]
                states = [layer.create_state() for layer in layers]
                group = CoupledSolverGroup(layers)
                group.step(
                    states, [SimControl(), SimControl()], cfg,
                    body_mesh=(body_start, body_end, body_faces),
                )
                for result in (state.positions, np.concatenate([st.positions for st in states])):
                    lower = result[:count, 1] * direction
                    upper = result[count:, 1] * direction
                    assert lower.min() > 0.25 and upper.min() > lower.max(), (
                        solver.backend_name, direction, top_height, lower, upper,
                    )
    print("[DAT] Fast collider sweeps preserve cloth order and a positive gap")


def test_cloth_first_guess_leaves_swept_collider_planes() -> None:
    """Cloth starts a solve outside a collider plane that was carried past it during the substep."""
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(7, 7, size=0.3)
    verts[:, 1] = 0.002
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[0] = True
    model = build_cloth_model(verts, faces, pinned=pinned)
    free = ~model.pinned
    # The ground under the cloth has risen 5 cm in this substep.
    points = model.rest.copy()
    points[:, 1] = 0.05
    normals = np.zeros_like(points)
    normals[:, 1] = 1.0
    disp = np.zeros_like(points)
    disp[:, 1] = 0.05
    pin_targets = model.rest[model.pinned].copy()
    control = SimControl(pin_targets=pin_targets, body_points=points, body_disp=disp, body_normals=normals)

    for stiffness in (2000.0, 0.0):
        solver = NedoSolver(model, net, SimConfig(dt=1.0 / 96.0, use_native=False, body_contact_stiffness=stiffness))
        _, target = solver._predict(solver.create_state(), control)
        if stiffness > 0.0:
            assert float(target[free, 1].min()) >= 0.05 - 1e-6, float(target[free, 1].min())
        else:
            assert float(target[free, 1].max()) < 0.05
        np.testing.assert_array_equal(target[model.pinned], pin_targets)

    # Two planes through the origin: leaving the second must not put a vertex back behind the first.
    solver = NedoSolver(model, net, SimConfig(dt=1.0 / 96.0, use_native=False))
    plane_normals = np.array([(1.0, 0.0, 0.0), (-0.6, 0.8, 0.0)], dtype=np.float32)
    count = len(model.rest)
    two = SimControl(
        body_points=np.zeros((count, 2, 3), dtype=np.float32),
        body_disp=np.zeros((count, 2, 3), dtype=np.float32),
        body_normals=np.broadcast_to(plane_normals, (count, 2, 3)).copy(),
    )
    positions = np.tile(np.array([(-0.01, -0.02, 0.0)], dtype=np.float32), (count, 1))
    solver._project_softbody_contacts(positions, two, include_cloth=True)
    gaps = positions[free] @ plane_normals.T
    assert float(gaps.min()) >= -1e-4, float(gaps.min())
    # Harder plane sets that all admit the origin: a 5.7 degree wedge, three nearly dependent planes, and
    # five planes with the vertex 9 cm outside them. The passes are bounded, so a gap may remain, but no
    # vertex ends farther behind a plane than it started, or farther from the origin than it started.
    cases = [
        ([(1.0, 0.0, 0.0), (-0.995, np.sqrt(0.009975), 0.0)], (0.0, 0.0), (-0.01, -0.02, 0.0)),
        ([(1.0, 0.1, 0.0), (0.8, 0.2, 0.001), (-1.0, 0.1, 0.0)], (0.0, -0.001, 0.0), (0.0, -0.02, 0.0)),
        ([
            (0.0065472279, 0.2276088691, -0.9737306283),
            (0.9044289024, -0.3943470399, 0.1627844362),
            (-0.7148035541, 0.0923124159, 0.6932058114),
            (-0.3970361498, -0.6173033755, 0.6791898397),
            (0.4890404724, -0.8719031808, 0.0249851893),
        ], (-0.0059889648, -0.0200311768, -0.0167134021, -0.0272158728, -0.0091474382), (0.0904346848, 0.0852416505, 0.0671413823)),
    ]
    for case_normals, offsets, origin in cases:
        unit = np.array(case_normals, dtype=np.float64)
        unit = (unit / np.linalg.norm(unit, axis=1, keepdims=True)).astype(np.float32)
        plane_points = np.array(offsets, dtype=np.float32)[:, None] * unit
        control = SimControl(
            body_points=np.broadcast_to(plane_points, (count, len(unit), 3)).copy(),
            body_disp=np.zeros((count, len(unit), 3), dtype=np.float32),
            body_normals=np.broadcast_to(unit, (count, len(unit), 3)).copy(),
        )
        start = np.tile(np.array([origin], dtype=np.float32), (count, 1))
        positions = start.copy()
        solver._project_softbody_contacts(positions, control, include_cloth=True)
        gap = lambda at: np.einsum("nkj,kj->nk", at[:, None, :] - plane_points, unit).min(axis=1)
        assert np.all(gap(positions[free]) >= gap(start[free]) - 1e-6)
        assert np.all(np.linalg.norm(positions[free], axis=1) <= np.linalg.norm(start[free], axis=1) + 1e-6)
        np.testing.assert_array_equal(positions[model.pinned], start[model.pinned])
    print("[P1] Cloth first guess leaves swept collider planes; pins and disabled contact keep theirs")


def test_coupled_heterogeneous_cloth_and_softbody() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)

    # Layer 1: stiff cotton sheet, pinned corners
    v1, f1 = make_grid(6, 6, size=0.4)
    v1[:, 1] = 0.30
    p1 = np.zeros(len(v1), dtype=bool)
    p1[[0, 5, 30, 35]] = True
    m1 = build_cloth_model(v1, f1, pinned=p1, filter_rings=1)
    s1 = NedoSolver(m1, net, SimConfig(dt=1/240, density=0.35, tri_ke=30.0, tri_ka=60.0, iterations=6))

    # Layer 2: light silk sheet above Layer 1
    v2, f2 = make_grid(6, 6, size=0.35)
    v2[:, 1] = 0.33
    m2 = build_cloth_model(v2, f2, filter_rings=1)
    s2 = NedoSolver(m2, net, SimConfig(dt=1/240, density=0.08, tri_ke=6.0, tri_ka=12.0, iterations=6))

    # Volumetric Soft Body cube resting below, dropped onto silk or above floor
    tv, tc = make_unit_cube_tets()
    tv[:, 0] -= 0.125
    tv[:, 2] -= 0.125
    tv[:, 1] += 0.38
    tm = build_tet_model(tv, tc, filter_rings=1)
    s3 = NedoSolver(tm, net, SimConfig(dt=1/240, young_modulus=60000.0, poisson_ratio=0.4, iterations=6))

    scene_cfg = SimConfig(
        dt=1/240, iterations=6, enable_self_collision=True, enable_dat=True,
        cloth_contact_radius=0.004, cloth_contact_stiffness=2000.0, query_radius=0.02,
    )
    group = CoupledSolverGroup([s1, s2, s3])
    states = [s1.create_state(), s2.create_state(), s3.create_state()]
    ctrls = [SimControl(pin_targets=v1[p1].copy()), SimControl(), SimControl()]

    for _ in range(25):
        group.step(states, ctrls, scene_cfg)

    for st in states:
        assert np.all(np.isfinite(st.positions))
    assert float(states[1].positions[:, 1].mean()) > float(states[0].positions[:, 1].mean())
    assert float(states[2].positions[:, 1].mean()) > float(states[1].positions[:, 1].mean())
    print(
        f"[v1.4] Coupled Cotton/Silk/SoftBody mean Y: "
        f"{states[0].positions[:,1].mean():.4f} < {states[1].positions[:,1].mean():.4f} < {states[2].positions[:,1].mean():.4f}"
    )


def test_morton_reordering_parity() -> None:
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    verts, faces = make_grid(8, 8, size=0.5)
    pinned = np.zeros(len(verts), dtype=bool)
    pinned[[0, 7, 56, 63]] = True

    m_plain = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1, use_morton=False)
    m_mort = build_cloth_model(verts, faces, pinned=pinned, filter_rings=1, use_morton=True)
    assert m_mort.vertex_inv_perm is not None

    cfg = SimConfig(dt=1/240, iterations=6, enable_self_collision=False)
    s_plain = NedoSolver(m_plain, net, cfg)
    s_mort = NedoSolver(m_mort, net, cfg)
    st_plain = s_plain.create_state()
    st_mort = s_mort.create_state()
    c_plain = SimControl(pin_targets=verts[pinned].copy())
    c_mort = SimControl(pin_targets=m_mort.rest[m_mort.pinned].copy())

    for _ in range(10):
        s_plain.step(st_plain, c_plain)
        s_mort.step(st_mort, c_mort)

    unperm = st_mort.positions[m_mort.vertex_inv_perm]
    diff = float(np.max(np.abs(st_plain.positions - unperm)))
    print(f"[v1.4] Morton reordering max_diff = {diff:.2e}")
    assert diff < 1e-4, f"Morton reordering mismatch: {diff}"


def test_pc2_point_cache_roundtrip() -> None:
    import tempfile
    rng = np.random.default_rng(19)
    frames = rng.normal(0.0, 1.0, (5, 32, 3)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_cloth.pc2"
        with PC2Writer(p, num_points=32, start_frame=10.0) as writer:
            for f in frames[:3]:
                writer.write_frame(f)
        meta, loaded = read_pc2(p)
        assert meta["num_samples"] == 3 and meta["num_points"] == 32 and meta["start_frame"] == 10.0
        assert np.max(np.abs(loaded - frames[:3])) == 0.0
    print("[v1.4] PC2 Point Cache write/read roundtrip OK")


def test_numpy_dat_finds_oversized_edge_in_both_orders() -> None:
    verts = np.array([
        [-0.014, 0.001, 0], [0.014, 0.001, 0], [0, 0.02, 0],
        [0, 0, -0.4], [0, 0, 0.4], [0.02, -0.02, 0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    edges = np.array([[0, 1], [3, 4]], dtype=np.int32)
    empty_filter = np.empty(0, dtype=np.int64)
    radius = 0.02
    proposed = verts.copy()
    proposed[:2, 1] -= 0.005

    for order in (edges.copy(), edges[::-1].copy()):
        pairs = detect_self_contacts_numpy(verts, faces, order, empty_filter, empty_filter, radius)
        assert pairs.edge_a.tolist() == [0]
        assert pairs.edge_b.tolist() == [1]
        # Isolate EE truncation from the VT candidates for this crossing.
        no_vt = np.empty(0, dtype=np.int32)
        snap = ContactSnapshot(verts, ContactPairs(no_vt, no_vt, pairs.edge_a, pairs.edge_b))
        projected, _ = dat_project_numpy(snap, proposed, verts, faces, order, radius)
        assert float(projected[:2, 1].min()) > float(projected[3:5, 1].max())


def test_ee_short_edge_crossing_and_dat_parity() -> None:
    native = get_native_backend()
    assert native is not None, "Native C99 library must be built"

    # Two orthogonal 3.5 cm edges: a * e ~= 1.5e-6 < 1e-5 (caught old denom > eps bug)
    a0 = np.array([[-0.0175, 0.0005, 0.0]], dtype=np.float32)
    a1 = np.array([[0.0175, 0.0005, 0.0]], dtype=np.float32)
    b0 = np.array([[0.0, 0.0, -0.0175]], dtype=np.float32)
    b1 = np.array([[0.0, 0.0, 0.0175]], dtype=np.float32)
    s, t = closest_point_edge_edge_batch(a0, a1, b0, b1, eps=1e-5)
    assert abs(float(s[0]) - 0.5) < 1e-4 and abs(float(t[0]) - 0.5) < 1e-4, (
        f"Short-edge closest point regressed to ({s[0]}, {t[0]})"
    )

    # 1) EE DAT crossing test (0.5 mm initial separation, 5 mm proposed crossing)
    verts = np.array([
        a0[0], a1[0], b0[0], b1[0],
        [0.0, 0.02, 0.0], [0.0, -0.02, 0.0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 4], [2, 3, 5]], dtype=np.int32)
    edges = np.array([[0, 1], [2, 3]], dtype=np.int32)
    empty_i32 = np.empty(0, dtype=np.int32)
    pairs = ContactPairs(empty_i32, empty_i32, np.array([0], dtype=np.int32), np.array([1], dtype=np.int32))
    snap = ContactSnapshot(verts.copy(), pairs)

    proposed = verts.copy()
    proposed[0:2, 1] -= 0.005
    p_np, r_np = dat_project_numpy(snap, proposed, verts, faces, edges, query_radius=0.02, gamma=0.85)
    p_c, r_c = native.dat_project(snap, proposed, verts, faces, edges, query_radius=0.02, gamma=0.85)
    diff = float(np.max(np.abs(p_np - p_c)))
    assert diff < 1e-4, f"Short-edge EE DAT C vs NumPy mismatch: {diff}"
    assert r_np == r_c
    assert float(p_c[0:2, 1].min()) > float(p_c[2:4, 1].max()), "Short-edge EE DAT allowed crossing!"

    # 2) Sub-epsilon (5e-7 m < 2*eps) gap -> s0 < 0 freeze must block deeper motion
    verts_eps = verts.copy()
    verts_eps[0:2, 1] = 5.0e-7
    snap_eps = ContactSnapshot(verts_eps.copy(), pairs)
    prop_eps = verts_eps.copy()
    prop_eps[0:2, 1] -= 0.002
    pe_np, _ = dat_project_numpy(snap_eps, prop_eps, verts_eps, faces, edges, query_radius=0.02, gamma=0.85)
    pe_c, _ = native.dat_project(snap_eps, prop_eps, verts_eps, faces, edges, query_radius=0.02, gamma=0.85)
    diff_eps = float(np.max(np.abs(pe_np - pe_c)))
    assert diff_eps < 1e-6, f"Sub-eps freeze C vs NumPy mismatch: {diff_eps}"
    assert float(pe_c[0:2, 1].min()) >= float(pe_c[2:4, 1].max()), "s0 < 0 freeze failed to stop sub-eps crossing!"
    print(f"[P1] Short-edge EE closest/DAT parity OK (s={s[0]:.3f}, t={t[0]:.3f}, diff={diff:.2e})")


def test_per_component_scaling_decouples_islands() -> None:
    """Two disconnected cloth islands must evolve identically to solo runs under scale_scope='component'."""
    w, c = load_weights()
    net = LearnedOptimizer(w, c)
    v_a, f_a = make_grid(6, 6, size=0.4)
    v_b, f_b = make_grid(6, 6, size=0.4)
    v_b[:, 0] += 2.0  # Far apart so zero interaction
    n_a = len(v_a)

    # Island B solo reference (pinned at two corners)
    pin_b = np.zeros(len(v_b), dtype=bool)
    pin_b[[0, 5]] = True
    model_b = build_cloth_model(v_b, f_b, pinned=pin_b, filter_rings=1)

    # Combined disconnected mesh: island A pinned and stretched violently, island B same as solo
    verts = np.concatenate([v_a, v_b], axis=0)
    faces = np.concatenate([f_a, f_b + n_a], axis=0)
    pin_ab = np.zeros(len(verts), dtype=bool)
    pin_ab[:6] = True
    pin_ab[n_a - 6:n_a] = True
    pin_ab[n_a + 0] = True
    pin_ab[n_a + 5] = True
    model_ab = build_cloth_model(verts, faces, pinned=pin_ab, filter_rings=1)

    pin_targets_b = v_b[pin_b].copy()
    pin_targets_ab_calm = verts[pin_ab].copy()
    pin_targets_ab = verts[pin_ab].copy()
    # Pull one side of island A aggressively to create large gradients on component 0
    pin_targets_ab[6:12, 0] += 0.35

    for use_native in (False, True):
        cfg_solo = SimConfig(
            dt=1 / 240, iterations=6, enable_self_collision=False,
            use_native=use_native, scale_scope="global",
        )
        slv_solo = NedoSolver(model_b, net, cfg_solo)
        st_solo = slv_solo.create_state()
        for _ in range(10):
            slv_solo.step(st_solo, SimControl(pin_targets=pin_targets_b))

        cfg_comp = SimConfig(
            dt=1 / 240, iterations=6, enable_self_collision=False,
            use_native=use_native, scale_scope="component",
        )
        slv_comp = NedoSolver(model_ab, net, cfg_comp)
        assert slv_comp.graph.num_components == 2
        st_comp = slv_comp.create_state()
        assert st_comp.history.log_scale.shape == (2, 3)
        for _ in range(10):
            slv_comp.step(st_comp, SimControl(pin_targets=pin_targets_ab))

        slv_comp_calm = NedoSolver(model_ab, net, cfg_comp)
        st_comp_calm = slv_comp_calm.create_state()
        for _ in range(10):
            slv_comp_calm.step(st_comp_calm, SimControl(pin_targets=pin_targets_ab_calm))

        # Same-shape A/B check proves zero cross-component leakage down to float32 precision
        diff_invariance = float(np.max(np.abs(st_comp.positions[n_a:] - st_comp_calm.positions[n_a:])))
        assert diff_invariance < 1e-6, (
            f"{slv_comp.backend_name}: perturbing island A altered island B (diff={diff_invariance:.2e})"
        )
        # Solo-mesh comparison (allows tiny BLAS M=36 vs M=72 GEMM rounding drift over 60 iters)
        diff_comp = float(np.max(np.abs(st_comp.positions[n_a:] - st_solo.positions)))
        assert diff_comp < 5e-5, (
            f"{slv_comp.backend_name}: component scope diverged from solo island B (diff={diff_comp:.2e})"
        )

        # Compare with global scope to confirm island A actually perturbs island B when coupled globally
        cfg_glob = SimConfig(
            dt=1 / 240, iterations=6, enable_self_collision=False,
            use_native=use_native, scale_scope="global",
        )
        slv_glob = NedoSolver(model_ab, net, cfg_glob)
        st_glob = slv_glob.create_state()
        for _ in range(10):
            slv_glob.step(st_glob, SimControl(pin_targets=pin_targets_ab))
        diff_glob = float(np.max(np.abs(st_glob.positions[n_a:] - st_solo.positions)))
        assert diff_glob > 1e-3 and diff_glob > diff_comp * 20.0, (
            f"Expected global scope to couple islands, got diff_glob={diff_glob:.2e}, diff_comp={diff_comp:.2e}"
        )

        # Live scale_scope toggling mid-simulation: global -> component -> global
        slv_glob.config.scale_scope = "component"
        slv_glob.step(st_glob, SimControl(pin_targets=pin_targets_ab))
        assert st_glob.history.log_scale.shape == (2, 3)
        assert np.all(np.isfinite(st_glob.positions))
        slv_glob.config.scale_scope = "global"
        slv_glob.step(st_glob, SimControl(pin_targets=pin_targets_ab))
        assert st_glob.history.log_scale.shape == (1, 3)
        assert np.all(np.isfinite(st_glob.positions))

        # Per-component gradient clipping must isolate each island's median (excluding pins & zeros)
        clip_slv = NedoSolver(
            model_ab, net,
            SimConfig(use_native=use_native, scale_scope="component", gradient_clip=10.0),
        )
        g_clip = np.zeros((len(verts), 3), dtype=np.float32)
        g_clip[:n_a, 1] = 100.0  # Island A has median 100
        g_clip[n_a:, 1] = 1.0    # Island B has median 1 -> clip limit = 10
        g_clip[n_a + 10, 1] = 50.0  # Outlier on island B (> 10, would be unclipped under global median)
        g_clip[n_a + 11] = 0.0      # Zero-norm vertex excluded from island B median
        clipped = clip_slv._clip_gradient(g_clip.copy())
        np.testing.assert_allclose(clipped[n_a + 10], (0.0, 10.0, 0.0), rtol=1e-5)
        np.testing.assert_allclose(clipped[10], (0.0, 100.0, 0.0), rtol=1e-5)

        print(
            f"[Scaling] {slv_comp.backend_name}: A->B leak={diff_invariance:.2e}, "
            f"vs solo={diff_comp:.2e} (global coupling={diff_glob:.2e}), live toggle & clip OK"
        )


if __name__ == "__main__":
    test_collision_and_dat_c_vs_numpy_parity()
    test_numpy_dat_finds_oversized_edge_in_both_orders()
    test_ee_short_edge_crossing_and_dat_parity()
    test_multilayer_cloth_non_crossing()
    test_stitching_pulls_panels_together()
    test_softbody_and_plasticity()
    test_softbody_impact_projection()
    test_optimizer_step_scale_stays_bounded()
    test_tearing_deactivates_overstretched_faces()
    test_stitched_cloth_with_self_collision_and_dat()
    test_cloth_stretch_and_crease_plasticity()
    test_gradient_clip_bounds_outliers_and_keeps_overtaken_cloth_intact()
    test_joint_body_dat_prevents_tunneling()
    test_joint_body_dat_checks_prescribed_pin_sweeps()
    test_self_collision_refreshes_after_mode_change()
    test_swept_broad_phase_matches_exhaustive_overlap()
    test_joint_body_dat_numpy_matches_native_euclidean_cutoff()
    test_joint_body_dat_preserves_swept_cloth_layers()
    test_cloth_first_guess_leaves_swept_collider_planes()
    test_coupled_heterogeneous_cloth_and_softbody()
    test_morton_reordering_parity()
    test_pc2_point_cache_roundtrip()
    test_per_component_scaling_decouples_islands()
    print("\nALL P1 PHYSICS REGRESSION TESTS PASSED!")
