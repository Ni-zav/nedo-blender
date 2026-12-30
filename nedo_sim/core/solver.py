"""NeDO Iterative Implicit Euler Solver with optional Native C99/Accelerate backend."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable

import numpy as np

from .collision import (
    ContactPairs,
    ContactSnapshot,
    CoupledSurfaceContacts,
    JointBodyDAT,
    cloth_contact_gradient_numpy,
    dat_project_numpy,
    detect_self_contacts_numpy,
)
from .energies import (
    _wrap_pi,
    attachment_gradient_numpy,
    cloth_bending_gradient_numpy,
    cloth_stretching_gradient_numpy,
    lame_parameters,
    stitch_gradient_numpy,
    stretching_coefficients,
    tet_elasticity_gradient_numpy,
    vertex_gradient_numpy,
)
from .geometry import ClothModel, TetModel, compute_dihedral_angles
from .network import History, LearnedOptimizer, MeshGraph


@dataclass
class SimConfig:
    # Material (Cloth)
    density: float = 0.2
    tri_ke: float = 10.0
    tri_ka: float = 20.0
    edge_ke: float = 1e-3
    friction: float = 0.6
    cloth_friction: float = 0.6

    # Material (Volumetric Soft Body)
    tet_density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    lame_shift: bool = True

    # Physics
    dt: float = 1.0 / 120.0
    gravity: float = 9.81
    gravity_dir: tuple[float, float, float] = (0.0, -1.0, 0.0)  # Y-up internal
    damping_rate: float = 0.5
    wind_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_strength: float = 0.0

    # Collisions
    body_contact_radius: float = 0.004
    body_contact_stiffness: float = 2000.0
    enable_self_collision: bool = True
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01

    # Constraints
    stitch_stiffness: float = 10.0
    attachment_stiffness: float = 500.0
    preserve_rest_angles: bool = False

    # Plasticity & Tearing
    enable_plasticity: bool = False
    plastic_yield: float = 0.15
    plastic_rate: float = 0.1
    enable_tearing: bool = False
    tear_threshold: float = 2.2

    # Solver
    iterations: int = 8
    enable_dat: bool = True
    enable_joint_body_dat: bool = False
    joint_pair_contact_stiffness: float = 1000.0
    query_radius: float = 0.012
    dat_gamma: float = 0.85
    reuse_contacts: bool = True
    initialization: str = "adaptive"  # adaptive | inertial | gravity
    edge_eps: float = 1e-5
    use_native: bool = True
    gradient_clip: float = 0.0  # clip vertex gradient norms at this multiple of their median (0 = off)
    inference_device: str = "CPU"
    scale_scope: str = "global"  # global | component

    def __post_init__(self) -> None:
        if self.scale_scope not in ("global", "component"):
            raise ValueError(f"Unknown scale_scope: {self.scale_scope!r}")


@dataclass
class SimControl:
    pin_targets: np.ndarray | None = None        # (P, 3) float32
    body_points: np.ndarray | None = None        # (N, K, 3) or (N, 3) float32
    body_disp: np.ndarray | None = None          # (N, K, 3) or (N, 3) float32
    body_normals: np.ndarray | None = None       # (N, K, 3) or (N, 3) float32
    attachment_ids: np.ndarray | None = None     # (A,) int32
    attachment_targets: np.ndarray | None = None # (A, 3) float32
    body_mesh_verts: np.ndarray | None = None    # (Nb, 3) float32 (target body mesh for JointBodyDAT)
    body_mesh_prev_verts: np.ndarray | None = None  # (Nb, 3) float32
    body_mesh_faces: np.ndarray | None = None    # (Fb, 3) int32


@dataclass
class SimState:
    positions: np.ndarray
    velocity: np.ndarray
    previous_velocity: np.ndarray | None = None
    history: History | None = None
    collision_snapshot: ContactSnapshot | None = None
    frame: int = 0
    active_faces: np.ndarray | None = None  # For tearing
    dm_inv_runtime: np.ndarray | None = None  # For plasticity
    rest_angles_runtime: np.ndarray | None = None  # For cloth crease plasticity / rest angles
    joint_body_dat: JointBodyDAT | None = None
    last_step_ms: float = 0.0
    max_edge_ratio: float = 1.0


class NedoSolver:
    """Iterative Neural Deformable Optimizer solver (Cloth & Volumetric Soft Body)."""

    def __init__(
        self,
        model: ClothModel | TetModel,
        network: LearnedOptimizer,
        config: SimConfig | None = None,
    ):
        self.model = model
        self.network = network
        self.config = config or SimConfig()
        self.is_volumetric = isinstance(model, TetModel)

        self.pin_indices = np.nonzero(model.pinned)[0].astype(np.int32)
        self.has_pins = len(self.pin_indices) > 0

        g_edges = model.graph_edges if self.is_volumetric else model.edges
        self._graph_global = MeshGraph.build(g_edges, len(model.rest))
        self._graph_comp: MeshGraph | None = None
        # No single optimizer iteration should move a vertex farther than the object's own size.
        extent = float(np.linalg.norm(np.ptp(model.rest, axis=0))) if len(model.rest) else 0.0
        self._global_extent = extent
        self._global_max_log_scale: np.float32 | None = (
            np.float32(math.log(extent)) if extent > 0.0 else None
        )
        self._comp_max_log_scale: np.ndarray | None = None
        self._scale_scope_applied: str | None = None
        self.graph = self._graph_global
        self._max_log_scale: np.float32 | np.ndarray | None = self._global_max_log_scale
        self._sync_scale_scope()

        # Precompute masses and bending weights
        self._update_derived_material()

        # Pre-allocate scratch buffers
        n = len(model.rest)
        self._grad_buf = np.zeros((n, 3), dtype=np.float32)
        self._pinned_u8 = np.ascontiguousarray(model.pinned, dtype=np.uint8)
        self._g_vec_key: tuple[tuple[float, ...], float] | None = None
        self._g_vec = np.zeros(3, dtype=np.float32)

        from .native_bridge import get_native_backend
        self._native = get_native_backend()
        self._encoder = None
        self._encoder_key = None
        self.device_warning = ""

        self._empty_pairs = ContactPairs(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    @property
    def backend_name(self) -> str:
        if self._encoder is not None and self.config.use_native:
            return self._encoder.name + " + CPU physics"
        if self._native is not None and self.config.use_native:
            return self._native.name
        from .native_bridge import numpy_backend_label
        return numpy_backend_label()

    def _sync_scale_scope(self) -> None:
        scope = self.config.scale_scope
        if scope not in ("global", "component"):
            raise ValueError(f"Unknown scale_scope: {scope!r}")
        if scope == self._scale_scope_applied:
            return
        if scope == "component":
            if self._graph_comp is None:
                self._graph_comp = self._graph_global.with_components()
                if self._graph_comp.component_ids is not None and self._graph_comp.num_components > 1:
                    n_comp = self._graph_comp.num_components
                    cids = self._graph_comp.component_ids
                    rest = self.model.rest
                    lo = np.full((n_comp, 3), np.inf, dtype=np.float64)
                    hi = np.full((n_comp, 3), -np.inf, dtype=np.float64)
                    np.minimum.at(lo, cids, rest)
                    np.maximum.at(hi, cids, rest)
                    extents = np.linalg.norm(np.maximum(hi - lo, 0.0), axis=-1)
                    if self._global_extent > 0.0:
                        extents = np.where(extents > 0.0, extents, self._global_extent)
                    ceilings = np.where(extents > 0.0, np.log(np.maximum(extents, 1e-30)), np.inf)
                    self._comp_max_log_scale = ceilings[:, None].astype(np.float32)
            self.graph = self._graph_comp
            self._max_log_scale = (
                self._comp_max_log_scale
                if self._graph_comp.num_components > 1
                else self._global_max_log_scale
            )
        else:
            self.graph = self._graph_global
            self._max_log_scale = self._global_max_log_scale
        self._scale_scope_applied = scope

    def ensure_history(self, num_vertices: int, history: History | None) -> History:
        n_comp = self.graph.num_components
        if history is None:
            return self.network.initial_history(num_vertices, components=n_comp)
        cur_comp = int(history.log_scale.shape[0])
        if cur_comp == n_comp:
            return history
        if cur_comp == 1 and n_comp > 1:
            expanded = np.ascontiguousarray(
                np.broadcast_to(history.log_scale, (n_comp, 3)), dtype=np.float32
            )
            return History(history.last_gradient, history.last_update, expanded)
        if cur_comp > 1 and n_comp == 1:
            reduced = np.ascontiguousarray(
                history.log_scale.mean(axis=0, keepdims=True), dtype=np.float32
            )
            return History(history.last_gradient, history.last_update, reduced)
        raise ValueError(f"history.log_scale has {cur_comp} components, expected {n_comp}")

    def _cpu_forward(self, grad, history, native):
        if native is not None and native.supports_network(self.network):
            return native.network_forward(self.network, grad, history, self.model.pinned,
                                          self.graph, pinned_u8=self._pinned_u8)
        return self.network.forward(grad, history, self.model.pinned, self.graph)

    def _gpu_forward(self, grad, history, native):
        comp_ids = self.graph.component_ids
        n_comp = self.graph.num_components
        use_comp = comp_ids is not None and n_comp > 1
        if (
            native is not None
            and hasattr(native.lib, "network_features")
            and (not use_comp or native.supports_component_scaling)
        ):
            features = np.empty((len(grad), 9), dtype=np.float32)
            raw = np.empty_like(grad)
            io_tuple = (
                grad, history.last_gradient, history.last_update, history.log_scale,
                self._pinned_u8, raw, features,
            )
            if use_comp:
                native.lib.network_features(len(grad), io_tuple, n_comp, comp_ids)
            else:
                native.lib.network_features(len(grad), io_tuple)
        else:
            features, raw = self.network.node_features(
                grad, history, self.model.pinned,
                component_ids=comp_ids, num_components=n_comp,
            )
        update, result = self.network.finish(
            raw, history, *self._encoder.encode(features), component_ids=comp_ids
        )
        if not np.isfinite(update).all() or not np.isfinite(result.log_scale).all():
            raise FloatingPointError("Non-finite GPU result")
        return update, result

    def _select_auto(self, grad, history, native):
        # Warm up lazy GPU pipelines before measuring. Both paths read the same
        # history without advancing the simulation. Keep the decision per mesh.
        gpu = self._gpu_forward(grad, history, native)
        cpu = self._cpu_forward(grad, history, native)
        scale = np.exp(cpu[1].log_scale)
        if self.graph.component_ids is not None and len(scale) > 1:
            scale = scale[self.graph.component_ids]
        if (not np.allclose(cpu[1].log_scale, gpu[1].log_scale, atol=2e-4, rtol=0)
                or not np.all(np.abs(cpu[0] - gpu[0]) <= scale * 1e-3)):
            raise ArithmeticError("GPU prediction differs from CPU")
        timings = []
        for _ in range(3):
            start = time.perf_counter()
            gpu = self._gpu_forward(grad, history, native)
            middle = time.perf_counter()
            cpu = self._cpu_forward(grad, history, native)
            timings.append((middle - start, time.perf_counter() - middle))
        gpu_time, self._cpu_time = np.median(timings, axis=0)
        self._slow_predictions = 0
        if gpu_time >= self._cpu_time:
            self._encoder = None
            return cpu
        return gpu

    def _forward(self, grad, history, native):
        # A device failure must leave the input history intact for the CPU retry.
        device = self.config.inference_device if self.config.use_native else "CPU"
        key = (device, self.network, id(self.graph))
        try:
            if key != self._encoder_key:
                from .gpu import create_encoder
                self._encoder_key = key
                self.device_warning = ""
                self._encoder = create_encoder(device, self.network, self.graph, native)
                if device == "AUTO" and self._encoder is not None:
                    return self._select_auto(grad, history, native)
            if self._encoder is not None:
                if device != "AUTO":
                    return self._gpu_forward(grad, history, native)
                # A short calibration can miss sustained thermal throttling.
                start = time.perf_counter()
                result = self._gpu_forward(grad, history, native)
                elapsed = time.perf_counter() - start
                self._slow_predictions = self._slow_predictions + 1 if elapsed > self._cpu_time else 0
                if self._slow_predictions >= 8:
                    # Avoid repeated full calibration during a long bake.
                    self._encoder = None
                return result
        except Exception as exc:
            self._encoder = None
            self.device_warning = f"{device} fell back to CPU: {exc}"
        return self._cpu_forward(grad, history, native)

    def _update_derived_material(self) -> None:
        cfg = self.config
        if self.is_volumetric:
            self.vertex_mass = np.ascontiguousarray(
                self.model.vertex_volume * cfg.tet_density, dtype=np.float32
            )
            self.bending_weight = np.empty(0, dtype=np.float32)
            self._face_mu = None
            self._face_bulk = None
            self._face_slope = None
        else:
            vm = self.model.vertex_area * cfg.density
            if self.model.vertex_density_scale is not None:
                vm = vm * self.model.vertex_density_scale
            self.vertex_mass = np.ascontiguousarray(vm, dtype=np.float32)

            bw = self.model.hinge_length * cfg.edge_ke
            if self.model.hinge_edge_ke_scale is not None:
                bw = bw * self.model.hinge_edge_ke_scale
            self.bending_weight = np.ascontiguousarray(bw, dtype=np.float32)

            if self.model.face_tri_ke_scale is not None or self.model.face_tri_ka_scale is not None:
                ke = (
                    np.float32(cfg.tri_ke) * self.model.face_tri_ke_scale
                    if self.model.face_tri_ke_scale is not None
                    else np.full(len(self.model.faces), cfg.tri_ke, dtype=np.float32)
                )
                ka = (
                    np.float32(cfg.tri_ka) * self.model.face_tri_ka_scale
                    if self.model.face_tri_ka_scale is not None
                    else np.full(len(self.model.faces), cfg.tri_ka, dtype=np.float32)
                )
                bulk = (ke + ka).astype(np.float32)
                slope = ((bulk * np.float32(1e-10 - 1.0) - ke) / np.float32(2e-10)).astype(np.float32)
                self._face_mu = np.ascontiguousarray(ke, dtype=np.float32)
                self._face_bulk = np.ascontiguousarray(bulk, dtype=np.float32)
                self._face_slope = np.ascontiguousarray(slope, dtype=np.float32)
            else:
                self._face_mu = None
                self._face_bulk = None
                self._face_slope = None

    def create_state(self, initial_positions: np.ndarray | None = None) -> SimState:
        self._sync_scale_scope()
        pos = (
            self.model.rest.copy()
            if initial_positions is None
            else np.ascontiguousarray(initial_positions, dtype=np.float32).copy()
        )
        vel = np.zeros_like(pos)
        active_faces = (
            np.ones(len(self.model.faces), dtype=bool)
            if not self.is_volumetric
            else None
        )
        dm_rt = (
            self.model.tet_dm_inverse.copy()
            if self.is_volumetric
            else self.model.dm_inverse.copy()
        )
        if not self.is_volumetric and len(self.model.bending_indices) > 0:
            if self.model.rest_bending_angle is not None:
                rest_ang = self.model.rest_bending_angle.copy()
            elif self.config.preserve_rest_angles:
                rest_ang = compute_dihedral_angles(self.model.rest, self.model.bending_indices)
            elif self.config.enable_plasticity:
                rest_ang = np.zeros(len(self.model.bending_indices), dtype=np.float32)
            else:
                rest_ang = None
        else:
            rest_ang = None
        return SimState(
            positions=pos,
            velocity=vel,
            previous_velocity=vel.copy(),
            history=self.network.initial_history(len(pos), components=self.graph.num_components),
            collision_snapshot=None,
            frame=0,
            active_faces=active_faces,
            dm_inv_runtime=dm_rt,
            rest_angles_runtime=rest_ang,
        )

    def _detect_contacts(self, reference: np.ndarray) -> ContactSnapshot:
        cfg = self.config
        if not cfg.enable_self_collision or (not cfg.enable_dat and cfg.cloth_contact_stiffness <= 0.0):
            return ContactSnapshot(reference.copy(), self._empty_pairs)
        native = self._native if cfg.use_native else None
        if native is not None:
            pairs = native.detect_self_contacts(
                reference,
                self.model.faces,
                self.model.edges,
                self.model.vt_filter,
                self.model.ee_filter,
                cfg.query_radius,
            )
        else:
            pairs = detect_self_contacts_numpy(
                reference,
                self.model.faces,
                self.model.edges,
                self.model.vt_filter,
                self.model.ee_filter,
                cfg.query_radius,
            )
        return ContactSnapshot(reference.copy(), pairs)

    def _predict(self, state: SimState, control: SimControl) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        dt = cfg.dt
        damping = math.exp(-cfg.damping_rate * dt) if cfg.damping_rate > 0.0 else 1.0
        inertial = state.positions + np.float32(dt * damping) * state.velocity

        g_vec = np.asarray(cfg.gravity_dir, dtype=np.float32) * np.float32(cfg.gravity)
        g_step = g_vec * np.float32(dt * dt)

        mode = cfg.initialization
        if mode == "inertial" or cfg.gravity == 0.0:
            target = inertial.copy()
        elif mode == "gravity":
            target = inertial + g_step[None, :]
        else:
            # Adaptive initialization (matches nedo.solver.solver._predict_step)
            prev_v = state.velocity if state.previous_velocity is None else state.previous_velocity
            g_mag = cfg.gravity * dt * dt
            # Clamp downward acceleration along Y
            dy = np.clip((prev_v[:, 1] - state.velocity[:, 1]) * dt, 0.0, g_mag).astype(np.float32)
            target = inertial.copy()
            target[:, 1] -= dy

        if self.has_pins and control.pin_targets is not None:
            inertial[self.pin_indices] = control.pin_targets
            target[self.pin_indices] = control.pin_targets

        # Cloth starts each solve outside the collider planes that were carried through this substep,
        # unless gradient clipping is enabled to absorb overtaking colliders without pre-projecting.
        self._project_softbody_contacts(target, control, include_cloth=cfg.gradient_clip <= 0.0)
        return inertial.astype(np.float32), target.astype(np.float32)

    def _project_softbody_contacts(
        self, positions: np.ndarray, control: SimControl, include_cloth: bool = False
    ) -> None:
        """Keep free tetrahedral nodes, and cloth when asked, outside the sampled collider contact planes."""
        points = control.body_points
        normals = control.body_normals
        if (
            not (self.is_volumetric or include_cloth)
            or self.config.body_contact_stiffness <= 0.0
            or points is None
            or normals is None
        ):
            return
        if points.ndim == 2:
            points = points[:, None, :]
            normals = normals[:, None, :]
        # Retain the penalty and friction gradients inside the contact thickness.
        planes = list(zip(points.swapaxes(0, 1), normals.swapaxes(0, 1)))
        # With several planes, repeat so a later one cannot leave a vertex behind an earlier one. Each
        # projection brings a vertex nearer to every position that satisfies all planes, so the passes
        # cannot overshoot. Planes that close to a narrow wedge converge slowly; what is left after
        # the passes stays with the contact penalty.
        for _ in range(8 if len(planes) > 1 else 1):
            moved = False
            for surface, normal in planes:
                gap = np.einsum("ij,ij->i", positions - surface, normal)
                penetration = np.maximum(-gap, 0.0)
                penetration[self.pin_indices] = 0.0
                moved = moved or bool(np.any(penetration > 1e-7))
                positions += penetration[:, None] * normal
            if not moved:
                break

    def _compute_wind_force(self, x: np.ndarray) -> np.ndarray | None:
        cfg = self.config
        if cfg.wind_strength == 0.0 or self.is_volumetric or len(self.model.faces) == 0:
            return None
        w_dir = np.asarray(cfg.wind_velocity, dtype=np.float32)
        if float(np.dot(w_dir, w_dir)) < 1e-10:
            return None
        tris = x[self.model.faces]
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n_len = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        n_hat = n / n_len
        # Aerodynamic pressure proportional to (n . wind) * area * n
        proj = np.sum(n_hat * w_dir[None, :], axis=-1, keepdims=True)
        f_tri = (np.float32(cfg.wind_strength) * (0.5 * n_len) * proj) * n_hat / np.float32(3.0)
        f_vert = np.zeros_like(x)
        np.add.at(f_vert, self.model.faces[:, 0], f_tri)
        np.add.at(f_vert, self.model.faces[:, 1], f_tri)
        np.add.at(f_vert, self.model.faces[:, 2], f_tri)
        return f_vert

    def _gravity_vec(self, cfg: SimConfig) -> np.ndarray:
        key = (tuple(cfg.gravity_dir), float(cfg.gravity))
        if self._g_vec_key != key:
            self._g_vec = np.ascontiguousarray(
                np.asarray(cfg.gravity_dir, dtype=np.float32) * np.float32(cfg.gravity),
                dtype=np.float32,
            )
            self._g_vec_key = key
        return self._g_vec

    def compute_gradient(
        self,
        candidate: np.ndarray,
        inertial: np.ndarray,
        current: np.ndarray,
        control: SimControl,
        pairs: ContactPairs,
        state: SimState,
        contact_reference: np.ndarray | None = None,
    ) -> np.ndarray:
        cfg = self.config
        grad = self._grad_buf
        g_vec = self._gravity_vec(cfg)
        wind_f = self._compute_wind_force(candidate)

        native = self._native if cfg.use_native else None

        if native is not None:
            native.vertex_gradient(
                candidate,
                inertial,
                current,
                self.vertex_mass,
                cfg.dt,
                g_vec,
                wind_f,
                control.body_points,
                control.body_disp,
                control.body_normals,
                cfg.body_contact_radius,
                cfg.body_contact_stiffness,
                cfg.friction,
                cfg.friction_eps,
                grad,
            )
        else:
            vertex_gradient_numpy(
                candidate,
                inertial,
                current,
                self.vertex_mass,
                cfg.dt,
                g_vec,
                wind_f,
                control.body_points,
                control.body_disp,
                control.body_normals,
                cfg.body_contact_radius,
                cfg.body_contact_stiffness,
                cfg.friction,
                cfg.friction_eps,
                grad,
            )

        if self.is_volumetric:
            mu, lam = lame_parameters(cfg.young_modulus, cfg.poisson_ratio, cfg.lame_shift)
            dm_inv = state.dm_inv_runtime if state.dm_inv_runtime is not None else self.model.tet_dm_inverse
            stiff_scale = self.model.tet_stiffness_scale
            if native is not None:
                native.tet_gradient(
                    candidate, self.model.tets, dm_inv, self.model.tet_volume,
                    mu, lam, grad, stiffness_scale=stiff_scale,
                )
            else:
                tet_elasticity_gradient_numpy(
                    candidate, self.model.tets, dm_inv, self.model.tet_volume,
                    mu, lam, grad, stiffness_scale=stiff_scale,
                )
        else:
            dm_inv = state.dm_inv_runtime if state.dm_inv_runtime is not None else self.model.dm_inverse
            eff_area = (
                self.model.face_area
                if state.active_faces is None
                else np.where(state.active_faces, self.model.face_area, np.float32(0.0)).astype(np.float32)
            )
            rest_ang = state.rest_angles_runtime
            if rest_ang is None and self.model.rest_bending_angle is not None:
                rest_ang = self.model.rest_bending_angle
            if native is not None:
                bulk, slope = stretching_coefficients(cfg.tri_ke, cfg.tri_ka)
                native.cloth_elasticity_gradient(
                    candidate,
                    self.model.faces,
                    dm_inv,
                    eff_area,
                    self.model.bending_indices,
                    self.bending_weight,
                    cfg.tri_ke,
                    bulk,
                    slope,
                    grad,
                    face_mu=self._face_mu,
                    face_bulk=self._face_bulk,
                    face_slope=self._face_slope,
                    rest_angle=rest_ang,
                )
            else:
                cloth_stretching_gradient_numpy(
                    candidate, self.model.faces, dm_inv, eff_area, cfg.tri_ke, cfg.tri_ka, grad,
                    face_mu=self._face_mu, face_bulk=self._face_bulk, face_slope=self._face_slope,
                )
                cloth_bending_gradient_numpy(
                    candidate, self.model.bending_indices, self.bending_weight, grad,
                    rest_angles=rest_ang,
                )

            if len(self.model.stitch_indices) > 0 and cfg.stitch_stiffness > 0.0:
                stitch_gradient_numpy(
                    candidate,
                    self.model.stitch_indices,
                    self.model.stitch_ratios,
                    cfg.stitch_stiffness,
                    grad,
                )

        if (
            control.attachment_ids is not None
            and control.attachment_targets is not None
            and len(control.attachment_ids) > 0
            and cfg.attachment_stiffness > 0.0
        ):
            attachment_gradient_numpy(
                candidate,
                control.attachment_ids,
                control.attachment_targets,
                cfg.attachment_stiffness,
                grad,
            )

        if cfg.enable_self_collision and cfg.cloth_contact_stiffness > 0.0:
            if len(pairs.vertex_ids) > 0 or len(pairs.edge_a) > 0:
                if (
                    contact_reference is None
                    and state.collision_snapshot is not None
                    and pairs is state.collision_snapshot.contacts
                ):
                    contact_reference = state.collision_snapshot.reference
                if native is not None:
                    native.cloth_contact_gradient(
                        candidate,
                        current,
                        self.model.faces,
                        self.model.edges,
                        pairs,
                        cfg.cloth_contact_radius,
                        cfg.cloth_contact_stiffness,
                        cfg.cloth_friction,
                        cfg.friction_eps,
                        cfg.dt,
                        cfg.edge_eps,
                        grad,
                        reference=contact_reference,
                    )
                else:
                    cloth_contact_gradient_numpy(
                        candidate,
                        current,
                        self.model.faces,
                        self.model.edges,
                        pairs,
                        cfg.cloth_contact_radius,
                        cfg.cloth_contact_stiffness,
                        cfg.cloth_friction,
                        cfg.friction_eps,
                        cfg.dt,
                        cfg.edge_eps,
                        grad,
                    )

        return grad

    def _clip_gradient(self, grad: np.ndarray) -> np.ndarray:
        """Bound outlier vertex gradients before the optimizer normalizes by their RMS."""
        ratio = self.config.gradient_clip
        if ratio <= 0.0:
            return grad
        # float64: a deep contact gradient can overflow a float32 norm.
        norms = np.linalg.norm(grad.astype(np.float64), axis=1)
        comp_ids = self.graph.component_ids
        if comp_ids is not None and self.graph.num_components > 1:
            order = self.graph.component_order
            offsets = self.graph.component_offsets
            lengths = self.graph.component_lengths
            if order is None or offsets is None or lengths is None:
                order = np.argsort(comp_ids, kind="stable")
                lengths = np.bincount(comp_ids, minlength=self.graph.num_components)
                offsets = np.empty(self.graph.num_components, dtype=np.int32)
                offsets[0] = 0
                np.cumsum(lengths[:-1], out=offsets[1:])
            pinned = self.model.pinned
            for off, length in zip(offsets.tolist(), lengths.tolist()):
                if length <= 0:
                    continue
                idx = order[off : off + length]
                c_norms = norms[idx]
                free = c_norms[~pinned[idx]]
                free = free[free > 0.0]
                if len(free) == 0:
                    continue
                limit = ratio * float(np.median(free))
                over = c_norms > limit
                if np.any(over):
                    out_idx = idx[over]
                    grad[out_idx] = (grad[out_idx] * (limit / c_norms[over])[:, None]).astype(np.float32)
            return grad
        free = norms[~self.model.pinned]
        free = free[free > 0.0]
        if len(free) == 0:
            return grad
        limit = ratio * float(np.median(free))
        outliers = norms > limit
        if np.any(outliers):
            grad[outliers] = (grad[outliers] * (limit / norms[outliers])[:, None]).astype(np.float32)
        return grad

    def _apply_plasticity_and_tearing(self, state: SimState) -> None:
        cfg = self.config
        if not cfg.enable_plasticity and not cfg.enable_tearing:
            return

        if cfg.enable_tearing and not self.is_volumetric and state.active_faces is not None:
            e = self.model.faces
            x = state.positions
            # Check max edge stretch per triangle
            for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                cur_len = np.linalg.norm(x[e[:, b_i]] - x[e[:, a_i]], axis=-1)
                rest_len = np.maximum(
                    np.linalg.norm(self.model.rest[e[:, b_i]] - self.model.rest[e[:, a_i]], axis=-1),
                    1e-6,
                )
                over = (cur_len / rest_len) > cfg.tear_threshold
                if np.any(over):
                    state.active_faces[over] = False

        if cfg.enable_plasticity and state.dm_inv_runtime is not None:
            rate = float(np.clip(cfg.plastic_rate, 0.0, 0.5))
            if self.is_volumetric:
                tets = self.model.tets
                x = state.positions
                ds = np.stack([x[tets[:, 1]] - x[tets[:, 0]],
                               x[tets[:, 2]] - x[tets[:, 0]],
                               x[tets[:, 3]] - x[tets[:, 0]]], axis=-1)
                f = ds @ state.dm_inv_runtime
                # Strain deviation from identity
                strain = np.linalg.norm(f - np.eye(3, dtype=np.float32)[None], axis=(1, 2))
                yielded = strain > cfg.plastic_yield
                if np.any(yielded):
                    # Blend Dm_inv toward inverse of current deformed shape
                    try:
                        ds_inv = np.linalg.inv(ds[yielded].astype(np.float64)).astype(np.float32)
                        state.dm_inv_runtime[yielded] = (
                            (1.0 - rate) * state.dm_inv_runtime[yielded] + rate * ds_inv
                        )
                    except np.linalg.LinAlgError:
                        pass
            else:
                # 2D cloth membrane stretch plasticity
                faces = self.model.faces
                x = state.positions
                if len(faces) > 0:
                    e1 = x[faces[:, 1]] - x[faces[:, 0]]
                    e2 = x[faces[:, 2]] - x[faces[:, 0]]
                    dm = state.dm_inv_runtime
                    f0 = e1 * dm[:, 0, 0:1] + e2 * dm[:, 1, 0:1]
                    f1 = e1 * dm[:, 0, 1:2] + e2 * dm[:, 1, 1:2]
                    c00 = np.sum(f0 * f0, axis=-1) - 1.0
                    c01 = np.sum(f0 * f1, axis=-1)
                    c11 = np.sum(f1 * f1, axis=-1) - 1.0
                    strain = np.sqrt(np.maximum(c00 * c00 + 2.0 * c01 * c01 + c11 * c11, 0.0))
                    yielded = strain > cfg.plastic_yield
                    if state.active_faces is not None:
                        yielded = yielded & state.active_faces
                    if np.any(yielded):
                        e1_y = e1[yielded].astype(np.float64)
                        e2_y = e2[yielded].astype(np.float64)
                        cr_y = np.cross(e1_y, e2_y)
                        cr_n = np.linalg.norm(cr_y, axis=-1)
                        e1_n = np.linalg.norm(e1_y, axis=-1)
                        valid_y = (cr_n > 1e-8) & (e1_n > 1e-8)
                        if np.any(valid_y):
                            idx_y = np.nonzero(yielded)[0][valid_y]
                            e1_v = e1_y[valid_y]
                            e2_v = e2_y[valid_y]
                            b0 = e1_v / e1_n[valid_y][:, None]
                            n_h = cr_y[valid_y] / cr_n[valid_y][:, None]
                            b1 = np.cross(n_h, b0)
                            b1_n = np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-10)
                            b1 = b1 / b1_n
                            m00 = np.sum(b0 * e1_v, axis=-1)
                            m01 = np.sum(b0 * e2_v, axis=-1)
                            m10 = np.sum(b1 * e1_v, axis=-1)
                            m11 = np.sum(b1 * e2_v, axis=-1)
                            det = m00 * m11 - m01 * m10
                            ok_det = np.abs(det) > 1e-10
                            if np.any(ok_det):
                                idx_d = idx_y[ok_det]
                                det_d = det[ok_det]
                                inv_cur = np.empty((len(det_d), 2, 2), dtype=np.float32)
                                inv_cur[:, 0, 0] = (m11[ok_det] / det_d).astype(np.float32)
                                inv_cur[:, 0, 1] = (-m01[ok_det] / det_d).astype(np.float32)
                                inv_cur[:, 1, 0] = (-m10[ok_det] / det_d).astype(np.float32)
                                inv_cur[:, 1, 1] = (m00[ok_det] / det_d).astype(np.float32)
                                state.dm_inv_runtime[idx_d] = (
                                    np.float32(1.0 - rate) * state.dm_inv_runtime[idx_d] + np.float32(rate) * inv_cur
                                )

                # Dihedral crease / bending plasticity
                if len(self.model.bending_indices) > 0:
                    if state.rest_angles_runtime is None:
                        state.rest_angles_runtime = (
                            self.model.rest_bending_angle.copy()
                            if self.model.rest_bending_angle is not None
                            else np.zeros(len(self.model.bending_indices), dtype=np.float32)
                        )
                    cur_ang = compute_dihedral_angles(x, self.model.bending_indices)
                    diff = _wrap_pi(cur_ang - state.rest_angles_runtime)
                    yielded_h = np.abs(diff) > cfg.plastic_yield
                    if np.any(yielded_h):
                        state.rest_angles_runtime[yielded_h] = _wrap_pi(
                            state.rest_angles_runtime[yielded_h] + np.float32(rate) * diff[yielded_h]
                        )

    def _step_joint_body(self, state: SimState, control: SimControl, inertial: np.ndarray, target: np.ndarray, native) -> np.ndarray:
        cfg = self.config
        body_target = np.ascontiguousarray(control.body_mesh_verts, dtype=np.float32)
        body_faces = np.ascontiguousarray(control.body_mesh_faces, dtype=np.int32)
        body_prev = (
            np.ascontiguousarray(control.body_mesh_prev_verts, dtype=np.float32)
            if control.body_mesh_prev_verts is not None and len(control.body_mesh_prev_verts) == len(body_target)
            else body_target
        )

        jdat = state.joint_body_dat
        if jdat is None or not jdat.matches_body(
            body_target, body_faces, cfg.query_radius, cfg.dat_gamma, cfg.edge_eps, cfg.enable_self_collision,
        ):
            jdat = JointBodyDAT(
                self.model.rest, self.model.faces, self.model.edges,
                self.model.vt_filter, self.model.ee_filter,
                body_target, body_faces,
                query_radius=cfg.query_radius, gamma=cfg.dat_gamma, edge_eps=cfg.edge_eps,
                enable_self_collision=cfg.enable_self_collision,
            )
            state.joint_body_dat = jdat

        pin_indices = (
            self.pin_indices
            if self.has_pins and control.pin_targets is not None
            else np.empty(0, dtype=np.int32)
        )
        candidate, body_curr = jdat.prepare(
            state.positions, target, body_prev, body_target, self.model.pinned, pin_indices,
            cfg.reuse_contacts, native=native,
        )

        state.collision_snapshot = jdat.cloth_snapshot
        state.history = self.ensure_history(len(state.positions), state.history)

        for _ in range(max(1, int(cfg.iterations))):
            grad = self.compute_gradient(
                candidate,
                inertial,
                state.positions,
                control,
                jdat.cloth_snapshot.contacts,
                state,
                contact_reference=jdat.cloth_snapshot.reference,
            )
            jdat.cross_contact_gradient(
                candidate, body_curr, state.positions, body_prev,
                cfg.body_contact_radius, cfg.joint_pair_contact_stiffness,
                cfg.friction, cfg.friction_eps, cfg.dt, grad, native=native,
            )
            grad = self._clip_gradient(grad)

            update, next_hist = self._forward(grad, state.history, native)
            update, next_hist = self._limit_step(update, next_hist)

            proposed = candidate + update
            if self.has_pins and control.pin_targets is not None:
                proposed[self.pin_indices] = control.pin_targets

            projected, body_curr, _ = jdat.project(
                candidate, body_curr, proposed, body_target, native=native
            )
            actual_update = projected - candidate
            state.history = History(next_hist.last_gradient, actual_update, next_hist.log_scale)
            candidate = projected

        state.collision_snapshot = jdat.cloth_snapshot
        return candidate

    def _limit_step(self, update: np.ndarray, history: History) -> tuple[np.ndarray, History]:
        """Keep each optimizer step scale at or below its mesh (or component) rest extent."""
        ceiling = self._max_log_scale
        if ceiling is None or not np.any(history.log_scale > ceiling):
            return update, history
        log_scale = np.ascontiguousarray(np.minimum(history.log_scale, ceiling), dtype=np.float32)
        ratio = np.exp(log_scale - history.log_scale)
        if self.graph.component_ids is not None and len(log_scale) > 1:
            update = (update * ratio[self.graph.component_ids]).astype(np.float32, copy=False)
        else:
            update = (update * ratio).astype(np.float32, copy=False)
        return update, History(history.last_gradient, update, log_scale)

    def step(self, state: SimState, control: SimControl) -> None:
        """Advance simulation by one substep dt using the NeDO neural optimizer."""
        t0 = time.perf_counter()
        self._sync_scale_scope()
        self._update_derived_material()
        cfg = self.config
        native = self._native if cfg.use_native else None

        inertial, target = self._predict(state, control)

        if (
            cfg.enable_joint_body_dat
            and cfg.enable_dat
            and control.body_mesh_verts is not None
            and control.body_mesh_faces is not None
            and len(control.body_mesh_faces) > 0
            and len(self.model.faces) > 0
        ):
            candidate = self._step_joint_body(state, control, inertial, target, native)
        else:
            if state.joint_body_dat is not None:
                # Joint detection can filter out cloth pairs that this path needs.
                state.joint_body_dat = None
                state.collision_snapshot = None
            # Prepare collision snapshot and initial candidate
            if cfg.enable_dat and cfg.enable_self_collision:
                if not cfg.reuse_contacts or state.collision_snapshot is None:
                    state.collision_snapshot = self._detect_contacts(state.positions)
                candidate = state.positions.copy()
                for _ in range(8):
                    if native is not None:
                        candidate, refresh = native.dat_project(
                            state.collision_snapshot,
                            target,
                            candidate,
                            self.model.faces,
                            self.model.edges,
                            cfg.query_radius,
                            cfg.dat_gamma,
                        )
                    else:
                        candidate, refresh = dat_project_numpy(
                            state.collision_snapshot,
                            target,
                            candidate,
                            self.model.faces,
                            self.model.edges,
                            cfg.query_radius,
                            cfg.dat_gamma,
                        )
                    if not refresh:
                        break
                    state.collision_snapshot = self._detect_contacts(candidate)
            else:
                state.collision_snapshot = self._detect_contacts(target)
                candidate = target

            state.history = self.ensure_history(len(state.positions), state.history)

            # NeDO learned iterative optimization loop
            for _ in range(max(1, int(cfg.iterations))):
                grad = self.compute_gradient(
                    candidate,
                    inertial,
                    state.positions,
                    control,
                    state.collision_snapshot.contacts,
                    state,
                    contact_reference=state.collision_snapshot.reference,
                )
                grad = self._clip_gradient(grad)

                update, next_hist = self._forward(grad, state.history, native)
                update, next_hist = self._limit_step(update, next_hist)

                proposed = candidate + update
                if self.has_pins and control.pin_targets is not None:
                    proposed[self.pin_indices] = control.pin_targets
                self._project_softbody_contacts(proposed, control)

                if cfg.enable_dat and cfg.enable_self_collision:
                    if native is not None:
                        projected, refresh = native.dat_project(
                            state.collision_snapshot,
                            proposed,
                            candidate,
                            self.model.faces,
                            self.model.edges,
                            cfg.query_radius,
                            cfg.dat_gamma,
                        )
                    else:
                        projected, refresh = dat_project_numpy(
                            state.collision_snapshot,
                            proposed,
                            candidate,
                            self.model.faces,
                            self.model.edges,
                            cfg.query_radius,
                            cfg.dat_gamma,
                        )
                    if refresh:
                        state.collision_snapshot = self._detect_contacts(projected)
                else:
                    projected = proposed

                actual_update = projected - candidate
                state.history = History(next_hist.last_gradient, actual_update, next_hist.log_scale)
                candidate = projected

        # Implicit Euler velocity update
        inv_dt = np.float32(1.0 / cfg.dt)
        state.previous_velocity = state.velocity
        state.velocity = (candidate - state.positions) * inv_dt
        state.positions = candidate
        if not cfg.reuse_contacts or (not cfg.enable_self_collision and state.joint_body_dat is None):
            state.collision_snapshot = None
        state.frame += 1

        self._apply_plasticity_and_tearing(state)

        # Lightweight diagnostics
        if len(self.model.edges) > 0:
            e = self.model.edges
            cur_l = np.linalg.norm(state.positions[e[:, 1]] - state.positions[e[:, 0]], axis=-1)
            state.max_edge_ratio = float(np.max(cur_l / self.model.rest_edge_length))
        state.last_step_ms = (time.perf_counter() - t0) * 1000.0


class CoupledSolverGroup:
    """Couples multiple heterogeneous NedoSolvers (Cloth & Soft Body) with shared collision + DAT.

    Each solver retains its own SimConfig (material stiffness, density, friction, tearing, plasticity)
    and its own LearnedOptimizer state/history, while surface contacts and DAT projection are shared.
    """

    def __init__(self, solvers: list[NedoSolver]) -> None:
        self.solvers = solvers
        self.contacts = CoupledSurfaceContacts([s.model for s in solvers])
        self.snapshot: ContactSnapshot | None = None
        self.joint_body_dat: JointBodyDAT | None = None
        self._cloth_only = all(not s.is_volumetric for s in solvers)
        if self._cloth_only and solvers:
            self._rest = np.concatenate([s.model.rest for s in solvers])
            self._pinned = np.concatenate([s.model.pinned for s in solvers])

    def step(
        self,
        states: list[SimState],
        controls: list[SimControl],
        scene_cfg: SimConfig,
        *,
        body_mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        n_obj = len(self.solvers)
        if n_obj == 0:
            return
        native = self.solvers[0]._native if scene_cfg.use_native else None
        use_dat = scene_cfg.enable_dat and scene_cfg.enable_self_collision

        inerts: list[np.ndarray] = []
        targets = np.empty((self.contacts.total_verts, 3), dtype=np.float32)
        curr_comb = np.empty((self.contacts.total_verts, 3), dtype=np.float32)

        for solver, st, ctrl, (v0, v1) in zip(self.solvers, states, controls, self.contacts.slices):
            solver._sync_scale_scope()
            solver._update_derived_material()
            iner, tgt = solver._predict(st, ctrl)
            inerts.append(iner)
            targets[v0:v1] = tgt
            curr_comb[v0:v1] = st.positions
            st.history = solver.ensure_history(len(st.positions), st.history)

        jdat = None
        body_prev = body_target = body_curr = None
        if (
            use_dat
            and scene_cfg.enable_joint_body_dat
            and self._cloth_only
            and body_mesh is not None
            and len(body_mesh[2]) > 0
            and len(self.contacts.faces) > 0
        ):
            raw_prev, raw_target, raw_faces = body_mesh
            body_target = np.ascontiguousarray(raw_target, dtype=np.float32)
            body_faces = np.ascontiguousarray(raw_faces, dtype=np.int32)
            body_prev = (
                np.ascontiguousarray(raw_prev, dtype=np.float32)
                if raw_prev is not None and len(raw_prev) == len(body_target)
                else body_target
            )
            jdat = self.joint_body_dat
            if jdat is None or not jdat.matches_body(
                body_target, body_faces, scene_cfg.query_radius, scene_cfg.dat_gamma, scene_cfg.edge_eps, True,
            ):
                jdat = JointBodyDAT(
                    self._rest, self.contacts.faces, self.contacts.edges,
                    self.contacts.vt_filter, self.contacts.ee_filter, body_target, body_faces,
                    query_radius=scene_cfg.query_radius, gamma=scene_cfg.dat_gamma, edge_eps=scene_cfg.edge_eps,
                )
                self.joint_body_dat = jdat
            pin_ids_list = [
                solver.pin_indices + v0
                for solver, ctrl, (v0, _v1) in zip(self.solvers, controls, self.contacts.slices)
                if solver.has_pins and ctrl.pin_targets is not None
            ]
            pin_indices = (
                np.concatenate(pin_ids_list).astype(np.int32)
                if pin_ids_list
                else np.empty(0, dtype=np.int32)
            )
            candidate, body_curr = jdat.prepare(
                curr_comb, targets, body_prev, body_target, self._pinned, pin_indices,
                scene_cfg.reuse_contacts, native=native,
            )
            self.snapshot = jdat.cloth_snapshot
        elif use_dat:
            if self.joint_body_dat is not None:
                self.joint_body_dat = None
                self.snapshot = None
            if not scene_cfg.reuse_contacts or self.snapshot is None:
                self.snapshot = self.contacts.detect(curr_comb, scene_cfg.query_radius, native=native)
            candidate = curr_comb.copy()
            for _ in range(8):
                candidate, refresh = self.contacts.dat_project(
                    self.snapshot, targets, candidate, scene_cfg.query_radius, scene_cfg.dat_gamma, native=native
                )
                if not refresh:
                    break
                self.snapshot = self.contacts.detect(candidate, scene_cfg.query_radius, native=native)
        else:
            self.joint_body_dat = None
            self.snapshot = self.contacts.detect(targets, scene_cfg.query_radius, native=native)
            candidate = targets

        empty_pairs = self.contacts.empty_pairs
        max_iters = max(1, max(int(s.config.iterations) for s in self.solvers))

        for _ in range(max_iters):
            if scene_cfg.enable_self_collision and scene_cfg.cloth_contact_stiffness > 0.0:
                c_grad = self.contacts.contact_gradient(
                    candidate, curr_comb, self.snapshot,
                    scene_cfg.cloth_contact_radius, scene_cfg.cloth_contact_stiffness,
                    scene_cfg.cloth_friction, scene_cfg.friction_eps,
                    scene_cfg.dt, scene_cfg.edge_eps, native=native,
                )
            else:
                c_grad = None

            if jdat is not None:
                if c_grad is None:
                    c_grad = np.zeros_like(candidate)
                jdat.cross_contact_gradient(
                    candidate, body_curr, curr_comb, body_prev,
                    scene_cfg.body_contact_radius, scene_cfg.joint_pair_contact_stiffness,
                    scene_cfg.friction, scene_cfg.friction_eps, scene_cfg.dt, c_grad, native=native,
                )

            proposed = candidate.copy()
            next_hists: list[History] = []
            for solver, st, ctrl, iner, (v0, v1) in zip(
                self.solvers, states, controls, inerts, self.contacts.slices
            ):
                grad = solver.compute_gradient(
                    candidate[v0:v1], iner, st.positions, ctrl, empty_pairs, st
                )
                if c_grad is not None:
                    grad = grad + c_grad[v0:v1]
                grad = solver._clip_gradient(grad)

                upd, nh = solver._forward(grad, st.history, native)
                upd, nh = solver._limit_step(upd, nh)
                prop_i = candidate[v0:v1] + upd
                if solver.has_pins and ctrl.pin_targets is not None:
                    prop_i[solver.pin_indices] = ctrl.pin_targets
                solver._project_softbody_contacts(prop_i, ctrl)
                proposed[v0:v1] = prop_i
                next_hists.append(nh)

            if jdat is not None:
                projected, body_curr, _ = jdat.project(candidate, body_curr, proposed, body_target, native=native)
                self.snapshot = jdat.cloth_snapshot
            elif use_dat:
                projected, refresh = self.contacts.dat_project(
                    self.snapshot, proposed, candidate, scene_cfg.query_radius, scene_cfg.dat_gamma, native=native
                )
                if refresh:
                    self.snapshot = self.contacts.detect(projected, scene_cfg.query_radius, native=native)
            else:
                projected = proposed

            for st, nh, (v0, v1) in zip(states, next_hists, self.contacts.slices):
                st.history = History(nh.last_gradient, projected[v0:v1] - candidate[v0:v1], nh.log_scale)
            candidate = projected

        if not scene_cfg.reuse_contacts:
            self.snapshot = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for solver, st, (v0, v1) in zip(self.solvers, states, self.contacts.slices):
            inv_dt = np.float32(1.0 / solver.config.dt)
            pos_i = candidate[v0:v1].copy()
            st.previous_velocity = st.velocity
            st.velocity = (pos_i - st.positions) * inv_dt
            st.positions = pos_i
            st.frame += 1
            solver._apply_plasticity_and_tearing(st)
            if len(solver.model.edges) > 0:
                e = solver.model.edges
                cur_l = np.linalg.norm(st.positions[e[:, 1]] - st.positions[e[:, 0]], axis=-1)
                st.max_edge_ratio = float(np.max(cur_l / solver.model.rest_edge_length))
            st.last_step_ms = elapsed_ms
