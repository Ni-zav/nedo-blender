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
    cloth_contact_gradient_numpy,
    dat_project_numpy,
    detect_self_contacts_numpy,
)
from .energies import (
    cloth_bending_gradient_numpy,
    cloth_stretching_gradient_numpy,
    lame_parameters,
    stitch_gradient_numpy,
    stretching_coefficients,
    tet_elasticity_gradient_numpy,
    vertex_gradient_numpy,
)
from .geometry import ClothModel, TetModel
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

    # Plasticity & Tearing
    enable_plasticity: bool = False
    plastic_yield: float = 0.15
    plastic_rate: float = 0.1
    enable_tearing: bool = False
    tear_threshold: float = 2.2

    # Solver
    iterations: int = 8
    enable_dat: bool = True
    query_radius: float = 0.012
    dat_gamma: float = 0.85
    reuse_contacts: bool = True
    initialization: str = "adaptive"  # adaptive | inertial | gravity
    edge_eps: float = 1e-5
    use_native: bool = True


@dataclass
class SimControl:
    pin_targets: np.ndarray | None = None        # (P, 3) float32
    body_points: np.ndarray | None = None        # (N, K, 3) or (N, 3) float32
    body_disp: np.ndarray | None = None          # (N, K, 3) or (N, 3) float32
    body_normals: np.ndarray | None = None       # (N, K, 3) or (N, 3) float32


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
        self.graph = MeshGraph.build(g_edges, len(model.rest))

        # Precompute masses and bending weights
        self._update_derived_material()

        # Pre-allocate scratch buffers
        n = len(model.rest)
        self._grad_buf = np.zeros((n, 3), dtype=np.float32)

        # Optional native C99/Accelerate backend
        self._native = None
        if self.config.use_native:
            try:
                from .native_bridge import get_native_backend
                self._native = get_native_backend()
            except Exception:
                self._native = None

        self._empty_pairs = ContactPairs(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    @property
    def backend_name(self) -> str:
        if self._native is not None and self.config.use_native:
            return self._native.name
        return "NumPy (BLAS)"

    def _update_derived_material(self) -> None:
        cfg = self.config
        if self.is_volumetric:
            self.vertex_mass = np.ascontiguousarray(
                self.model.vertex_volume * cfg.tet_density, dtype=np.float32
            )
            self.bending_weight = np.empty(0, dtype=np.float32)
        else:
            self.vertex_mass = np.ascontiguousarray(
                self.model.vertex_area * cfg.density, dtype=np.float32
            )
            self.bending_weight = np.ascontiguousarray(
                self.model.hinge_length * cfg.edge_ke, dtype=np.float32
            )

    def create_state(self, initial_positions: np.ndarray | None = None) -> SimState:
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
        return SimState(
            positions=pos,
            velocity=vel,
            previous_velocity=vel.copy(),
            history=self.network.initial_history(len(pos)),
            collision_snapshot=None,
            frame=0,
            active_faces=active_faces,
            dm_inv_runtime=dm_rt,
        )

    def _detect_contacts(self, reference: np.ndarray) -> ContactSnapshot:
        cfg = self.config
        if not cfg.enable_self_collision or cfg.cloth_contact_stiffness <= 0.0:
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

        return inertial.astype(np.float32), target.astype(np.float32)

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

    def compute_gradient(
        self,
        candidate: np.ndarray,
        inertial: np.ndarray,
        current: np.ndarray,
        control: SimControl,
        pairs: ContactPairs,
        state: SimState,
    ) -> np.ndarray:
        cfg = self.config
        grad = self._grad_buf
        g_vec = np.asarray(cfg.gravity_dir, dtype=np.float32) * np.float32(cfg.gravity)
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
            if native is not None:
                native.tet_gradient(candidate, self.model.tets, dm_inv, self.model.tet_volume, mu, lam, grad)
            else:
                tet_elasticity_gradient_numpy(
                    candidate, self.model.tets, dm_inv, self.model.tet_volume, mu, lam, grad
                )
        else:
            dm_inv = state.dm_inv_runtime if state.dm_inv_runtime is not None else self.model.dm_inverse
            eff_area = (
                self.model.face_area
                if state.active_faces is None
                else np.where(state.active_faces, self.model.face_area, np.float32(0.0)).astype(np.float32)
            )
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
                )
            else:
                cloth_stretching_gradient_numpy(
                    candidate, self.model.faces, dm_inv, eff_area, cfg.tri_ke, cfg.tri_ka, grad
                )
                cloth_bending_gradient_numpy(
                    candidate, self.model.bending_indices, self.bending_weight, grad
                )

            if len(self.model.stitch_indices) > 0 and cfg.stitch_stiffness > 0.0:
                stitch_gradient_numpy(
                    candidate,
                    self.model.stitch_indices,
                    self.model.stitch_ratios,
                    cfg.stitch_stiffness,
                    grad,
                )

        if cfg.enable_self_collision and cfg.cloth_contact_stiffness > 0.0:
            if len(pairs.vertex_ids) > 0 or len(pairs.edge_a) > 0:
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

    def step(self, state: SimState, control: SimControl) -> None:
        """Advance simulation by one substep dt using the NeDO neural optimizer."""
        t0 = time.perf_counter()
        self._update_derived_material()
        cfg = self.config
        native = self._native if cfg.use_native else None

        inertial, target = self._predict(state, control)

        # Prepare collision snapshot and initial candidate
        if cfg.enable_dat and cfg.enable_self_collision:
            if not cfg.reuse_contacts or state.collision_snapshot is None:
                state.collision_snapshot = self._detect_contacts(state.positions)
            candidate = state.positions.copy()
            for _ in range(4):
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

        if state.history is None:
            state.history = self.network.initial_history(len(state.positions))

        # NeDO learned iterative optimization loop
        for _ in range(max(1, int(cfg.iterations))):
            grad = self.compute_gradient(
                candidate,
                inertial,
                state.positions,
                control,
                state.collision_snapshot.contacts,
                state,
            )

            if native is not None and native.supports_network(self.network):
                update, next_hist = native.network_forward(
                    self.network, grad, state.history, self.model.pinned, self.graph
                )
            else:
                update, next_hist = self.network.forward(
                    grad, state.history, self.model.pinned, self.graph
                )

            proposed = candidate + update
            if self.has_pins and control.pin_targets is not None:
                proposed[self.pin_indices] = control.pin_targets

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
        if not cfg.reuse_contacts:
            state.collision_snapshot = None
        state.frame += 1

        self._apply_plasticity_and_tearing(state)

        # Lightweight diagnostics
        if len(self.model.edges) > 0:
            e = self.model.edges
            cur_l = np.linalg.norm(state.positions[e[:, 1]] - state.positions[e[:, 0]], axis=-1)
            state.max_edge_ratio = float(np.max(cur_l / self.model.rest_edge_length))
        state.last_step_ms = (time.perf_counter() - t0) * 1000.0
