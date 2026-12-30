"""Adapter between the Python solver and the optional NeDO accelerator wheel."""
from __future__ import annotations

from threading import Lock
from time import monotonic
from types import ModuleType

import numpy as np

from .collision import ContactPairs, ContactSnapshot
from .network import History, LearnedOptimizer, MeshGraph


class NativeColliderBvh:
    """Refittable static-topology C99 collider BVH with Baerentzen-Aanaes pseudonormals."""

    def __init__(self, lib: ModuleType, verts: np.ndarray, tris: np.ndarray):
        self._lib = lib
        v_c = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        t_c = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
        self.num_verts = len(v_c)
        self.num_tris = len(t_c)
        self._capsule = lib.collider_bvh_create(self.num_verts, v_c, self.num_tris, t_c)

    def refit(self, verts: np.ndarray) -> None:
        v_c = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        if len(v_c) != self.num_verts:
            raise ValueError(f"Expected {self.num_verts} vertices for refit, got {len(v_c)}")
        self._lib.collider_bvh_refit(self._capsule, v_c)

    def query(
        self, query_pts: np.ndarray, reach: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_c = np.ascontiguousarray(query_pts, dtype=np.float32).reshape(-1, 3)
        nq = len(q_c)
        out_pts = np.empty((nq, 3), dtype=np.float32)
        out_nrm = np.empty((nq, 3), dtype=np.float32)
        out_faces = np.empty(nq, dtype=np.int32)
        out_dist = np.empty(nq, dtype=np.float32)
        if nq > 0:
            self._lib.collider_bvh_query(
                self._capsule, nq, q_c, float(reach),
                out_pts, out_nrm, out_faces, out_dist,
            )
        return out_pts, out_nrm, out_faces, out_dist


class NativeBackend:
    _REQUIRED_KERNELS = (
        "nedo_backend_info",
        "nedo_vertex_grad",
        "nedo_cloth_elasticity_grad_ex",
        "nedo_tet_elasticity_grad_ex",
        "nedo_detect_self_contacts",
        "nedo_cloth_contact_grad",
        "nedo_dat_project",
        "network_forward",
    )

    def __init__(self, module: ModuleType):
        for kernel in self._REQUIRED_KERNELS:
            if not callable(getattr(module, kernel, None)):
                raise AttributeError(f"Missing callable kernel {kernel}")
        self.lib = module
        self._detect_surface_contacts = getattr(module, "nedo_detect_surface_contacts", None)
        self._supports_component_scaling = bool(getattr(module, "SUPPORTS_COMPONENT_SCALING", False))
        self._supports_bucketed_contacts = bool(getattr(module, "SUPPORTS_BUCKETED_CONTACTS", False))
        self._supports_collider_bvh = bool(getattr(module, "SUPPORTS_COLLIDER_BVH", False))
        self.name = module.nedo_backend_info()
        self._contact_lock = Lock()

        # Dynamically resizable contact candidate buffers (never silently drops pairs!)
        self._max_pairs = 65536
        self._hard_cap_pairs = 2_097_152
        self._vt_v_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._vt_f_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_a_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_b_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._counts_buf = np.zeros(4, dtype=np.int32)
        self._bucket_ends_buf = np.zeros(32, dtype=np.int32)
        self.last_overflow_events = 0

    def supports_network(self, net: LearnedOptimizer) -> bool:
        return 1 <= net.depth <= 8 and 1 <= net.width <= 512

    def vertex_gradient(
        self,
        x: np.ndarray,
        inertial: np.ndarray,
        current: np.ndarray,
        mass: np.ndarray,
        dt: float,
        gravity_vec: np.ndarray,
        wind_force: np.ndarray | None,
        body_points: np.ndarray | None,
        body_disp: np.ndarray | None,
        body_normals: np.ndarray | None,
        body_radius: float,
        body_stiffness: float,
        friction: float,
        friction_eps: float,
        out_grad: np.ndarray,
    ) -> None:
        if body_points is not None and body_points.size > 0:
            if body_points.ndim == 2:
                bp = np.ascontiguousarray(body_points[:, None, :], dtype=np.float32)
                bd = np.ascontiguousarray(body_disp[:, None, :], dtype=np.float32)
                bn = np.ascontiguousarray(body_normals[:, None, :], dtype=np.float32)
                k = 1
            else:
                bp = np.ascontiguousarray(body_points, dtype=np.float32)
                bd = np.ascontiguousarray(body_disp, dtype=np.float32)
                bn = np.ascontiguousarray(body_normals, dtype=np.float32)
                k = bp.shape[1]
        else:
            bp = bd = bn = None
            k = 0
        self.lib.nedo_vertex_grad(
            len(x), x, inertial, current, mass,
            float(dt), gravity_vec, wind_force,
            k, bp, bd, bn,
            float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            out_grad,
        )

    def cloth_elasticity_gradient(
        self,
        x: np.ndarray,
        faces: np.ndarray,
        dm_inv: np.ndarray,
        area: np.ndarray,
        hinges: np.ndarray,
        bending_weight: np.ndarray,
        mu: float,
        bulk: float,
        slope: float,
        grad: np.ndarray,
        face_mu: np.ndarray | None = None,
        face_bulk: np.ndarray | None = None,
        face_slope: np.ndarray | None = None,
        rest_angle: np.ndarray | None = None,
    ) -> None:
        self.lib.nedo_cloth_elasticity_grad_ex(
            len(x), x,
            len(faces), faces, dm_inv, area,
            len(hinges), hinges, bending_weight,
            float(mu), float(bulk), float(slope),
            face_mu, face_bulk, face_slope, rest_angle,
            grad,
        )

    def tet_gradient(
        self,
        x: np.ndarray,
        tets: np.ndarray,
        dm_inv: np.ndarray,
        volume: np.ndarray,
        mu: float,
        lam: float,
        grad: np.ndarray,
        stiffness_scale: np.ndarray | None = None,
        tet_mu: np.ndarray | None = None,
        tet_lam: np.ndarray | None = None,
    ) -> None:
        self.lib.nedo_tet_elasticity_grad_ex(
            len(x), x, len(tets), tets, dm_inv, volume,
            float(mu), float(lam),
            stiffness_scale, tet_mu, tet_lam,
            grad,
        )

    def _grow_contact_buffers(self, new_cap: int) -> None:
        capacity = min(new_cap, self._hard_cap_pairs)
        buffers = tuple(np.empty(capacity, dtype=np.int32) for _ in range(4))
        self._vt_v_buf, self._vt_f_buf, self._ee_a_buf, self._ee_b_buf = buffers
        self._max_pairs = capacity

    @property
    def supports_surface_contacts(self) -> bool:
        return callable(self._detect_surface_contacts)

    @property
    def supports_component_scaling(self) -> bool:
        return self._supports_component_scaling

    @property
    def supports_bucketed_contacts(self) -> bool:
        return self._supports_bucketed_contacts

    @property
    def supports_collider_bvh(self) -> bool:
        return self._supports_collider_bvh

    def create_collider_bvh(self, verts: np.ndarray, tris: np.ndarray) -> NativeColliderBvh:
        if not self._supports_collider_bvh:
            raise AttributeError("Native accelerator does not support collider BVH")
        return NativeColliderBvh(self.lib, verts, tris)

    def detect_self_contacts(
        self,
        positions: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        vt_filter: np.ndarray,
        ee_filter: np.ndarray,
        query_radius: float,
        *,
        surface_split: tuple[int, int, int, bool] | None = None,
    ) -> ContactPairs:
        detect = self.lib.nedo_detect_self_contacts
        extra: tuple = ()
        if surface_split is not None and self.supports_surface_contacts:
            detect = self._detect_surface_contacts
            dv, df, de, inc_self = surface_split
            extra = (int(dv), int(df), int(de), int(bool(inc_self)))
        use_buckets = self._supports_bucketed_contacts
        with self._contact_lock:
            while True:
                self._counts_buf[:] = 0
                if use_buckets:
                    self._bucket_ends_buf[:] = 0
                    call_extra = (*extra, self._bucket_ends_buf)
                else:
                    call_extra = extra
                detect(
                    len(positions), positions,
                    len(faces), faces,
                    len(edges), edges,
                    len(vt_filter), vt_filter,
                    len(ee_filter), ee_filter,
                    float(query_radius), self._max_pairs,
                    self._vt_v_buf, self._vt_f_buf,
                    self._ee_a_buf, self._ee_b_buf,
                    self._counts_buf,
                    *call_extra,
                )
                vt_ov = int(self._counts_buf[2])
                ee_ov = int(self._counts_buf[3])
                if (vt_ov or ee_ov) and self._max_pairs < self._hard_cap_pairs:
                    self.last_overflow_events += 1
                    self._grow_contact_buffers(self._max_pairs * 2)
                    continue
                break

            n_vt = int(self._counts_buf[0])
            n_ee = int(self._counts_buf[1])
            return ContactPairs(
                self._vt_v_buf[:n_vt].copy(),
                self._vt_f_buf[:n_vt].copy(),
                self._ee_a_buf[:n_ee].copy(),
                self._ee_b_buf[:n_ee].copy(),
                bucket_ends=self._bucket_ends_buf.copy() if use_buckets else None,
                bucket_radius=float(query_radius) if use_buckets else 0.0,
            )

    def cloth_contact_gradient(
        self,
        x: np.ndarray,
        current: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        pairs: ContactPairs,
        radius: float,
        stiffness: float,
        friction: float,
        friction_eps: float,
        dt: float,
        edge_eps: float,
        grad: np.ndarray,
        *,
        reference: np.ndarray | None = None,
    ) -> None:
        if (
            self._supports_bucketed_contacts
            and reference is not None
            and pairs.bucket_ends is not None
            and pairs.bucket_radius > 0.0
        ):
            self.lib.nedo_cloth_contact_grad(
                len(x), len(faces), len(edges),
                x, current, faces, edges,
                len(pairs.vertex_ids), pairs.vertex_ids, pairs.face_ids,
                len(pairs.edge_a), pairs.edge_a, pairs.edge_b,
                float(radius), float(stiffness), float(friction), float(friction_eps),
                float(dt), float(edge_eps), grad,
                reference, pairs.bucket_ends, float(pairs.bucket_radius),
            )
            return
        self.lib.nedo_cloth_contact_grad(
            len(x), len(faces), len(edges),
            x, current, faces, edges,
            len(pairs.vertex_ids), pairs.vertex_ids, pairs.face_ids,
            len(pairs.edge_a), pairs.edge_a, pairs.edge_b,
            float(radius), float(stiffness), float(friction), float(friction_eps),
            float(dt), float(edge_eps), grad,
        )

    def dat_project(
        self,
        snapshot: ContactSnapshot,
        proposed: np.ndarray,
        current: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        query_radius: float,
        gamma: float,
    ) -> tuple[np.ndarray, bool]:
        out = np.empty_like(current, dtype=np.float32)
        pairs = snapshot.contacts
        if (
            self._supports_bucketed_contacts
            and pairs.bucket_ends is not None
            and pairs.bucket_radius > 0.0
        ):
            refresh = self.lib.nedo_dat_project(
                len(current), len(faces), len(edges),
                snapshot.reference, proposed, current,
                faces, edges,
                len(pairs.vertex_ids), pairs.vertex_ids, pairs.face_ids,
                len(pairs.edge_a), pairs.edge_a, pairs.edge_b,
                float(query_radius), float(gamma), out,
                pairs.bucket_ends, float(pairs.bucket_radius),
            )
            return out, bool(refresh)
        refresh = self.lib.nedo_dat_project(
            len(current), len(faces), len(edges),
            snapshot.reference, proposed, current,
            faces, edges,
            len(pairs.vertex_ids), pairs.vertex_ids, pairs.face_ids,
            len(pairs.edge_a), pairs.edge_a, pairs.edge_b,
            float(query_radius), float(gamma), out,
        )
        return out, bool(refresh)

    @staticmethod
    def _network_weights(net: LearnedOptimizer) -> tuple:
        block_keys = (
            "norm1_w", "norm1_b", "proj_w", "proj_b", "norm2_w",
            "norm2_b", "mlp_w0", "mlp_b0", "mlp_w2", "mlp_b2",
        )
        return (
            net.enc_w0, net.enc_b0, net.enc_w2, net.enc_b2,
            *(tuple(block[key] for block in net.blocks) for key in block_keys),
            net.out_norm_w, net.out_norm_b,
            net.dir_w0, net.dir_b0, net.dir_w2, net.dir_b2,
            net.scl_w0, net.scl_b0, net.scl_w2, net.scl_b2,
        )

    def network_forward(
        self,
        net: LearnedOptimizer,
        grad: np.ndarray,
        history: History,
        pinned: np.ndarray,
        graph: MeshGraph,
        pinned_u8: np.ndarray | None = None,
    ) -> tuple[np.ndarray, History]:
        n = len(grad)
        n_comp = graph.num_components
        use_comp = graph.component_ids is not None and n_comp > 1
        if n == 0 or not self.supports_network(net) or (use_comp and not self.supports_component_scaling):
            return net.forward(grad, history, pinned, graph)
        raw_grad = np.empty((n, 3), dtype=np.float32)
        update = np.empty((n, 3), dtype=np.float32)
        log_scale = np.empty((n_comp, 3), dtype=np.float32)
        pin_u8 = pinned_u8 if pinned_u8 is not None else np.ascontiguousarray(pinned, dtype=np.uint8)
        io_tuple = (
            grad, history.last_gradient, history.last_update, history.log_scale,
            pin_u8, graph.neighbors, graph.row_ptr, raw_grad, update, log_scale,
        )
        try:
            if use_comp:
                rc = self.lib.network_forward(
                    n, net.width, net.depth, self._network_weights(net),
                    io_tuple, n_comp, graph.component_ids,
                )
            else:
                rc = self.lib.network_forward(
                    n, net.width, net.depth, self._network_weights(net), io_tuple,
                )
        except MemoryError:
            rc = -1
        if rc != 0:
            del raw_grad, update, log_scale
            return net.forward(grad, history, pinned, graph)
        return update, History(raw_grad, update, log_scale)


_CACHED_BACKEND: NativeBackend | None = None
_LOAD_LOCK = Lock()
_RETRY_LOAD_AT = 0.0
_LAST_LOAD_ERROR: str = ""
_NUMPY_HAS_BLAS: bool | None = None


def get_native_load_error() -> str:
    """Return the last reason native backend loading failed or was skipped."""
    return _LAST_LOAD_ERROR


def numpy_has_blas() -> bool:
    """Detect whether the current Python/Blender NumPy links against an accelerated BLAS."""
    global _NUMPY_HAS_BLAS
    if _NUMPY_HAS_BLAS is not None:
        return _NUMPY_HAS_BLAS

    has_blas = False
    try:
        cfg = np.show_config(mode="dicts")
        if isinstance(cfg, dict):
            blas_info = cfg.get("Build Dependencies", {}).get("blas", {})
            if isinstance(blas_info, dict):
                name = str(blas_info.get("name", "")).strip().lower()
                found = blas_info.get("found")
                if found is True and name not in ("", "auto", "none"):
                    has_blas = True
    except Exception:
        pass

    if not has_blas:
        try:
            import numpy.__config__ as nc
            for attr in ("blas_opt_info", "openblas_info", "accelerate_info", "mkl_info", "blis_info"):
                info = getattr(nc, attr, None)
                if isinstance(info, dict) and len(info) > 0:
                    has_blas = True
                    break
        except Exception:
            pass

    _NUMPY_HAS_BLAS = has_blas
    return has_blas


def numpy_backend_label() -> str:
    return "NumPy (BLAS)" if numpy_has_blas() else "NumPy (No BLAS — Slow)"


def get_native_backend() -> NativeBackend | None:
    global _CACHED_BACKEND, _RETRY_LOAD_AT, _LAST_LOAD_ERROR
    if _CACHED_BACKEND is not None:
        return _CACHED_BACKEND
    with _LOAD_LOCK:
        if _CACHED_BACKEND is not None or monotonic() < _RETRY_LOAD_AT:
            return _CACHED_BACKEND
        try:
            import _nedo_blender_native

            _CACHED_BACKEND = NativeBackend(_nedo_blender_native)
        except ModuleNotFoundError:
            _LAST_LOAD_ERROR = "NeDO accelerator wheel is unavailable."
        except ImportError as exc:
            _LAST_LOAD_ERROR = f"Could not import the NeDO accelerator: {exc}"
        except AttributeError as exc:
            _LAST_LOAD_ERROR = f"NeDO accelerator is incompatible: {exc}"
        except MemoryError:
            _LAST_LOAD_ERROR = "Not enough memory to initialize the NeDO accelerator."
        except Exception as exc:
            _LAST_LOAD_ERROR = f"Could not initialize the NeDO accelerator: {exc}"
        else:
            _LAST_LOAD_ERROR = ""
            return _CACHED_BACKEND
        # Blender can install the wheel while the add-on is still loaded.
        _RETRY_LOAD_AT = monotonic() + 5.0
    return None


def get_active_backend_status(use_native: bool = True) -> tuple[str, bool, str]:
    """Return (backend_label, is_native, warning_message)."""
    if use_native:
        native = get_native_backend()
        if native is not None:
            return native.name, True, ""
    label = numpy_backend_label()
    err = get_native_load_error()
    if not numpy_has_blas():
        warn = "Blender NumPy has no BLAS. Simulation can be slower."
        if use_native:
            warn += " Use a native ZIP if available for your platform. Otherwise, use the -numpy.zip build."
    elif use_native and err:
        warn = err
    else:
        warn = ""
    return label, False, warn
