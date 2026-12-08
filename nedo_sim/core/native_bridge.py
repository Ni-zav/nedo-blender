"""ctypes bridge to optional compiled libnedo_core shared library with automatic NumPy fallback."""
from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import subprocess

import numpy as np

from .collision import ContactPairs, ContactSnapshot
from .network import History, LearnedOptimizer, MeshGraph


_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_F32_PP = ctypes.POINTER(_C_F32_P)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)


def native_lib_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Darwin":
        ext = "dylib"
    elif sys_name == "Windows":
        ext = "dll"
    else:
        ext = "so"
    arch = platform.machine().lower()
    return Path(__file__).resolve().parent / "native" / f"libnedo_core_{arch}.{ext}"


def compile_native_library() -> tuple[bool, str]:
    """Compile nedo_core.c into a platform shared library. Returns (success, message)."""
    src = Path(__file__).resolve().parent / "native" / "nedo_core.c"
    dst = native_lib_path()
    if not src.exists():
        return False, f"Source not found: {src}"

    sys_name = platform.system()
    cmds: list[list[str]] = []
    cleanup_linker = False
    if sys_name == "Darwin":
        cmds.append([
            "clang", "-O3", "-ffast-math", "-fblocks", "-shared", "-fPIC",
            str(src), "-o", str(dst),
            "-framework", "Accelerate", "-lm",
        ])
    elif sys_name == "Linux":
        cmds.append([
            "cc", "-O3", "-ffast-math", "-shared", "-fPIC",
            str(src), "-o", str(dst), "-lm", "-lpthread",
        ])
    elif sys_name == "Windows":
        import shutil
        clang_cl = shutil.which("clang-cl") or r"C:\Program Files\LLVM\bin\clang-cl.exe"
        if Path(clang_cl).exists():
            cmds.append([
                clang_cl, "/nologo", "/O2", "/LD", "/MT", "/D_CRT_SECURE_NO_WARNINGS",
                str(src), f"/Fe:{dst}",
            ])
        cmds.append(["clang", "-O3", "-shared", str(src), "-o", str(dst)])
        cmds.append([
            "cl", "/nologo", "/O2", "/LD", "/MT", "/D_CRT_SECURE_NO_WARNINGS",
            str(src), f"/Fe:{dst}",
        ])
        cleanup_linker = True
    else:
        return False, f"Unsupported platform: {sys_name}"

    last_err = "C compiler (clang/cc) not found; using pure NumPy fallback."
    for cmd in cmds:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=str(dst.parent))
            if res.returncode != 0:
                err_txt = (res.stderr or res.stdout or "").strip()
                last_err = f"Compiler failed ({res.returncode}): {err_txt}"
                continue
            if cleanup_linker:
                for ext in (".lib", ".exp", ".obj", ".pdb"):
                    for extra in dst.parent.glob(f"*{ext}"):
                        try:
                            extra.unlink()
                        except OSError:
                            pass
            global _CACHED_BACKEND, _TRIED_LOAD, _TRIED_PATH_KEY
            _CACHED_BACKEND = None
            _TRIED_LOAD = False
            _TRIED_PATH_KEY = None
            return True, f"Built {dst.name}"
        except FileNotFoundError:
            continue
        except Exception as exc:
            last_err = str(exc)
    return False, last_err


class NativeBackend:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib_path = lib_path

        self.lib.nedo_backend_info.restype = ctypes.c_char_p
        self.name = self.lib.nedo_backend_info().decode("utf-8", errors="replace")

        self.lib.nedo_vertex_grad.argtypes = [
            ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, _C_F32_P, _C_F32_P,
            ctypes.c_int, _C_F32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _C_F32_P,
        ]
        self.lib.nedo_vertex_grad.restype = None

        self.lib.nedo_cloth_elasticity_grad.argtypes = [
            ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_int, _C_I32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _C_F32_P,
        ]
        self.lib.nedo_cloth_elasticity_grad.restype = None

        self.lib.nedo_tet_elasticity_grad.argtypes = [
            ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_tet_elasticity_grad.restype = None

        self.lib.nedo_detect_self_contacts.argtypes = [
            ctypes.c_int, _C_F32_P,
            ctypes.c_int, _C_I32_P,
            ctypes.c_int, _C_I32_P,
            ctypes.c_int, _C_I64_P,
            ctypes.c_int, _C_I64_P,
            ctypes.c_float, ctypes.c_int,
            _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P, _C_I32_P,
        ]
        self.lib.nedo_detect_self_contacts.restype = None

        self.lib.nedo_cloth_contact_grad.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_cloth_contact_grad.restype = None

        self.lib.nedo_dat_project.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _C_F32_P, _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_int, _C_I32_P, _C_I32_P,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_dat_project.restype = ctypes.c_int

        self.lib.nedo_network_forward_d1.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P,
            _C_I32_P, _C_I32_P,
            *([_C_F32_P] * 24),
            _C_F32_P, _C_F32_P, _C_F32_P,
        ]
        self.lib.nedo_network_forward_d1.restype = ctypes.c_int

        self._has_cloth_ex = hasattr(self.lib, "nedo_cloth_elasticity_grad_ex")
        if self._has_cloth_ex:
            self.lib.nedo_cloth_elasticity_grad_ex.argtypes = [
                ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                ctypes.c_int, _C_I32_P, _C_F32_P,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P,
                _C_F32_P,
            ]
            self.lib.nedo_cloth_elasticity_grad_ex.restype = None

        self._has_tet_ex = hasattr(self.lib, "nedo_tet_elasticity_grad_ex")
        if self._has_tet_ex:
            self.lib.nedo_tet_elasticity_grad_ex.argtypes = [
                ctypes.c_int, _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
                ctypes.c_float, ctypes.c_float,
                _C_F32_P, _C_F32_P, _C_F32_P,
                _C_F32_P,
            ]
            self.lib.nedo_tet_elasticity_grad_ex.restype = None

        self._has_dn = hasattr(self.lib, "nedo_network_forward_dn")
        if self._has_dn:
            self.lib.nedo_network_forward_dn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P,
                _C_I32_P, _C_I32_P,
                *([_C_F32_P] * 4),
                *([_C_F32_PP] * 10),
                *([_C_F32_P] * 10),
                _C_F32_P, _C_F32_P, _C_F32_P,
            ]
            self.lib.nedo_network_forward_dn.restype = ctypes.c_int

        # Dynamically resizable contact candidate buffers (never silently drops pairs!)
        self._max_pairs = 65536
        self._hard_cap_pairs = 2_097_152
        self._vt_v_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._vt_f_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_a_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_b_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._counts_buf = np.zeros(4, dtype=np.int32)
        self.last_overflow_events = 0

    @staticmethod
    def _f32(arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_float):
        if arr is None or arr.size == 0:
            return ctypes.cast(0, _C_F32_P)
        return arr.ctypes.data_as(_C_F32_P)

    @staticmethod
    def _i32(arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_int32):
        if arr is None or arr.size == 0:
            return ctypes.cast(0, _C_I32_P)
        return arr.ctypes.data_as(_C_I32_P)

    @staticmethod
    def _i64(arr: np.ndarray | None) -> ctypes.POINTER(ctypes.c_int64):
        if arr is None or arr.size == 0:
            return ctypes.cast(0, _C_I64_P)
        return arr.ctypes.data_as(_C_I64_P)

    def supports_network(self, net: LearnedOptimizer) -> bool:
        if self._has_dn:
            return net.depth >= 1
        return net.depth == 1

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
            len(x), self._f32(x), self._f32(inertial), self._f32(current), self._f32(mass),
            float(dt), self._f32(gravity_vec), self._f32(wind_force),
            k, self._f32(bp), self._f32(bd), self._f32(bn),
            float(body_radius), float(body_stiffness), float(friction), float(friction_eps),
            self._f32(out_grad),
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
        if self._has_cloth_ex and (
            face_mu is not None or face_bulk is not None or face_slope is not None or rest_angle is not None
        ):
            self.lib.nedo_cloth_elasticity_grad_ex(
                len(x), self._f32(x),
                len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
                len(hinges), self._i32(hinges), self._f32(bending_weight),
                float(mu), float(bulk), float(slope),
                self._f32(face_mu), self._f32(face_bulk), self._f32(face_slope), self._f32(rest_angle),
                self._f32(grad),
            )
            return
        self.lib.nedo_cloth_elasticity_grad(
            len(x), self._f32(x),
            len(faces), self._i32(faces), self._f32(dm_inv), self._f32(area),
            len(hinges), self._i32(hinges), self._f32(bending_weight),
            float(mu), float(bulk), float(slope), self._f32(grad),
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
        if self._has_tet_ex and (
            stiffness_scale is not None or tet_mu is not None or tet_lam is not None
        ):
            self.lib.nedo_tet_elasticity_grad_ex(
                len(x), self._f32(x), len(tets), self._i32(tets), self._f32(dm_inv), self._f32(volume),
                float(mu), float(lam),
                self._f32(stiffness_scale), self._f32(tet_mu), self._f32(tet_lam),
                self._f32(grad),
            )
            return
        self.lib.nedo_tet_elasticity_grad(
            len(x), self._f32(x), len(tets), self._i32(tets), self._f32(dm_inv), self._f32(volume),
            float(mu), float(lam), self._f32(grad),
        )

    def _grow_contact_buffers(self, new_cap: int) -> None:
        self._max_pairs = min(new_cap, self._hard_cap_pairs)
        self._vt_v_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._vt_f_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_a_buf = np.empty(self._max_pairs, dtype=np.int32)
        self._ee_b_buf = np.empty(self._max_pairs, dtype=np.int32)

    def detect_self_contacts(
        self,
        positions: np.ndarray,
        faces: np.ndarray,
        edges: np.ndarray,
        vt_filter: np.ndarray,
        ee_filter: np.ndarray,
        query_radius: float,
    ) -> ContactPairs:
        while True:
            self._counts_buf[:] = 0
            self.lib.nedo_detect_self_contacts(
                len(positions), self._f32(positions),
                len(faces), self._i32(faces),
                len(edges), self._i32(edges),
                len(vt_filter), self._i64(vt_filter),
                len(ee_filter), self._i64(ee_filter),
                float(query_radius), self._max_pairs,
                self._i32(self._vt_v_buf), self._i32(self._vt_f_buf),
                self._i32(self._ee_a_buf), self._i32(self._ee_b_buf),
                self._i32(self._counts_buf),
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
    ) -> None:
        self.lib.nedo_cloth_contact_grad(
            len(x), len(faces), len(edges),
            self._f32(x), self._f32(current), self._i32(faces), self._i32(edges),
            len(pairs.vertex_ids), self._i32(pairs.vertex_ids), self._i32(pairs.face_ids),
            len(pairs.edge_a), self._i32(pairs.edge_a), self._i32(pairs.edge_b),
            float(radius), float(stiffness), float(friction), float(friction_eps),
            float(dt), float(edge_eps), self._f32(grad),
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
        refresh = self.lib.nedo_dat_project(
            len(current), len(faces), len(edges),
            self._f32(snapshot.reference), self._f32(proposed), self._f32(current),
            self._i32(faces), self._i32(edges),
            len(pairs.vertex_ids), self._i32(pairs.vertex_ids), self._i32(pairs.face_ids),
            len(pairs.edge_a), self._i32(pairs.edge_a), self._i32(pairs.edge_b),
            float(query_radius), float(gamma), self._f32(out),
        )
        return out, bool(refresh)

    def network_forward(
        self,
        net: LearnedOptimizer,
        grad: np.ndarray,
        history: History,
        pinned: np.ndarray,
        graph: MeshGraph,
    ) -> tuple[np.ndarray, History]:
        n = len(grad)
        raw_grad = np.empty((n, 3), dtype=np.float32)
        update = np.empty((n, 3), dtype=np.float32)
        log_scale = np.empty((1, 3), dtype=np.float32)
        pin_u8 = np.ascontiguousarray(pinned, dtype=np.uint8)

        if net.depth == 1:
            b0 = net.blocks[0]
            rc = self.lib.nedo_network_forward_d1(
                n, net.width,
                self._f32(grad),
                self._f32(history.last_gradient),
                self._f32(history.last_update),
                self._f32(history.log_scale),
                pin_u8.ctypes.data_as(_C_U8_P),
                self._i32(graph.neighbors),
                self._i32(graph.row_ptr),
                self._f32(net.enc_w0), self._f32(net.enc_b0),
                self._f32(net.enc_w2), self._f32(net.enc_b2),
                self._f32(b0["norm1_w"]), self._f32(b0["norm1_b"]),
                self._f32(b0["proj_w"]), self._f32(b0["proj_b"]),
                self._f32(b0["norm2_w"]), self._f32(b0["norm2_b"]),
                self._f32(b0["mlp_w0"]), self._f32(b0["mlp_b0"]),
                self._f32(b0["mlp_w2"]), self._f32(b0["mlp_b2"]),
                self._f32(net.out_norm_w), self._f32(net.out_norm_b),
                self._f32(net.dir_w0), self._f32(net.dir_b0),
                self._f32(net.dir_w2), self._f32(net.dir_b2),
                self._f32(net.scl_w0), self._f32(net.scl_b0),
                self._f32(net.scl_w2), self._f32(net.scl_b2),
                self._f32(raw_grad),
                self._f32(update),
                self._f32(log_scale),
            )
        elif self._has_dn:
            d = net.depth
            ptr_arr_t = _C_F32_P * d
            def _ptrs(key: str):
                return ptr_arr_t(*(self._f32(blk[key]) for blk in net.blocks))

            rc = self.lib.nedo_network_forward_dn(
                n, net.width, d,
                self._f32(grad),
                self._f32(history.last_gradient),
                self._f32(history.last_update),
                self._f32(history.log_scale),
                pin_u8.ctypes.data_as(_C_U8_P),
                self._i32(graph.neighbors),
                self._i32(graph.row_ptr),
                self._f32(net.enc_w0), self._f32(net.enc_b0),
                self._f32(net.enc_w2), self._f32(net.enc_b2),
                _ptrs("norm1_w"), _ptrs("norm1_b"),
                _ptrs("proj_w"), _ptrs("proj_b"),
                _ptrs("norm2_w"), _ptrs("norm2_b"),
                _ptrs("mlp_w0"), _ptrs("mlp_b0"),
                _ptrs("mlp_w2"), _ptrs("mlp_b2"),
                self._f32(net.out_norm_w), self._f32(net.out_norm_b),
                self._f32(net.dir_w0), self._f32(net.dir_b0),
                self._f32(net.dir_w2), self._f32(net.dir_b2),
                self._f32(net.scl_w0), self._f32(net.scl_b0),
                self._f32(net.scl_w2), self._f32(net.scl_b2),
                self._f32(raw_grad),
                self._f32(update),
                self._f32(log_scale),
            )
        else:
            rc = -1

        if rc != 0:
            return net.forward(grad, history, pinned, graph)
        return update, History(raw_grad, update, log_scale)


_CACHED_BACKEND: NativeBackend | None = None
_TRIED_LOAD = False
_TRIED_PATH_KEY: tuple[str, int, int] | None = None


def _lib_key(path: Path) -> tuple[str, int, int] | None:
    """Fingerprint the native library so a newly added/replaced DLL is re-probed."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def get_native_backend(force_reload: bool = False) -> NativeBackend | None:
    global _CACHED_BACKEND, _TRIED_LOAD, _TRIED_PATH_KEY
    path = native_lib_path()
    key = _lib_key(path)
    if key != _TRIED_PATH_KEY:
        _TRIED_PATH_KEY = key
        _TRIED_LOAD = False
        _CACHED_BACKEND = None
    if _CACHED_BACKEND is not None and not force_reload:
        return _CACHED_BACKEND
    if _TRIED_LOAD and not force_reload:
        return None
    _TRIED_LOAD = True
    if not path.exists():
        return None
    try:
        _CACHED_BACKEND = NativeBackend(path)
        return _CACHED_BACKEND
    except Exception:
        return None
