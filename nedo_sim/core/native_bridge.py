"""ctypes bridge to optional compiled libnedo_core shared library with automatic NumPy fallback."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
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


def _find_windows_vcvars64() -> Path | None:
    """Locate Visual Studio / BuildTools vcvars64.bat on Windows if installed."""
    candidates: list[Path] = []
    vswhere = shutil.which("vswhere") or r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if Path(vswhere).exists():
        try:
            res = subprocess.run(
                [
                    vswhere,
                    "-latest",
                    "-products", "*",
                    "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property", "installationPath",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            inst = (res.stdout or "").strip()
            if inst:
                candidates.append(Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")
        except Exception:
            pass

    for year in ("2022", "2019"):
        for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
            for pf in (r"C:\Program Files", r"C:\Program Files (x86)"):
                candidates.append(
                    Path(pf) / "Microsoft Visual Studio" / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                )

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _capture_vcvars64_env(vcvars: Path) -> dict[str, str] | None:
    """Capture environment variables initialized by vcvars64.bat."""
    try:
        res = subprocess.run(
            f'call "{vcvars}" >nul 2>&1 && set',
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not res.stdout:
            return None
        env = os.environ.copy()
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k:
                    env[k] = v
        return env
    except Exception:
        return None


def compile_native_library() -> tuple[bool, str]:
    """Compile nedo_core.c into a platform shared library. Returns (success, message)."""
    src = Path(__file__).resolve().parent / "native" / "nedo_core.c"
    dst = native_lib_path()
    if not src.exists():
        return False, f"Source not found: {src}"

    sys_name = platform.system()
    attempts: list[tuple[list[str], dict[str, str] | None]] = []
    cleanup_linker = False
    if sys_name == "Darwin":
        attempts.append(([
            "clang", "-O3", "-ffast-math", "-fblocks", "-shared", "-fPIC",
            str(src), "-o", str(dst),
            "-framework", "Accelerate", "-lm",
        ], None))
    elif sys_name == "Linux":
        attempts.append(([
            "cc", "-O3", "-ffast-math", "-shared", "-fPIC",
            str(src), "-o", str(dst), "-lm", "-lpthread",
        ], None))
    elif sys_name == "Windows":
        vc_env: dict[str, str] | None = None
        if not os.environ.get("LIB") or not (shutil.which("cl") or shutil.which("clang-cl")):
            vcvars = _find_windows_vcvars64()
            if vcvars is not None:
                vc_env = _capture_vcvars64_env(vcvars)

        def _find_tool(name: str, fallback: str | None = None) -> str | None:
            path_arg = vc_env.get("PATH") if vc_env else None
            found = shutil.which(name, path=path_arg) or shutil.which(name)
            if found:
                return found
            if fallback and Path(fallback).exists():
                return fallback
            return None

        clang_cl = _find_tool("clang-cl", r"C:\Program Files\LLVM\bin\clang-cl.exe")
        cl_exe = _find_tool("cl")
        clang_exe = _find_tool("clang")

        if clang_cl:
            attempts.append(([
                clang_cl, "/nologo", "/O2", "/LD", "/MT", "/D_CRT_SECURE_NO_WARNINGS",
                str(src), f"/Fe:{dst}",
            ], vc_env))
        if cl_exe:
            attempts.append(([
                cl_exe, "/nologo", "/O2", "/LD", "/MT", "/D_CRT_SECURE_NO_WARNINGS",
                str(src), f"/Fe:{dst}",
            ], vc_env))
        if clang_exe:
            attempts.append(([clang_exe, "-O3", "-shared", str(src), "-o", str(dst)], vc_env))
        cleanup_linker = True
    else:
        return False, f"Unsupported platform: {sys_name}"

    if sys_name == "Windows":
        last_err = (
            "No C compiler (clang-cl / Visual Studio Build Tools / clang) found on Windows. "
            "Install the universal nedo_sim-*.zip release from GitHub Releases or install VS Build Tools."
        )
    else:
        last_err = "C compiler (clang/cc) not found; using pure NumPy fallback."

    for cmd, run_env in attempts:
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                cwd=str(dst.parent),
                env=run_env,
            )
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
            global _CACHED_BACKEND, _TRIED_LOAD, _TRIED_PATH_KEY, _LAST_LOAD_ERROR
            _CACHED_BACKEND = None
            _TRIED_LOAD = False
            _TRIED_PATH_KEY = None
            _LAST_LOAD_ERROR = ""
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
        self._net_ptr_cache: dict[int, tuple] = {}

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

    def _get_net_ptrs(self, net: LearnedOptimizer) -> tuple:
        key = id(net)
        cached = self._net_ptr_cache.get(key)
        if cached is not None and cached[0] is net and cached[1] == net.depth:
            return cached[2]

        if net.depth == 1:
            b0 = net.blocks[0]
            ptrs = (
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
            )
        else:
            d = net.depth
            ptr_arr_t = _C_F32_P * d
            def _ptrs(attr: str):
                return ptr_arr_t(*(self._f32(blk[attr]) for blk in net.blocks))
            ptrs = (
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
            )
        if len(self._net_ptr_cache) > 16:
            self._net_ptr_cache.clear()
        self._net_ptr_cache[key] = (net, net.depth, ptrs)
        return ptrs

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
        raw_grad = np.empty((n, 3), dtype=np.float32)
        update = np.empty((n, 3), dtype=np.float32)
        log_scale = np.empty((1, 3), dtype=np.float32)
        pin_u8 = pinned_u8 if pinned_u8 is not None else np.ascontiguousarray(pinned, dtype=np.uint8)

        if net.depth == 1:
            w_ptrs = self._get_net_ptrs(net)
            rc = self.lib.nedo_network_forward_d1(
                n, net.width,
                self._f32(grad),
                self._f32(history.last_gradient),
                self._f32(history.last_update),
                self._f32(history.log_scale),
                pin_u8.ctypes.data_as(_C_U8_P),
                self._i32(graph.neighbors),
                self._i32(graph.row_ptr),
                *w_ptrs,
                self._f32(raw_grad),
                self._f32(update),
                self._f32(log_scale),
            )
        elif self._has_dn:
            w_ptrs = self._get_net_ptrs(net)
            rc = self.lib.nedo_network_forward_dn(
                n, net.width, net.depth,
                self._f32(grad),
                self._f32(history.last_gradient),
                self._f32(history.last_update),
                self._f32(history.log_scale),
                pin_u8.ctypes.data_as(_C_U8_P),
                self._i32(graph.neighbors),
                self._i32(graph.row_ptr),
                *w_ptrs,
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
_LAST_LOAD_ERROR: str = ""
_NUMPY_HAS_BLAS: bool | None = None


def _lib_key(path: Path) -> tuple[str, int, int] | None:
    """Fingerprint the native library so a newly added/replaced DLL is re-probed."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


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


def get_native_backend(force_reload: bool = False) -> NativeBackend | None:
    global _CACHED_BACKEND, _TRIED_LOAD, _TRIED_PATH_KEY, _LAST_LOAD_ERROR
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
        _LAST_LOAD_ERROR = f"Missing native binary ({path.name})"
        return None
    try:
        _CACHED_BACKEND = NativeBackend(path)
        _LAST_LOAD_ERROR = ""
        return _CACHED_BACKEND
    except Exception as exc:
        _LAST_LOAD_ERROR = f"Failed to load {path.name}: {exc}"
        print(f"[NeDO] {_LAST_LOAD_ERROR}")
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
        warn = (
            "Native accelerator unavailable and Blender NumPy has no BLAS "
            "(expect ~20-40x slower matmuls). Install the universal release ZIP from GitHub Releases or compile native."
        )
    elif use_native and err:
        warn = err
    else:
        warn = ""
    return label, False, warn
