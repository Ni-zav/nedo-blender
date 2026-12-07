"""ctypes bridge to optional compiled libnedo_core shared library with automatic NumPy fallback."""
from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from .network import History, LearnedOptimizer, MeshGraph


_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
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
    if sys_name == "Darwin":
        cmd = [
            "clang", "-O3", "-ffast-math", "-shared", "-fPIC",
            str(src), "-o", str(dst),
            "-framework", "Accelerate", "-lm",
        ]
    elif sys_name == "Linux":
        cmd = ["cc", "-O3", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(dst), "-lm"]
    elif sys_name == "Windows":
        cmd = ["clang", "-O3", "-shared", str(src), "-o", str(dst)]
    else:
        return False, f"Unsupported platform: {sys_name}"

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return False, f"Compiler failed ({res.returncode}): {res.stderr.strip()}"
        global _CACHED_BACKEND
        _CACHED_BACKEND = None
        return True, f"Built {dst.name}"
    except FileNotFoundError:
        return False, "C compiler (clang/cc) not found; using pure NumPy fallback."
    except Exception as exc:
        return False, str(exc)


class NativeBackend:
    def __init__(self, lib_path: Path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib_path = lib_path

        self.lib.nedo_backend_info.restype = ctypes.c_char_p
        self.name = self.lib.nedo_backend_info().decode("utf-8", errors="replace")

        self.lib.nedo_cloth_elasticity_grad.argtypes = [
            _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_int, _C_I32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _C_F32_P,
        ]
        self.lib.nedo_cloth_elasticity_grad.restype = None

        self.lib.nedo_tet_elasticity_grad.argtypes = [
            _C_F32_P, ctypes.c_int, _C_I32_P, _C_F32_P, _C_F32_P,
            ctypes.c_float, ctypes.c_float, _C_F32_P,
        ]
        self.lib.nedo_tet_elasticity_grad.restype = None

        self.lib.nedo_network_forward_d1.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _C_F32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P,
            _C_I32_P, _C_I32_P,
            *([_C_F32_P] * 24),
            _C_F32_P, _C_F32_P, _C_F32_P,
        ]
        self.lib.nedo_network_forward_d1.restype = ctypes.c_int

    @staticmethod
    def _f32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
        return arr.ctypes.data_as(_C_F32_P)

    @staticmethod
    def _i32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
        return arr.ctypes.data_as(_C_I32_P)

    def supports_network(self, net: LearnedOptimizer) -> bool:
        return net.depth == 1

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
    ) -> None:
        self.lib.nedo_cloth_elasticity_grad(
            self._f32(x),
            len(faces),
            self._i32(faces),
            self._f32(dm_inv),
            self._f32(area),
            len(hinges),
            self._i32(hinges),
            self._f32(bending_weight),
            float(mu),
            float(bulk),
            float(slope),
            self._f32(grad),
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
    ) -> None:
        self.lib.nedo_tet_elasticity_grad(
            self._f32(x),
            len(tets),
            self._i32(tets),
            self._f32(dm_inv),
            self._f32(volume),
            float(mu),
            float(lam),
            self._f32(grad),
        )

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
        if rc != 0:
            return net.forward(grad, history, pinned, graph)
        return update, History(raw_grad, update, log_scale)


_CACHED_BACKEND: NativeBackend | None = None
_TRIED_LOAD = False


def get_native_backend(force_reload: bool = False) -> NativeBackend | None:
    global _CACHED_BACKEND, _TRIED_LOAD
    if _CACHED_BACKEND is not None and not force_reload:
        return _CACHED_BACKEND
    if _TRIED_LOAD and not force_reload:
        return None
    _TRIED_LOAD = True
    path = native_lib_path()
    if not path.exists():
        return None
    try:
        _CACHED_BACKEND = NativeBackend(path)
        return _CACHED_BACKEND
    except Exception:
        return None
