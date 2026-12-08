#!/usr/bin/env python3
"""Offline, fail-closed converter from official NeDO PyTorch checkpoints (.pt) to safe NumPy (.npz).

Security properties:
- Strict minimal pickle global allowlist: NO `builtins`, NO `os`, NO `subprocess`, NO silent fallback.
- Any unknown or unsupported global raises `UnsafeCheckpointError` immediately.
- Strict archive & decompressed size caps (prevents zip bombs).
- Safe bounds-checked storage indexing (no unchecked `as_strided` out-of-bounds memory reads).
- Validates full NeDO model schema and finiteness before writing `.npz`.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nedo_sim.core.weights import (
    MAX_ARCHIVE_BYTES,
    MAX_TENSOR_ELEMENTS,
    MAX_UNCOMPRESSED_BYTES,
    _validate_model_schema,
)


class UnsafeCheckpointError(ValueError):
    """Raised when a .pt checkpoint contains disallowed globals or malformed/unsafe metadata."""


_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
}


class _StoragePlaceholder:
    def __init__(self, key: str, dtype: np.dtype, numel: int):
        if not key.isalnum() or len(key) > 32:
            raise UnsafeCheckpointError(f"Invalid storage key: {key!r}")
        if numel < 0 or numel > MAX_TENSOR_ELEMENTS:
            raise UnsafeCheckpointError(f"Invalid storage numel: {numel}")
        self.key = key
        self.dtype = dtype
        self.numel = numel


def _rebuild_tensor_v2(
    storage: _StoragePlaceholder,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> dict[str, Any]:
    if not isinstance(storage, _StoragePlaceholder):
        raise UnsafeCheckpointError("Tensor storage must be a valid storage placeholder")
    offset = int(storage_offset)
    if offset < 0:
        raise UnsafeCheckpointError(f"Negative storage_offset: {offset}")
    dims = tuple(int(s) for s in size)
    strides = tuple(int(s) for s in stride)
    if len(dims) != len(strides) or len(dims) > 4:
        raise UnsafeCheckpointError(f"Invalid tensor rank/strides: size={dims}, stride={strides}")
    if any(d < 0 for d in dims) or any(s < 0 for s in strides):
        raise UnsafeCheckpointError(f"Negative tensor dimension or stride: size={dims}, stride={strides}")
    return {
        "__nedo_tensor__": True,
        "key": storage.key,
        "dtype": storage.dtype,
        "storage_numel": storage.numel,
        "offset": offset,
        "size": dims,
        "stride": strides,
    }


class _RestrictedTorchUnpickler(pickle.Unpickler):
    """Fail-closed unpickler permitting ONLY OrderedDict, _rebuild_tensor_v2, and float Storages."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name in _STORAGE_DTYPES:
            return _STORAGE_DTYPES[name]
        # Fail closed on EVERYTHING else (including all builtins!)
        raise UnsafeCheckpointError(f"Disallowed pickle global: {module}.{name}")

    def persistent_load(self, pid: Any) -> Any:
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            _, storage_type, key, _location, numel = pid[:5]
            if storage_type not in (np.float32, np.float64, np.float16):
                raise UnsafeCheckpointError(f"Unsupported storage type: {storage_type!r}")
            return _StoragePlaceholder(str(key), np.dtype(storage_type), int(numel))
        raise UnsafeCheckpointError(f"Unsupported persistent id: {pid!r}")


def _materialize_tensor_safe(spec: dict[str, Any], zf: zipfile.ZipFile, prefix: str) -> np.ndarray:
    entry_name = f"{prefix}data/{spec['key']}"
    info = zf.getinfo(entry_name)
    if info.file_size > MAX_UNCOMPRESSED_BYTES:
        raise UnsafeCheckpointError(f"Storage entry {entry_name!r} exceeds size limit")
    raw = zf.read(entry_name)
    dtype = spec["dtype"]
    itemsize = np.dtype(dtype).itemsize
    if len(raw) % itemsize != 0:
        raise UnsafeCheckpointError(f"Storage {entry_name!r} byte length not aligned to {dtype}")

    arr = np.frombuffer(raw, dtype=dtype)
    offset = spec["offset"]
    size = spec["size"]
    stride = spec["stride"]

    if not size:
        if offset >= len(arr):
            raise UnsafeCheckpointError("Scalar tensor offset out of bounds")
        return np.asarray(arr[offset], dtype=np.float32)

    numel = 1
    for d in size:
        numel *= d
        if numel > MAX_TENSOR_ELEMENTS:
            raise UnsafeCheckpointError(f"Tensor size {size} exceeds MAX_TENSOR_ELEMENTS")

    if numel == 0:
        return np.empty(size, dtype=np.float32)

    # Exact bounds verification BEFORE any strided view!
    max_index = offset + sum((d - 1) * s for d, s in zip(size, stride))
    if offset < 0 or max_index >= len(arr):
        raise UnsafeCheckpointError(
            f"Tensor bounds [{offset}..{max_index}] exceed backing storage length {len(arr)}"
        )

    # Compute expected C-contiguous strides; if contiguous, use plain slice (no as_strided needed)
    expected_c_strides = []
    acc = 1
    for d in reversed(size):
        expected_c_strides.append(acc)
        acc *= d
    expected_c_strides.reverse()

    if tuple(stride) == tuple(expected_c_strides):
        return np.ascontiguousarray(arr[offset : offset + numel].reshape(size), dtype=np.float32)

    # Explicit index-gather for non-contiguous views (zero unchecked pointer arithmetic)
    grids = np.meshgrid(*[np.arange(d, dtype=np.int64) for d in size], indexing="ij")
    flat_idx = np.full(size, offset, dtype=np.int64)
    for g, s in zip(grids, stride):
        flat_idx += g * s
    return np.ascontiguousarray(arr[flat_idx], dtype=np.float32)


def load_pt_checkpoint_safe(pt_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Safely load a NeDO .pt checkpoint using a strict fail-closed unpickler."""
    size = pt_path.stat().st_size
    if size <= 0 or size > MAX_ARCHIVE_BYTES:
        raise UnsafeCheckpointError(f"Archive size {size} exceeds limit {MAX_ARCHIVE_BYTES}")

    with zipfile.ZipFile(pt_path, "r") as zf:
        total_uncomp = 0
        for info in zf.infolist():
            if info.file_size < 0 or info.file_size > MAX_UNCOMPRESSED_BYTES:
                raise UnsafeCheckpointError(f"Entry {info.filename!r} exceeds size limit")
            total_uncomp += info.file_size
            if total_uncomp > MAX_UNCOMPRESSED_BYTES:
                raise UnsafeCheckpointError("Decompressed archive size exceeds limit")

        pkl_name = next((n for n in zf.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise UnsafeCheckpointError(f"No data.pkl found inside {pt_path}")
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        data = _RestrictedTorchUnpickler(io.BytesIO(pkl_bytes)).load()

        if isinstance(data, dict) and "network" in data and isinstance(data["network"], dict):
            state_dict = data["network"]
            net_cfg = (data.get("config") or {}).get("network") or {}
        elif isinstance(data, dict):
            state_dict = data
            net_cfg = {}
        else:
            raise UnsafeCheckpointError(f"Unexpected checkpoint payload type: {type(data)}")

        weights: dict[str, np.ndarray] = {}
        for k, v in state_dict.items():
            if not isinstance(k, str):
                raise UnsafeCheckpointError(f"Non-string state_dict key: {k!r}")
            if isinstance(v, dict) and v.get("__nedo_tensor__"):
                weights[k] = _materialize_tensor_safe(v, zf, prefix)

        validated_cfg = _validate_model_schema(weights, net_cfg)
        return weights, validated_cfg


def convert_pt_to_npz(pt_path: Path, npz_path: Path) -> None:
    weights, net_cfg = load_pt_checkpoint_safe(pt_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(weights)
    payload["__config_json__"] = np.array(json.dumps(net_cfg))
    np.savez_compressed(npz_path, **payload)
    h = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    total_params = sum(int(v.size) for v in weights.values())
    print(f"Converted {pt_path.name} -> {npz_path}")
    print(f"  Config: {net_cfg}")
    print(f"  Tensors: {len(weights)}, Total params: {total_params:,}")
    print(f"  Output SHA-256: {h}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "reference_nedo/checkpoints/2026-12-05.pt"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "nedo_sim/weights/nedo_2026_12_05.npz"
    convert_pt_to_npz(src, dst)


if __name__ == "__main__":
    main()
