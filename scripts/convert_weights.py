#!/usr/bin/env python3
"""Pure-Python converter from official NeDO PyTorch checkpoints (.pt) to NumPy (.npz).

Requires NO PyTorch installation — reads PyTorch's standard zip+pickle format directly.
"""
from __future__ import annotations

import io
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


_STORAGE_DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "IntStorage": np.int32,
    "LongStorage": np.int64,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _StoragePlaceholder:
    def __init__(self, key: str, dtype: np.dtype, numel: int):
        self.key = key
        self.dtype = dtype
        self.numel = numel


def _rebuild_tensor_v2(
    storage: _StoragePlaceholder,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: Any,
    metadata: Any = None,
) -> dict[str, Any]:
    return {
        "__nedo_tensor__": True,
        "key": storage.key,
        "dtype": storage.dtype,
        "offset": int(storage_offset),
        "size": tuple(int(s) for s in size),
        "stride": tuple(int(s) for s in stride),
    }


from collections import OrderedDict


class _TorchUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name in _STORAGE_DTYPES:
            return _STORAGE_DTYPES[name]
        if module == "builtins":
            return super().find_class(module, name)
        return lambda *args, **kwargs: None

    def persistent_load(self, pid: Any) -> Any:
        # Standard PyTorch persistent_id: ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            _, storage_type, key, _location, numel = pid[:5]
            dtype = storage_type if isinstance(storage_type, type) else np.float32
            return _StoragePlaceholder(str(key), np.dtype(dtype), int(numel))
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")


def _materialize_tensor(spec: dict[str, Any], zf: zipfile.ZipFile, prefix: str) -> np.ndarray:
    raw = zf.read(f"{prefix}data/{spec['key']}")
    dtype = spec["dtype"]
    arr = np.frombuffer(raw, dtype=dtype)
    offset = spec["offset"]
    size = spec["size"]
    if not size:
        return arr[offset].copy()
    numel = int(np.prod(size))
    # Handle contiguous (standard in saved checkpoints) or strided views
    stride = spec["stride"]
    itemsize = np.dtype(dtype).itemsize
    byte_strides = tuple(s * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(
        arr[offset:], shape=size, strides=byte_strides
    )
    return np.ascontiguousarray(view, dtype=np.float32)


def load_pt_checkpoint_pure_python(pt_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a NeDO .pt checkpoint into {param_name: np.ndarray} and config dict without PyTorch."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"No data.pkl found inside {pt_path}")
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        data = _TorchUnpickler(io.BytesIO(pkl_bytes)).load()

        # Support both full checkpoint dict {"network": ..., "config": ...} and bare state_dict
        if isinstance(data, dict) and "network" in data and isinstance(data["network"], dict):
            state_dict = data["network"]
            net_cfg = (data.get("config") or {}).get("network") or {}
        elif isinstance(data, dict):
            state_dict = data
            net_cfg = {}
        else:
            raise ValueError(f"Unexpected checkpoint payload type: {type(data)}")

        weights: dict[str, np.ndarray] = {}
        for k, v in state_dict.items():
            if isinstance(v, dict) and v.get("__nedo_tensor__"):
                weights[k] = _materialize_tensor(v, zf, prefix)

        if not net_cfg and "input_encoder.0.weight" in weights:
            width = int(weights["input_encoder.0.weight"].shape[0])
            depth = sum(1 for k in weights if k.startswith("blocks.") and k.endswith(".norm1.weight"))
            net_cfg = {"width": width, "depth": depth, "initial_scale": 1e-4}

        return weights, net_cfg


def convert_pt_to_npz(pt_path: Path, npz_path: Path) -> None:
    weights, net_cfg = load_pt_checkpoint_pure_python(pt_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(weights)
    payload["__config_json__"] = np.array(json.dumps(net_cfg))
    np.savez_compressed(npz_path, **payload)
    total_params = sum(int(v.size) for v in weights.values())
    print(f"Converted {pt_path.name} -> {npz_path}")
    print(f"  Config: {net_cfg}")
    print(f"  Tensors: {len(weights)}, Total params: {total_params:,}")
    for k, v in sorted(weights.items()):
        print(f"    {k:36s} {str(v.shape):16s} {v.dtype} min={v.min():.4f} max={v.max():.4f}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "reference_nedo/checkpoints/2026-12-05.pt"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "nedo_sim/weights/nedo_2026_12_05.npz"
    convert_pt_to_npz(src, dst)


if __name__ == "__main__":
    main()
