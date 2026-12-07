"""Weight loader supporting both bundled .npz and official PyTorch .pt checkpoints without PyTorch."""
from __future__ import annotations

from collections import OrderedDict
import io
import json
import pickle
from pathlib import Path
from typing import Any
import zipfile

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
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            _, storage_type, key, _location, numel = pid[:5]
            dtype = storage_type if isinstance(storage_type, type) else np.float32
            return _StoragePlaceholder(str(key), np.dtype(dtype), int(numel))
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")


def _load_pt_pure_python(pt_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_name = next((n for n in zf.namelist() if n.endswith("data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"Invalid PyTorch checkpoint (missing data.pkl): {pt_path}")
        prefix = pkl_name[: -len("data.pkl")]
        data = _TorchUnpickler(io.BytesIO(zf.read(pkl_name))).load()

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
                raw = zf.read(f"{prefix}data/{v['key']}")
                arr = np.frombuffer(raw, dtype=v["dtype"])
                offset = v["offset"]
                size = v["size"]
                if not size:
                    weights[k] = np.asarray(arr[offset], dtype=np.float32)
                else:
                    itemsize = np.dtype(v["dtype"]).itemsize
                    byte_strides = tuple(s * itemsize for s in v["stride"])
                    view = np.lib.stride_tricks.as_strided(
                        arr[offset:], shape=size, strides=byte_strides
                    )
                    weights[k] = np.ascontiguousarray(view, dtype=np.float32)

        if not net_cfg and "input_encoder.0.weight" in weights:
            width = int(weights["input_encoder.0.weight"].shape[0])
            depth = sum(
                1 for k in weights if k.startswith("blocks.") and k.endswith(".norm1.weight")
            )
            net_cfg = {"width": width, "depth": depth, "initial_scale": 1e-4}

        return weights, net_cfg


def default_weights_path() -> Path:
    return Path(__file__).resolve().parent.parent / "weights" / "nedo_2026_12_05.npz"


def load_weights(path: str | Path | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load NeDO network weights from .npz or .pt without requiring PyTorch."""
    target = Path(path) if path else default_weights_path()
    if not target.exists():
        raise FileNotFoundError(f"NeDO weights file not found: {target}")

    if target.suffix.lower() == ".pt":
        return _load_pt_pure_python(target)

    with np.load(target, allow_pickle=False) as data:
        net_cfg: dict[str, Any] = {}
        if "__config_json__" in data:
            net_cfg = json.loads(str(data["__config_json__"]))
        weights = {
            k: np.ascontiguousarray(data[k], dtype=np.float32)
            for k in data.files
            if k != "__config_json__"
        }
        if not net_cfg and "input_encoder.0.weight" in weights:
            width = int(weights["input_encoder.0.weight"].shape[0])
            depth = sum(
                1 for k in weights if k.startswith("blocks.") and k.endswith(".norm1.weight")
            )
            net_cfg = {"width": width, "depth": depth, "initial_scale": 1e-4}
        return weights, net_cfg
