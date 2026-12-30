"""Safe, non-executable NeDO weight loader (.npz only, allow_pickle=False, SHA-256 verified).

Direct PyTorch (.pt) pickle deserialization is intentionally disabled inside Blender
to eliminate arbitrary code execution risks from untrusted checkpoints.
To convert an official NeDO .pt checkpoint to .npz offline, use `scripts/convert_weights.py`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

# Verified SHA-256 of bundled nedo_2026_12_05.npz (converted from zhojyu/nedo checkpoints/2026-12-05.pt)
BUNDLED_WEIGHTS_SHA256 = "6665e3b9d8669491e8de8759cb71a579cd96b47b0b83cbb63806e889453727c1"

BUNDLED_CHECKSUMS = {
    "2026-12-05": BUNDLED_WEIGHTS_SHA256,
    "2026-12-08": "f1252f1a0d71e7ddb4aa5246e161ed524d97d20b9a3e6fac110b3d69e4d1d666",
    "2026-12-28": "31b9256f4461829b37678e5199d7372faa5de454179954a39d0541a5c2e8e6f4",
}

# Strict safety limits against malformed/zip-bomb weight files
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024        # 16 MB compressed
MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024   # 64 MB decompressed total
MAX_TENSOR_ELEMENTS = 4_000_000             # 4M float32 (~16 MB per tensor)
MAX_NETWORK_WIDTH = 512
MAX_NETWORK_DEPTH = 8


def default_weights_path(checkpoint: str = "2026-12-05") -> Path:
    if checkpoint not in BUNDLED_CHECKSUMS:
        raise ValueError(f"Unknown bundled checkpoint {checkpoint!r}")
    return Path(__file__).resolve().parent.parent / "weights" / f"nedo_{checkpoint.replace('-', '_')}.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_zip_limits(path: Path) -> None:
    size = path.stat().st_size
    if size <= 0 or size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"Weight archive size ({size} bytes) exceeds limit ({MAX_ARCHIVE_BYTES} bytes)")
    with zipfile.ZipFile(path, "r") as zf:
        total_uncompressed = 0
        for info in zf.infolist():
            if info.file_size < 0 or info.file_size > MAX_UNCOMPRESSED_BYTES:
                raise ValueError(f"Weight archive entry {info.filename!r} exceeds size limit")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"Weight archive decompressed size exceeds limit ({MAX_UNCOMPRESSED_BYTES} bytes)"
                )


def _validate_model_schema(weights: dict[str, np.ndarray], net_cfg: dict[str, Any]) -> dict[str, Any]:
    if "input_encoder.0.weight" not in weights:
        raise ValueError("Invalid NeDO weights: missing 'input_encoder.0.weight'")

    w0 = weights["input_encoder.0.weight"]
    if w0.ndim != 2 or w0.shape[1] != 9:
        raise ValueError(f"Invalid input_encoder.0.weight shape {w0.shape}; expected (width, 9)")

    width = int(w0.shape[0])
    depth = sum(1 for k in weights if k.startswith("blocks.") and k.endswith(".norm1.weight"))
    if width <= 0 or width > MAX_NETWORK_WIDTH:
        raise ValueError(f"Unsupported NeDO network width {width} (max {MAX_NETWORK_WIDTH})")
    if depth <= 0 or depth > MAX_NETWORK_DEPTH:
        raise ValueError(f"Unsupported NeDO network depth {depth} (max {MAX_NETWORK_DEPTH})")

    expected_shapes: dict[str, tuple[int, ...]] = {
        "input_encoder.0.weight": (width, 9),
        "input_encoder.0.bias": (width,),
        "input_encoder.2.weight": (width, width),
        "input_encoder.2.bias": (width,),
        "output_norm.weight": (width,),
        "output_norm.bias": (width,),
        "direction_head.0.weight": (width, width),
        "direction_head.0.bias": (width,),
        "direction_head.2.weight": (3, width),
        "direction_head.2.bias": (3,),
        "scale_head.0.weight": (width, width),
        "scale_head.0.bias": (width,),
        "scale_head.2.weight": (3, width),
        "scale_head.2.bias": (3,),
    }
    for i in range(depth):
        p = f"blocks.{i}."
        expected_shapes.update({
            p + "norm1.weight": (width,),
            p + "norm1.bias": (width,),
            p + "projection.weight": (width, width),
            p + "projection.bias": (width,),
            p + "norm2.weight": (width,),
            p + "norm2.bias": (width,),
            p + "mlp.0.weight": (4 * width, width),
            p + "mlp.0.bias": (4 * width,),
            p + "mlp.2.weight": (width, 4 * width),
            p + "mlp.2.bias": (width,),
        })

    for key, exp_shape in expected_shapes.items():
        if key not in weights:
            raise ValueError(f"Missing required NeDO weight tensor: {key!r}")
        arr = weights[key]
        if arr.shape != exp_shape:
            raise ValueError(f"Weight {key!r} has shape {arr.shape}, expected {exp_shape}")
        if arr.size > MAX_TENSOR_ELEMENTS:
            raise ValueError(f"Weight {key!r} exceeds max tensor elements ({MAX_TENSOR_ELEMENTS})")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Weight {key!r} contains non-finite values (NaN/Inf)")

    initial_scale = float(net_cfg.get("initial_scale", 1e-4))
    if not (1e-10 <= initial_scale <= 1.0):
        raise ValueError(f"Invalid initial_scale {initial_scale}")

    return {"width": width, "depth": depth, "initial_scale": initial_scale}


def load_weights(
    path: str | Path | None = None,
    *,
    verify_bundled_checksum: bool = True,
    checkpoint: str = "2026-12-05",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load NeDO network weights strictly from a non-executable .npz file (allow_pickle=False)."""
    is_bundled = path is None or str(path).strip() == ""
    target = default_weights_path(checkpoint) if is_bundled else Path(path).expanduser().resolve()
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"NeDO weights file not found: {target}")

    if target.suffix.lower() == ".pt":
        raise ValueError(
            "Direct PyTorch .pt loading is disabled inside Blender for security "
            "(pickle deserialization). Convert the checkpoint offline using "
            "'scripts/convert_weights.py' to a safe .npz file first."
        )
    if target.suffix.lower() != ".npz":
        raise ValueError(f"Unsupported weight format {target.suffix!r}; only .npz is accepted.")

    bundled = {default_weights_path(k): v for k, v in BUNDLED_CHECKSUMS.items()}
    if target in bundled and verify_bundled_checksum:
        actual = sha256_file(target)
        if actual != bundled[target]:
            raise ValueError(
                f"Bundled weights integrity check failed!\n"
                f"  Expected SHA-256: {bundled[target]}\n"
                f"  Actual SHA-256:   {actual}"
            )

    _validate_zip_limits(target)

    with np.load(target, allow_pickle=False) as data:
        net_cfg: dict[str, Any] = {}
        if "__config_json__" in data:
            raw_cfg = data["__config_json__"]
            if raw_cfg.dtype.kind not in ("U", "S") or raw_cfg.ndim != 0:
                raise ValueError("Invalid __config_json__ metadata in .npz")
            parsed = json.loads(str(raw_cfg.item()))
            if not isinstance(parsed, dict):
                raise ValueError("Invalid __config_json__ object")
            net_cfg = parsed

        weights: dict[str, np.ndarray] = {}
        for k in data.files:
            if k == "__config_json__":
                continue
            arr = data[k]
            if arr.dtype.kind not in ("f",):
                raise ValueError(f"Weight {k!r} has non-float dtype {arr.dtype}")
            if arr.size > MAX_TENSOR_ELEMENTS:
                raise ValueError(f"Weight {k!r} exceeds max tensor size")
            weights[k] = np.ascontiguousarray(arr, dtype=np.float32)

    validated_cfg = _validate_model_schema(weights, net_cfg)
    return weights, validated_cfg
