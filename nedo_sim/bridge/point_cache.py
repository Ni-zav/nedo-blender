"""Zero-dependency PointCache2 (.pc2) binary reader/writer and Blender MESH_CACHE helper."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

_PC2_MAGIC = b"POINTCACHE2\x00"
_PC2_HEADER = struct.Struct("<12siiffi")


class PC2Writer:
    """Streams object-local float32 frames into a Blender-compatible .pc2 cache file."""

    def __init__(self, path: str | Path, num_points: int, start_frame: float = 1.0, sample_rate: float = 1.0) -> None:
        self.path = Path(path)
        self.num_points = int(num_points)
        self.start_frame = float(start_frame)
        self.sample_rate = float(sample_rate)
        self.num_samples = 0
        self._fp = None

    def __enter__(self) -> "PC2Writer":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("wb")
        self._write_header()

    def _write_header(self) -> None:
        assert self._fp is not None
        self._fp.seek(0)
        self._fp.write(
            _PC2_HEADER.pack(
                _PC2_MAGIC,
                1,
                self.num_points,
                self.start_frame,
                self.sample_rate,
                self.num_samples,
            )
        )

    def write_frame(self, local_coords: np.ndarray) -> None:
        if self._fp is None:
            raise RuntimeError("PC2Writer is not open")
        arr = np.ascontiguousarray(local_coords, dtype="<f4").reshape(self.num_points, 3)
        self._fp.write(arr.tobytes())
        self.num_samples += 1

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._write_header()
                self._fp.flush()
            finally:
                self._fp.close()
                self._fp = None


def read_pc2(path: str | Path) -> tuple[dict[str, float | int], np.ndarray]:
    """Read a .pc2 file and return (metadata_dict, frames (S, N, 3) float32)."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < _PC2_HEADER.size:
        raise ValueError(f"Truncated PC2 header in {p}")
    magic, version, num_points, start_frame, sample_rate, num_samples = _PC2_HEADER.unpack_from(data, 0)
    if magic != _PC2_MAGIC or version != 1:
        raise ValueError(f"Invalid PC2 header in {p}")
    expected_bytes = _PC2_HEADER.size + num_samples * num_points * 3 * 4
    if len(data) < expected_bytes:
        raise ValueError(f"PC2 payload too short: expected {expected_bytes}, got {len(data)}")
    frames = np.frombuffer(
        data, dtype="<f4", count=num_samples * num_points * 3, offset=_PC2_HEADER.size
    ).astype(np.float32, copy=True)
    return (
        {
            "version": version,
            "num_points": num_points,
            "start_frame": start_frame,
            "sample_rate": sample_rate,
            "num_samples": num_samples,
        },
        frames.reshape(num_samples, num_points, 3),
    )


def attach_mesh_cache_modifier(obj, filepath: str | Path, frame_start: int = 1):
    """Create or update the NeDO_Cache MESH_CACHE modifier on a Blender mesh object."""
    mod = obj.modifiers.get("NeDO_Cache")
    if mod is None:
        mod = obj.modifiers.new(name="NeDO_Cache", type="MESH_CACHE")
    mod.cache_format = "PC2"
    mod.filepath = str(filepath)
    mod.deform_mode = "OVERWRITE"
    mod.play_mode = "SCENE"
    mod.frame_start = float(frame_start)
    mod.frame_scale = 1.0
    mod.eval_factor = 1.0
    idx = obj.modifiers.find(mod.name)
    if idx > 0:
        obj.modifiers.move(idx, 0)
    return mod


def remove_mesh_cache_modifier(obj) -> bool:
    """Remove NeDO_Cache modifier if present; returns True if removed."""
    mod = obj.modifiers.get("NeDO_Cache")
    if mod is not None:
        obj.modifiers.remove(mod)
        return True
    return False
