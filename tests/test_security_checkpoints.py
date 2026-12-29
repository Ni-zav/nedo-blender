#!/usr/bin/env python3
"""Security regression tests for NeDO checkpoint loading and offline .pt conversion."""
from __future__ import annotations

import io
import pickle
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nedo_sim.core.weights import BUNDLED_CHECKSUMS, BUNDLED_WEIGHTS_SHA256, load_weights, sha256_file
from convert_weights import UnsafeCheckpointError, load_pt_checkpoint_safe


def _make_fake_pt(path: Path, pkl_bytes: bytes, storages: dict[str, bytes] | None = None) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)
        for k, raw in (storages or {}).items():
            zf.writestr(f"archive/data/{k}", raw)


def test_bundled_weights_integrity() -> None:
    for checkpoint in sorted(BUNDLED_CHECKSUMS):
        weights, cfg = load_weights(checkpoint=checkpoint, verify_bundled_checksum=True)
        assert cfg["width"] == 96 and cfg["depth"] == 1
        assert len(weights) == 24
    print(f"[SEC] All {len(BUNDLED_CHECKSUMS)} bundled weights SHA-256 verified OK")


def test_runtime_rejects_pt_files() -> None:
    with tempfile.TemporaryDirectory() as td:
        pt = Path(td) / "model.pt"
        pt.write_bytes(b"not even a zip")
        try:
            load_weights(pt)
            raise AssertionError("Runtime loader must reject .pt files")
        except ValueError as exc:
            assert "disabled inside Blender" in str(exc)
    print("[SEC] Runtime loader rejects .pt files OK")


def test_runtime_rejects_pickled_or_malformed_npz() -> None:
    with tempfile.TemporaryDirectory() as td:
        # 1. Object/pickle array inside .npz
        bad_obj = Path(td) / "pickled.npz"
        np.savez(bad_obj, bad=np.array([{"a": 1}], dtype=object))
        try:
            load_weights(bad_obj)
            raise AssertionError("Must reject pickled object arrays in .npz")
        except ValueError:
            pass

        # 2. NaN weights
        weights, _ = load_weights()
        bad_nan = Path(td) / "nan.npz"
        corrupted = dict(weights)
        corrupted["output_norm.weight"] = weights["output_norm.weight"].copy()
        corrupted["output_norm.weight"][0] = np.nan
        np.savez(bad_nan, **corrupted)
        try:
            load_weights(bad_nan)
            raise AssertionError("Must reject NaN weights")
        except ValueError as exc:
            assert "non-finite" in str(exc)

        # 3. Wrong tensor shape
        bad_shape = Path(td) / "shape.npz"
        corrupted2 = dict(weights)
        corrupted2["direction_head.2.weight"] = np.zeros((4, 96), dtype=np.float32)
        np.savez(bad_shape, **corrupted2)
        try:
            load_weights(bad_shape)
            raise AssertionError("Must reject wrong tensor shape")
        except ValueError as exc:
            assert "shape" in str(exc)
    print("[SEC] Runtime loader rejects pickled/NaN/malformed .npz OK")


def test_converter_blocks_builtins_and_unknown_globals() -> None:
    """Verify harmless sentinel pickle opcodes invoking builtins/os/custom globals are rejected."""
    with tempfile.TemporaryDirectory() as td:
        # Construct raw pickle bytecode that tries to resolve builtins.eval (harmless sentinel)
        # PROTO 2, GLOBAL 'builtins\neval\n', SHORT_BINUNICODE '1+1', TUPLE1, REDUCE, STOP
        payload_eval = b"\x80\x02cbuiltins\neval\n\x8c\x031+1\x85R."
        pt_eval = Path(td) / "sentinel_eval.pt"
        _make_fake_pt(pt_eval, payload_eval)
        try:
            load_pt_checkpoint_safe(pt_eval)
            raise AssertionError("Converter must reject builtins.eval")
        except UnsafeCheckpointError as exc:
            assert "Disallowed pickle global: builtins.eval" in str(exc)

        # Construct raw pickle bytecode referencing os.system
        payload_os = b"\x80\x02cos\nsystem\n\x8c\x04echo\x85R."
        pt_os = Path(td) / "sentinel_os.pt"
        _make_fake_pt(pt_os, payload_os)
        try:
            load_pt_checkpoint_safe(pt_os)
            raise AssertionError("Converter must reject os.system")
        except UnsafeCheckpointError as exc:
            assert "Disallowed pickle global: os.system" in str(exc)

        # Unknown class must fail closed (never silent lambda)
        payload_unk = b"\x80\x02cfoo.bar\nBaz\n)R."
        pt_unk = Path(td) / "sentinel_unk.pt"
        _make_fake_pt(pt_unk, payload_unk)
        try:
            load_pt_checkpoint_safe(pt_unk)
            raise AssertionError("Converter must fail closed on unknown globals")
        except UnsafeCheckpointError as exc:
            assert "Disallowed pickle global: foo.bar.Baz" in str(exc)
    print("[SEC] Offline converter blocks builtins/os/unknown globals OK")


def test_converter_blocks_oob_strides_and_offsets() -> None:
    """Verify out-of-bounds storage offsets/strides cannot read past backing buffer."""
    from convert_weights import _StoragePlaceholder, _materialize_tensor_safe, _rebuild_tensor_v2

    with tempfile.TemporaryDirectory() as td:
        pt = Path(td) / "oob.pt"
        raw = np.zeros(16, dtype=np.float32).tobytes()
        _make_fake_pt(pt, b"", {"0": raw})

        storage = _StoragePlaceholder("0", np.dtype(np.float32), 16)
        # Valid 4x4 contiguous
        spec_ok = _rebuild_tensor_v2(storage, 0, (4, 4), (4, 1))
        with zipfile.ZipFile(pt, "r") as zf:
            arr = _materialize_tensor_safe(spec_ok, zf, "archive/")
            assert arr.shape == (4, 4)

        # Out-of-bounds stride (would read index 100000 in unchecked as_strided!)
        spec_oob = _rebuild_tensor_v2(storage, 0, (4, 4), (10000, 1))
        with zipfile.ZipFile(pt, "r") as zf:
            try:
                _materialize_tensor_safe(spec_oob, zf, "archive/")
                raise AssertionError("Must reject out-of-bounds stride")
            except UnsafeCheckpointError as exc:
                assert "exceed backing storage" in str(exc)

        # Negative offset
        try:
            _rebuild_tensor_v2(storage, -1, (4,), (1,))
            raise AssertionError("Must reject negative offset")
        except UnsafeCheckpointError:
            pass
    print("[SEC] Offline converter blocks OOB strides/offsets OK")


def test_release_requires_wheels_verified_by_this_download() -> None:
    import json
    from unittest.mock import patch

    from download_release_wheels import download_wheels
    from package_addon import sha256

    wheels = [
        f"nedo_blender_native-1.6.2-cp311-abi3-{platform}.whl"
        for platform in ("macosx_11_0_arm64", "win_amd64", "manylinux_2_28_x86_64")
    ]
    archive = b"mock wheel data"
    metadata = {"urls": [
        {
            "filename": filename, "packagetype": "bdist_wheel", "yanked": False,
            "url": f"https://files.example.invalid/{filename}", "digests": {"sha256": sha256(archive)},
        }
        for filename in wheels
    ]}

    def response(url, timeout):
        return io.BytesIO(json.dumps(metadata).encode() if url.endswith("/json") else archive)

    with tempfile.TemporaryDirectory() as temp, patch("download_release_wheels.urlopen", side_effect=response):
        directory = Path(temp)
        download_wheels("1.6.2", directory)
        assert all((directory / filename).read_bytes() == archive for filename in wheels)
        metadata["urls"][-1]["yanked"] = True
        try:
            download_wheels("1.6.2", directory)
        except ValueError as exc:
            assert "verified wheel" in str(exc)
        else:
            raise AssertionError("An existing yanked wheel must not satisfy release downloads")
    print("[SEC] Release packaging rejects wheels that this download did not verify")


def test_numpy_release_zip_requires_no_native_wheel() -> None:
    import tomllib

    from package_addon import build_zip

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        archive, _ = build_zip("numpy", [], directory / "missing-wheels", directory)
        assert archive.name.endswith("-numpy.zip")
        with zipfile.ZipFile(archive) as bundle:
            manifest = tomllib.loads(bundle.read("blender_manifest.toml").decode())
            assert "platforms" not in manifest
            assert "wheels" not in manifest
            names = set(bundle.namelist())
            assert not any(name.endswith(".whl") for name in names)
            for checkpoint in BUNDLED_CHECKSUMS:
                expected = f"weights/nedo_{checkpoint.replace('-', '_')}.npz"
                assert expected in names, f"Missing bundled checkpoint {expected} in ZIP"
    print("[SEC] NumPy package includes all bundled checkpoints and no platform/wheel restrictions")


if __name__ == "__main__":
    test_bundled_weights_integrity()
    test_release_requires_wheels_verified_by_this_download()
    test_numpy_release_zip_requires_no_native_wheel()
    test_runtime_rejects_pt_files()
    test_runtime_rejects_pickled_or_malformed_npz()
    test_converter_blocks_builtins_and_unknown_globals()
    test_converter_blocks_oob_strides_and_offsets()
    print("\nALL SECURITY CHECKPOINT TESTS PASSED!")
