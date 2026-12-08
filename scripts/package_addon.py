#!/usr/bin/env python3
"""Deterministic, reproducible packager for NeDO Neural Physics (Blender 4.2+ / 5.2+ LTS).

Produces:
  - dist/nedo_sim-<version>.zip  (sorted entries, fixed ZIP timestamp 2026-01-01 00:00:00)
  - dist/SHA256SUMS.txt          (SHA-256 of release zip and bundled weights)
  - dist/MANIFEST_INVENTORY.txt  (full file inventory, sizes, SHA-256s, and git commit)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
import zipfile

EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_manifest_version(manifest: Path) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', manifest.read_text(), re.MULTILINE)
    if not m:
        raise ValueError(f"Could not parse version from {manifest}")
    return m.group(1)


def _git_head(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def package_addon() -> Path:
    root = Path(__file__).resolve().parent.parent
    src_dir = root / "nedo_sim"
    version = _read_manifest_version(src_dir / "blender_manifest.toml")
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_zip = dist_dir / f"nedo_sim-{version}.zip"

    inventory_lines = [
        f"NeDO Neural Physics v{version} — Release Inventory",
        f"Source Commit: {_git_head(root)}",
        "",
        "SHA-256                                                          Bytes  Path",
        "---------------------------------------------------------------- ------ ----",
    ]

    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(src_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in EXCLUDE_PARTS for part in rel.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            data = path.read_bytes()
            zi = zipfile.ZipInfo(filename=rel.as_posix(), date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if path.suffix in (".dylib", ".so", ".dll") else 0o644) << 16
            zf.writestr(zi, data)
            inventory_lines.append(f"{_sha256_bytes(data)} {len(data):6d} {rel.as_posix()}")
            count += 1

    zip_sha = _sha256_bytes(out_zip.read_bytes())
    (dist_dir / "SHA256SUMS.txt").write_text(f"{zip_sha}  {out_zip.name}\n")
    (dist_dir / "MANIFEST_INVENTORY.txt").write_text("\n".join(inventory_lines) + "\n")

    size_kb = out_zip.stat().st_size / 1024.0
    print(f"Packaged {count} files -> {out_zip} ({size_kb:.1f} KB)")
    print(f"SHA-256: {zip_sha}")
    return out_zip


if __name__ == "__main__":
    package_addon()
