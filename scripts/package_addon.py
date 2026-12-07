#!/usr/bin/env python3
"""Package nedo_sim/ into an installable Blender 4.2–5.2+ LTS addon/extension zip."""
from __future__ import annotations

from pathlib import Path
import zipfile


EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def package_addon() -> Path:
    root = Path(__file__).resolve().parent.parent
    src_dir = root / "nedo_sim"
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_zip = dist_dir / "nedo_sim-1.1.0.zip"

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
            zf.write(path, arcname=str(rel))
            count += 1

    size_kb = out_zip.stat().st_size / 1024.0
    print(f"Packaged {count} files -> {out_zip} ({size_kb:.1f} KB)")
    return out_zip


if __name__ == "__main__":
    package_addon()
