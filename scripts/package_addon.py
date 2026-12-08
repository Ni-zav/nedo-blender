#!/usr/bin/env python3
"""Deterministic, reproducible packager for NeDO Neural Physics (Blender 4.2+ / 5.2+ LTS).

Produces:
  - dist/nedo_sim-<version>.zip (or dist/nedo_sim-<version>-<platform>.zip)
  - dist/SHA256SUMS.txt         (SHA-256 of packaged release zips)
  - dist/MANIFEST_INVENTORY.txt (file inventory, sizes, SHA-256s, and git commit)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import zipfile

EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".lib", ".exp", ".obj", ".pdb"}
NATIVE_SUFFIXES = {".dylib", ".so", ".dll"}
PLATFORM_NATIVE_EXT = {
    "macos-arm64": ".dylib",
    "windows-x64": ".dll",
    "linux-x64": ".so",
}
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


def _manifest_for_platform(raw_text: str, platform_tag: str) -> bytes:
    if platform_tag == "all":
        return raw_text.encode("utf-8")
    if re.search(r"^platforms\s*=", raw_text, re.MULTILINE):
        patched = re.sub(
            r"^platforms\s*=.*$",
            f'platforms = ["{platform_tag}"]',
            raw_text,
            flags=re.MULTILINE,
        )
    else:
        lines = raw_text.splitlines()
        out: list[str] = []
        inserted = False
        for line in lines:
            out.append(line)
            if not inserted and line.startswith("blender_version_min"):
                out.append(f'platforms = ["{platform_tag}"]')
                inserted = True
        if not inserted:
            out.append(f'platforms = ["{platform_tag}"]')
        patched = "\n".join(out) + ("\n" if raw_text.endswith("\n") else "")
    return patched.encode("utf-8")


def package_addon(platform_tag: str = "all") -> tuple[Path, list[str]]:
    root = Path(__file__).resolve().parent.parent
    src_dir = root / "nedo_sim"
    version = _read_manifest_version(src_dir / "blender_manifest.toml")
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if platform_tag == "all" else f"-{platform_tag}"
    out_zip = dist_dir / f"nedo_sim-{version}{suffix}.zip"
    allowed_native_ext = PLATFORM_NATIVE_EXT.get(platform_tag)

    inventory_lines = [
        f"NeDO Neural Physics v{version} ({platform_tag}) — Release Inventory",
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
            if allowed_native_ext is not None and path.suffix in NATIVE_SUFFIXES:
                if path.suffix != allowed_native_ext:
                    continue

            if path.name == "blender_manifest.toml" and platform_tag != "all":
                data = _manifest_for_platform(path.read_text(encoding="utf-8"), platform_tag)
            else:
                data = path.read_bytes()

            zi = zipfile.ZipInfo(filename=rel.as_posix(), date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if path.suffix in NATIVE_SUFFIXES else 0o644) << 16
            zf.writestr(zi, data)
            inventory_lines.append(f"{_sha256_bytes(data)} {len(data):6d} {rel.as_posix()}")
            count += 1

    zip_sha = _sha256_bytes(out_zip.read_bytes())
    size_kb = out_zip.stat().st_size / 1024.0
    print(f"Packaged {count} files -> {out_zip} ({size_kb:.1f} KB)")
    print(f"SHA-256: {zip_sha}")
    return out_zip, inventory_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Package NeDO Neural Physics Blender add-on")
    parser.add_argument(
        "--platform",
        nargs="+",
        choices=["all", "macos-arm64", "windows-x64", "linux-x64"],
        default=["all"],
        help="Target platform(s) to package",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    dist_dir = root / "dist"
    sha_lines: list[str] = []
    all_inventory: list[str] = []

    for plat in args.platform:
        out_zip, inv_lines = package_addon(plat)
        zip_sha = _sha256_bytes(out_zip.read_bytes())
        sha_lines.append(f"{zip_sha}  {out_zip.name}")
        if all_inventory:
            all_inventory.append("")
        all_inventory.extend(inv_lines)

    (dist_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n")
    (dist_dir / "MANIFEST_INVENTORY.txt").write_text("\n".join(all_inventory) + "\n")


if __name__ == "__main__":
    main()
