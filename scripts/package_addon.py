#!/usr/bin/env python3
"""Build deterministic Blender extension ZIPs with manifest-declared accelerator wheels."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "nedo_sim"
PLATFORMS = {
    "macos-arm64": r"macosx_\d+_\d+_arm64",
    "windows-x64": r"win_amd64",
    "linux-x64": r"manylinux[^.]*_x86_64(?:\.manylinux[^.]*_x86_64)*",
}
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".git", "wheels"}
RELEASE_SUFFIXES = {".py", ".toml", ".md", ".npz"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_wheels(directory: Path, version: str, platforms: list[str]) -> list[Path]:
    selected = []
    for platform in platforms:
        pattern = re.compile(
            rf"nedo_blender_native-{re.escape(version)}-cp311-abi3-{PLATFORMS[platform]}\.whl"
        )
        matches = [wheel for wheel in directory.glob("*.whl") if pattern.fullmatch(wheel.name)]
        if len(matches) != 1:
            raise ValueError(f"Expected one NeDO {version} stable ABI wheel for {platform} in {directory}")
        selected.append(matches[0])
    return selected


def build_zip(
    name: str, platforms: list[str], wheel_dir: Path, output_dir: Path
) -> tuple[Path, list[str]]:
    manifest = (SOURCE / "blender_manifest.toml").read_text(encoding="utf-8")
    version = tomllib.loads(manifest)["version"]
    wheels = find_wheels(wheel_dir, version, platforms)
    if platforms:
        paths = ", ".join(f'"./wheels/{wheel.name}"' for wheel in wheels)
        platform_list = ", ".join(f'"{platform}"' for platform in platforms)
        manifest = manifest.replace(
            "[permissions]", f"platforms = [{platform_list}]\nwheels = [{paths}]\n\n[permissions]", 1
        )

    identity = f"NeDO Neural Physics v{version} ({name})"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    inventory = [identity, f"Source Commit: {commit}", "", "SHA-256  Bytes  Path"]
    suffix = "" if name == "all" else f"-{name}"
    archive = output_dir / f"nedo_sim-{version}{suffix}.zip"
    files = {
        file.relative_to(SOURCE).as_posix(): file
        for file in SOURCE.rglob("*")
        if file.is_file()
        and not EXCLUDE_PARTS.intersection(file.relative_to(SOURCE).parts)
        and (file.name == "LICENSE" or file.suffix in RELEASE_SUFFIXES)
    }
    files.update({f"wheels/{wheel.name}": wheel for wheel in wheels})

    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for relative, file in sorted(files.items()):
            data = manifest.encode("utf-8") if relative == "blender_manifest.toml" else file.read_bytes()
            info = zipfile.ZipInfo(filename=relative, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zipped.writestr(info, data, compresslevel=9)
            inventory.append(f"{sha256(data)} {len(data):6d} {relative}")

    return archive, inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", nargs="+", choices=["all", "numpy", *PLATFORMS], default=["all"])
    parser.add_argument("--wheel-dir", type=Path, default=ROOT / "wheelhouse")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    checksums = []
    inventories = []

    for name in args.platform:
        platforms = list(PLATFORMS) if name == "all" else ([] if name == "numpy" else [name])
        archive, inventory = build_zip(name, platforms, args.wheel_dir, args.output_dir)
        checksum = sha256(archive.read_bytes())
        print(f"Built {archive} ({checksum})")
        checksums.append(f"{checksum}  {archive.name}")
        inventories.append("\n".join(inventory))

    (args.output_dir / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    (args.output_dir / "MANIFEST_INVENTORY.txt").write_text("\n\n".join(inventories) + "\n")


if __name__ == "__main__":
    main()
