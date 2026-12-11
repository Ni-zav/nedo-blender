#!/usr/bin/env python3
"""Download and verify the published NeDO accelerator wheels for a release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from package_addon import PLATFORMS, find_wheels, sha256


def download_wheels(version: str, directory: Path) -> None:
    index = f"https://pypi.org/pypi/nedo-blender-native/{version}/json"
    with urlopen(index, timeout=30) as response:
        metadata = json.load(response)
    directory.mkdir(parents=True, exist_ok=True)
    verified: set[Path] = set()
    for entry in metadata["urls"]:
        if entry["packagetype"] != "bdist_wheel" or entry["yanked"]:
            continue
        filename = entry["filename"]
        if filename != Path(filename).name:
            raise ValueError(f"Invalid wheel filename from PyPI: {filename}")
        with urlopen(entry["url"], timeout=30) as response:
            data = response.read()
        if sha256(data) != entry["digests"]["sha256"]:
            raise ValueError(f"PyPI checksum mismatch for {filename}")
        wheel = directory / filename
        wheel.write_bytes(data)
        verified.add(wheel)
    for wheel in find_wheels(directory, version, list(PLATFORMS)):
        if wheel not in verified:
            raise ValueError(f"PyPI did not provide a verified wheel for {wheel.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    download_wheels(args.version, args.directory)
