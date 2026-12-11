# Contributing to NeDO Neural Physics for Blender

Thank you for contributing!

## Development Setup

```bash
git clone https://github.com/Ni-zav/nedo-blender.git
cd nedo-blender
uv venv --python 3.13
uv pip install numpy pytest .
```

## Running Tests Before Submitting a PR

```bash
uv run --no-project python -m pytest tests

# C99 sanitizer tests (UBSan on macOS; ASan+UBSan on Linux)
clang -O1 -g -fsanitize=undefined -fno-omit-frame-pointer -fblocks tests/test_native_asan.c -framework Accelerate -lm -o /tmp/test_native_ubsan
/tmp/test_native_ubsan && rm -f /tmp/test_native_ubsan
```

## Build and release

The **NeDO Native Wheels** workflow builds and tests one CPython 3.11+ stable ABI wheel per platform, then packages preview extension ZIPs. For a local macOS ARM64 test build, run:

```bash
uv build --python 3.11 --wheel --out-dir wheelhouse
uv run --no-project python scripts/package_addon.py --platform macos-arm64
```

For the first production release, register a [PyPI pending Trusted Publisher](https://pypi.org/manage/account/publishing/) for project `nedo-blender-native`, owner `Ni-zav`, repository `nedo-blender`, workflow `native-wheels.yml`, and GitHub environment `pypi`. Run **NeDO Native Wheels** on `main` with **Publish the verified wheels to PyPI** selected. After PyPI publishes the wheels, tag the same commit with a lowercase `v` followed by the manifest version. For example, use `v1.6.2` for manifest version `1.6.2`. The tag workflow verifies the wheel checksums from PyPI and bundles the published files into the GitHub release ZIPs. Use those ZIPs for the Blender Extensions submission.

## Guidelines

- Keep the extension self-contained with its declared wheels and Blender’s bundled Python and NumPy.
- Never re-introduce `pickle` / `.pt` deserialization inside `nedo_sim/`.
- Preserve GPL-3.0-or-later licensing and all upstream Apache-2.0 notices in `THIRD_PARTY_NOTICES.md`.
