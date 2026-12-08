# Contributing to NeDO Neural Physics for Blender

Thank you for contributing!

## Development Setup

```bash
git clone https://github.com/Ni-zav/nedo-blender.git
cd nedo-blender
# Optional: compile native C99 accelerator locally
uv run --with numpy python3 scripts/build_native.py
```

## Running Tests Before Submitting a PR

```bash
# 1. Checkpoint security regressions
uv run --with numpy python3 tests/test_security_checkpoints.py

# 2. Finite-difference gradients + Native vs NumPy parity
uv run --with numpy python3 tests/test_core_parity.py

# 3. Physics, self-collision, DAT, stitching, soft body, plasticity & tearing regressions
uv run --with numpy python3 tests/test_physics_regressions.py

# 4. C99 sanitizer tests (UBSan on macOS; ASan+UBSan on Linux)
clang -O1 -g -fsanitize=undefined -fno-omit-frame-pointer -fblocks tests/test_native_asan.c -framework Accelerate -lm -o /tmp/test_native_ubsan
/tmp/test_native_ubsan && rm -f /tmp/test_native_ubsan
```

## Guidelines

- Keep the add-on **zero-external-dependency** inside Blender (only Blender's bundled Python + NumPy).
- Never re-introduce `pickle` / `.pt` deserialization inside `nedo_sim/`.
- Preserve GPL-3.0-or-later licensing and all upstream Apache-2.0 notices in `THIRD_PARTY_NOTICES.md`.
