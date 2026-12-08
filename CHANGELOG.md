# Changelog

## [1.3.0] — Security, Correctness & Release Integrity Audit (Prepared)

### Security (P0)
- **Disabled runtime `.pt` pickle deserialization** in `nedo_sim/core/weights.py`; Blender runtime now exclusively loads non-executable `.npz` files with `allow_pickle=False`, strict schema/shape/size/finiteness validation, and SHA-256 verification of bundled weights.
- **Hardened offline `.pt` converter** (`scripts/convert_weights.py`) with a strict fail-closed global allowlist (removed `builtins` wildcard and silent fallback lambda), archive/decompression caps, and bounds-checked tensor slicing replacing unchecked `as_strided`.
- **Native C99 memory safety**: Added `num_verts`/`num_faces`/`num_edges` bounds checks across all C99 kernels, `N <= 0` / overflow guards, `pthread_mutex_t` protection on the NN scratch buffer, and UBSan/ASan C test harness (`tests/test_native_asan.c`).

### Licensing & Attribution (P0)
- Unified licensing under **GPL-3.0-or-later** (`LICENSE` at root and inside `nedo_sim/`), preserving upstream Apache-2.0 notices for NeDO (`zhojyu/nedo`) and Newton Physics DAT in `THIRD_PARTY_NOTICES.md` and `CITATION.cff`.
- Updated `README.md` to clearly state this is an independent, unofficial Blender integration and fixed the broken `reference_nedo/LICENSE` link.

### Correctness & Performance (P1 / P2)
- Eliminated silent self-collision pair truncation: `nedo_detect_self_contacts` now signals overflow so `native_bridge.py` dynamically resizes contact buffers instead of dropping pairs.
- Added oversized-primitive fallback in both C99 and NumPy broad-phase detectors so large/elongated triangles and edges are never skipped.
- Added comprehensive physics regression suite (`tests/test_physics_regressions.py`) and reproducible benchmark harness (`scripts/benchmark.py`, `docs/BENCHMARKS.md`).

### Packaging & CI (P3)
- Deterministic ZIP packaging with `SHA256SUMS.txt` and `MANIFEST_INVENTORY.txt`.
- Added GitHub Actions CI (`.github/workflows/ci.yml`) and `SECURITY.md`, `CONTRIBUTING.md`, `AUDIT_REPORT.md`.

## [1.2.0] — 2026-12-08
- Multi-core Apple GCD C99 neural network + Accelerate BLAS + vForce SIMD.
- Native C99 spatial-hash self-collision, VT/EE contact + friction, DAT projection, and vertex gradient.

## [1.1.0] — 2026-12-08
- Added 1-click Quality presets (`Fast (Live)`, `Balanced`, `High (Paper)`).
- Cached static collider BVH trees and added substep linear interpolation for animated colliders.
- Unified multi-layer cloth solver when Self-Collision is enabled.

## [1.0.0] — 2026-12-07
- Initial release of NeDO Neural Physics for Blender 4.2+ / 5.2 LTS.
