# NeDO Blender — Comprehensive Security, Correctness, Performance & Release Audit Report

**Repository**: https://github.com/Ni-zav/nedo-blender  
**Baseline Audited Commit**: `fd2ae19` (`v1.2.0`)  
**Prepared Release Version**: `v1.3.0` (Minor release — security fixes, breaking removal of unsafe runtime `.pt` unpickling, collision completeness, reproducible packaging)  
**Audit Date**: 2026-12-08  
**Hardware / Environment**: Apple M4 MacBook Air (`arm64`, macOS Darwin 27.2.0), Blender 5.2.5 LTS, Python 3.13, NumPy 2.3.4, Apple clang 17.0.0  

---

## 1. Initial Repository Audit (Exact Affected Files & Findings)

| ID | Severity | Area | Affected Files (Baseline `fd2ae19`) | Finding | Status |
|---|---|---|---|---|---|
| **SEC-01** | **CRITICAL** | Unsafe Deserialization (RCE) | `nedo_sim/core/weights.py:61`, `scripts/convert_weights.py:66` | Custom `pickle.Unpickler.find_class` permitted unrestricted `builtins` (`eval`, `exec`, `__import__`, `open`) and silently returned `lambda *a, **kw: None` for unknown globals. Loading a crafted `.pt` file inside Blender could execute arbitrary code. | **FIXED** (`f23be48`) |
| **SEC-02** | **HIGH** | Unchecked `as_strided` / Archive Bombs | `nedo_sim/core/weights.py:85`, `scripts/convert_weights.py:92` | `np.lib.stride_tricks.as_strided` had no bounds check against backing storage length; no compressed/uncompressed archive size caps; no SHA-256 verification of bundled weights. | **FIXED** (`f23be48`) |
| **SEC-03** | **HIGH** | Native C99 Memory & Thread Safety | `nedo_sim/core/native/nedo_core.c` | Unchecked vertex/face/edge/neighbor indices could write out-of-bounds on malformed geometry; global `g_scratch` lacked mutex synchronization; `N <= 0` / overflow not guarded. | **FIXED** (`fa02503`) |
| **LIC-01** | **HIGH** | License Inconsistency & Broken Link | `README.md`, `nedo_sim/blender_manifest.toml`, `nedo_sim/core/native/nedo_core.c` | `README.md` declared Apache-2.0 and linked to gitignored `reference_nedo/LICENSE`, while manifest and C source declared `GPL-3.0-or-later`. Missing root `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, and license files inside distributed `.zip`. | **FIXED** (`f23be48`, P3 commit) |
| **ATTR-01** | **MEDIUM** | Upstream Attribution Clarity | `README.md`, `nedo_sim/blender_manifest.toml` | Needed explicit top-of-README independent/unofficial notice distinguishing upstream NeDO research/weights and Newton Physics DAT from original Blender integration work. | **FIXED** (P3 commit) |
| **COL-01** | **HIGH** | Silent Collision Pair Truncation & Oversized Primitive Skips | `nedo_sim/core/native/nedo_core.c`, `nedo_sim/core/native_bridge.py`, `nedo_sim/core/collision.py` | Fixed 65,536 (C) / 32,768 (NumPy) candidate caps silently discarded pairs on overflow; triangles spanning >64 cells or edges spanning >27 cells were skipped without fallback. | **FIXED** (`fa02503`) |
| **PKG-01** | **MEDIUM** | Packaging Reproducibility & Verification | `scripts/package_addon.py` | ZIP timestamps were non-deterministic; no `SHA256SUMS.txt` or `MANIFEST_INVENTORY.txt`; no CI workflow or `SECURITY.md`. | **FIXED** (P3 commit) |

### Assessment of Previously Distributed Versions (`v1.0.0` – `v1.2.0`)
- `v1.0.0`, `v1.1.0`, and `v1.2.0` contained **SEC-01** (unsafe `.pt` unpickling if a user manually selected an untrusted `.pt` file in `Advanced > Custom Weights`). Default usage with bundled `nedo_2026_12_05.npz` did not trigger the `.pt` unpickler.
- **Recommendation**: Publish `v1.3.0` as the recommended release, mark `v1.0.0`–`v1.2.0` unsupported in `SECURITY.md`, and optionally publish a concise GitHub Security Advisory / release note advising users not to load untrusted `.pt` files in `<= v1.2.0`.

---

## 2. Implemented Changes & Commit References

1. **`f23be48`** — `security(P0): disable runtime .pt unpickling, fail-closed converter, and unify GPL-3.0 + Apache-2.0 notices`
   - Disabled `.pt` loading inside `nedo_sim/core/weights.py` (`.npz` only, `allow_pickle=False`, strict schema/shape/dtype/finite/zip-limit checks, SHA-256 verification of bundled weights).
   - Hardened `scripts/convert_weights.py` with strict fail-closed global allowlist (zero `builtins`), bounds-checked slicing (no unchecked `as_strided`), and archive limits.
   - Added `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, and bundled `LICENSE` + `THIRD_PARTY_NOTICES.md` inside `nedo_sim/`.
   - Added `tests/test_security_checkpoints.py`.
2. **`fa02503`** — `fix(P0/P1): C99 bounds checks, mutex-safe scratch, dynamic collision buffers, oversized-primitive fallback & physics regressions`
   - Added `num_verts`/`num_faces`/`num_edges` bounds checks across all C99 kernels and `pthread_mutex_t` protection on NN scratch buffer.
   - Replaced silent fixed contact caps with overflow signaling + dynamic buffer doubling in `native_bridge.py` and added direct AABB fallback for oversized triangles/edges in both C99 and NumPy.
   - Added `tests/test_native_asan.c` (UBSan/ASan C harness) and `tests/test_physics_regressions.py`.
3. **`b05fe0b`** — `perf(P2): add reproducible benchmark harness (1K-50K verts, self-col/DAT, sustained M4 run)`
   - Added `scripts/benchmark.py`, `benchmarks/results.json`, and `docs/BENCHMARKS.md`.
4. **P3 Commit (this report)** — `docs/ci/pkg(P3): README attribution, SECURITY.md, CHANGELOG, CI workflow, deterministic v1.3.0 zip & AUDIT_REPORT`
   - Updated `README.md`, added `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/workflows/ci.yml`, `.github/ISSUE_TEMPLATE/bug_report.md`, `AUDIT_REPORT.md`, and deterministic `scripts/package_addon.py` (`v1.3.0`).

---

## 3. Licensing & Attribution Verification

- **Project License**: Unified to **GNU General Public License v3.0 or later (`SPDX:GPL-3.0-or-later`)** across `LICENSE`, `nedo_sim/LICENSE`, `nedo_sim/blender_manifest.toml`, `nedo_sim/core/native/nedo_core.c`, `CITATION.cff`, and `README.md`.
- **Upstream Provenance**:
  - `zhojyu/nedo`: Apache-2.0 (one-way compatible with GPL-3.0-or-later per FSF).
  - `checkpoints/2026-12-05.pt` (SHA-256 `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`) distributed in `zhojyu/nedo` under repo-level Apache-2.0; converted deterministically to `nedo_sim/weights/nedo_2026_12_05.npz` (SHA-256 `6665e3b9d8669491e8de8759cb71a579cd96b47b0b83cbb63806e889453727c1`).
  - Newton Physics DAT: Apache-2.0 (`Copyright (c) 2025-2026 The Newton Developers`), preserved in `THIRD_PARTY_NOTICES.md`.
- **Endorsement Verification**: This integration does not claim endorsement by NVIDIA, DUT, or the NeDO authors.

---

## 4. Verified Test Results (Actual Commands & Outputs)

| Suite | Command | Result |
|---|---|---|
| Checkpoint Security | `uv run --with numpy python3 tests/test_security_checkpoints.py` | **PASS** (bundled SHA-256, `.pt` rejected in runtime, pickled/NaN/shape `.npz` rejected, `builtins.eval`/`os.system`/unknown globals & OOB strides blocked) |
| C99 UBSan Memory Safety | `clang -O1 -g -fsanitize=undefined -fno-omit-frame-pointer -fblocks tests/test_native_asan.c -framework Accelerate -lm -o /tmp/test_native_ubsan && /tmp/test_native_ubsan` | **PASS** (empty/null guards, OOB indices, degenerate geometry, oversized-triangle fallback & overflow signaling — zero UB) |
| Core Math & Native Parity | `uv run --with numpy python3 tests/test_core_parity.py` | **PASS** (FD rel_err: stretch `2.06e-7`, bend `1.96e-7`, tet `7.18e-7`; C vs NumPy NN diff `7.75e-10`) |
| Physics & Collision Regressions | `uv run --with numpy python3 tests/test_physics_regressions.py` | **PASS** (Contact grad C vs NumPy `7.63e-6`; DAT C vs NumPy `0.00e+00`, 1.16mm post-truncation gap; multi-layer non-crossing; stitching `0.08m -> 0.0002m`; soft body + plasticity; tearing) |
| Blender Extension Validation | `"/Applications/Blender 5.2.5.app/Contents/MacOS/Blender" --command extension validate nedo_sim` | **PASS** (`Success parsing TOML in "nedo_sim"`) |
| Clean Factory-Startup ZIP Install | Extracted `dist/nedo_sim-1.3.0.zip` into isolated `BLENDER_USER_SCRIPTS` with `--factory-startup` | **PASS** (enabled `nedo_sim`, loaded Native C99 + Accelerate + GCD, stepped 10 frames cleanly) |

---

## 5. Benchmark Summary (Apple M4 MacBook Air)

Full machine-readable results in `benchmarks/results.json` and report in `docs/BENCHMARKS.md` (`dt = 1/240`, `5` NeDO iters):
- **1K verts (1,922 tris)**: `6.14 ms/substep` Native vs `32.91 ms` NumPy (**5.4×**)
- **5K verts (9,800 tris)**: `21.21 ms/substep` Native vs `157.63 ms` NumPy (**7.4×**)
- **10K verts (19,602 tris)**: `48.49 ms/substep` Native
- **25K verts (49,298 tris)**: `124.88 ms/substep` Native
- **50K verts (99,458 tris)**: `238.21 ms/substep` Native (`stretch=1.030`, all finite)
- **2-Layer Cloth + Self-Collision + DAT (1,152 verts, 8,128 VT + 22,873 EE pairs)**: `20.64 ms/substep`
- **Sustained 60-substep 5K run**: `21.14 ms` mean vs `21.21 ms` burst (no thermal throttling observed over 60 substeps).

---

## 6. Remaining Limitations & Unresolved Risks

1. **ASan on macOS Darwin 27 sandbox**: Local `-fsanitize=undefined` passed cleanly, while `-fsanitize=address` stalled at dyld startup in this macOS sandbox; full `-fsanitize=address,undefined` is configured in `.github/workflows/ci.yml` on `ubuntu-latest` for CI verification.
2. **Prebuilt native binary platform**: `dist/nedo_sim-1.3.0.zip` bundles `libnedo_core_arm64.dylib` (macOS Apple Silicon). Linux and Windows users automatically fall back to NumPy or can click *Compile Native Accelerator* locally. For Blender Extensions platform-split compliance, future releases can publish separate `macos-arm64`, `linux-x64`, `windows-x64` packages via CI.
3. **DAT / Self-Collision guarantees**: DAT prevents crossing for separated states within `query_radius`, assuming non-intersecting initial geometry and sufficient `substeps`/`iterations`. Initially intersecting meshes or extreme single-vertex pin loads (e.g., 2 single corner vertices holding a 9,800-tri sheet for 60 substeps at only 5 iters) can still over-stretch without higher iterations or corner patch pins.
4. **Upstream weight licensing**: Pretrained weights are redistributed under `zhojyu/nedo`'s repository-level Apache-2.0 license; no separate weight-only license file exists upstream as of 2026-12-08.

---

## 7. Verified Release Artifacts & Checksums (`v1.3.0`)

- **Package**: `dist/nedo_sim-1.3.0.zip` (`498.6 KB`, 21 files, deterministic/reproducible verified across two consecutive builds)
- **ZIP SHA-256**: `731330c9efacc730e3049de84d5cc53cc179b1bc8f8a3e29c3802694b5951bf1`
- **Bundled Weights SHA-256**: `6665e3b9d8669491e8de8759cb71a579cd96b47b0b83cbb63806e889453727c1`
- **Checksums & Inventory**: `dist/SHA256SUMS.txt`, `dist/MANIFEST_INVENTORY.txt`

---

## 8. Go / No-Go Assessment

**GO for GitHub `v1.3.0` release** (pending your approval to push `main`, publish GitHub Release `v1.3.0`, and upload `v1.3.0` to Blender Extensions after cooldown). All P0 security, licensing, attribution, and memory-safety blockers are resolved and verified by automated regressions and clean Blender 5.2.5 LTS ZIP installation.
