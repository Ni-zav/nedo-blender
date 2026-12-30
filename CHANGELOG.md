# Changelog

## [Unreleased]

- **Pure-C99 Collision Pipeline Upgrades (Phase 1)**:
  - Add 16-bucket Voronoi distance sorting during broad-phase detection with drift-bounded early bucket cutoff in `nedo_cloth_contact_grad_bucketed` and `nedo_dat_project_bucketed` (plus zero-motion DAT skip).
  - Add cached per-row 128-bit Bloom + compact CSR topological filter tables (`NedoFilterTable`) for VT and EE BVH queries, replacing global `int64` binary searches.
  - Add static-topology refittable C99 collider BVH with Baerentzen-Aanaes angle-weighted vertex/edge pseudonormals (`NedoColliderBvh` / `NativeColliderBvh`), replacing per-substep Python `BVHTree.FromPolygons` rebuilds and vertex loops in `ColliderManager` (with automatic `BVHTree` fallback when the native wheel is absent).
- Add **Per-Component Scaling** (`scale_scope = "component"`, ported from upstream `zhojyu/nedo` `a76da7a`) to decouple disconnected mesh islands across Pure NumPy, Native C99, Apple Metal, and PyTorch CUDA, exposed under **Advanced → Neural Solver & Engine → Scale Scope**.
- Add verified v1.7.0 Apple M4 Metal and Windows RTX 3060 CUDA benchmark tables to `README.md` and `docs/BENCHMARKS.md`.
- Upgrade GitHub Actions workflows (`checkout`, `setup-python`, `upload-artifact`, `download-artifact`) to Node 24 releases.

## [1.7.0] — GPU inference and model selection

- Add native Metal inference on Apple Silicon and optional PyTorch CUDA inference on NVIDIA GPUs.
- Compare CPU and GPU predictions and timings in Auto mode. Retry failed GPU predictions on CPU.
- Add the December 8 and December 28 NeDO weights alongside December 5 and verify all bundled archives.
- Apply model and device changes during synchronous playback, live simulation and baking.
- Enable Joint Body DAT and native surface-split contact filtering for coupled cloth layers against colliders.
- Keep the previous bake when the user cancels Bake Timeline.
- Preserve custom shape keys that share the NeDO name prefix during Clear Bake and rebaking.
- Compare devices with `python scripts/benchmark.py --compare AUTO --checkpoint 2026-12-08 --output-json results-auto.json`.

## [1.6.2] — Blender extension packaging

- Bundle the prebuilt NeDO accelerator as an importable Python wheel for macOS ARM64, Linux x64, and Windows x64.
- Remove the runtime compiler and direct shared-library loader. The solver retains its NumPy backend.

## [1.6.1] — Bake recovery and simulation playback

- Give each object a distinct point cache filename.
- Preserve previous baked shape keys if a replacement bake fails.
- Show live simulation on meshes with shape keys.
- Initialize simulation for the active scene after a scene change.
- Include the timeline replay and collision fixes from PR #15.

## [1.6.0] — Morton LBVH Collision Acceleration & Penetration-Free Multi-Layer DAT

### Collision & Solver Performance (Up to 8.7× Faster SC + DAT on Apple M4)
- **30-Bit Morton-Sorted LBVH Broad-Phase (`nedo_core.c`)**: Replaced the `O(E²)` edge spatial hash in `nedo_detect_self_contacts` with a parallel 30-bit Morton LBVH (3-pass 10-bit LSD radix sort, MSB split, `LEAF=8`, `max_id` symmetric pruning, persistent scratch & chunk buckets). Eliminates ~7% missed edge-edge pairs (`diff = 0` vs exact brute-force AABB oracle) while cutting `3,844v` broad-phase from `~94 ms` to `~1.5 ms`.
- **Parallelized Physics & Cache-Tiled Neural Network (`nedo_core.c`, `native_bridge.py`, `solver.py`)**: Added deterministic multi-chunk GCD/ThreadPool/Pthread parallelization for cloth elasticity, tetrahedral elasticity, VT/EE contact gradients, and DAT projection; fused LayerNorm/residual/mean-pool and `4W` MLP cache-tiling (`4096`), eliminating `77 MB` global scratch allocations at 50K verts (`98.76 ms/substep`); upgraded x64 fallback GEMM to `4×16` AVX2 register blocking; cached NN ctypes pointers and pin masks.

### Penetration-Free Anti-Collision & Demo Quality
- **Fixed Short-Edge Closest Point Scale Bug (`nedo_core.c`, `collision.py`)**: Replaced dimensional `denom > eps` (`L⁴`) in `edge_edge_closest_st` / `closest_point_edge_edge_batch` with `float64` dot products and dimensionless `denom > eps * (a * e)`, fixing edge-edge contact & DAT for realistic `3.5 cm` cloth edges.
- **Full Upstream DAT Separator & Sub-Epsilon Freeze**: Ported upstream NeDO/Newton `separation_eps`, relative-origin unoriented certification, 4-axis VT + 7-axis EE SAT fallback axes, safe `division_plane` clamping, swept AABB early-out, and `s0 < 0` deeper-motion truncation freeze (`0` inter-layer overlaps across 168-frame stress tests). Raised initial DAT target loop cap from `4` to `8`.
- **Smooth Built-In Cloth Demos & Cache Stack Ordering (`operators.py`, `point_cache.py`)**: Added non-destructive Catmull-Clark `Subdivision Surface` (`NeDO_Smooth`, L2) and `48×24` sphere resolution to `CLOTH_SPHERE` / `MULTI_LAYER` demos (leaving custom user meshes untouched), and updated `attach_mesh_cache_modifier` to keep `NeDO_Cache` (`MESH_CACHE`) at index `0` ahead of `Subsurf`/`Solidify`.

## [1.5.0] — Non-Blocking Async Viewport & Windows AVX2/FMA Acceleration

### Responsiveness & Async Execution
- **Substep-Level Async Worker (`SimulationSession`)**: Live Viewport playback (`Play Live`) and modal Timeline baking (`Bake Timeline`) now offload pure-NumPy/C99 solver substeps onto a dedicated background thread (`ThreadPoolExecutor`) while keeping `bpy`/depsgraph extraction and mesh writes strictly on Blender's main thread. Eliminates Windows `(Not Responding)` UI freezes and allows instant Pause and `ESC` bake cancellation on heavy meshes.
- **Lifecycle Safety (`_on_load_pre`, `unregister`)**: Added `.blend` reload and add-on unregister cancellation/cleanup guards so background solver work cleanly drains before scene teardown.
- **Animated Collider BVH Optimization**: Cached static triangle index lists in `ColliderManager` and avoided per-vertex `Vector` list construction on animated colliders.

### Windows & Cross-Platform Native Engine
- **Runtime AVX2 + FMA Tiled GEMM (`nedo_core.c`)**: Added CPUID + OSXSAVE (`XGETBV`) runtime-checked AVX2+FMA `8×4` micro-tiled `sgemm_nn` kernel for x86-64 Windows and Linux (with automatic scalar/SSE2 fallback on older CPUs).
- **Persistent Win32 ThreadPool & Dynamic Core Scaling**: Replaced per-dispatch `CreateThreadpoolWork`/`CloseThreadpoolWork` churn on Windows with persistent lazily-initialized Win32 threadpool work items, scaled worker cap from `8` to dynamic hardware thread count (up to `32`) across Windows, Linux, and macOS, and parallelized `nedo_vertex_grad` for large meshes.
- **Auto-Discovery of Visual Studio Build Tools (`native_bridge.py`)**: `compile_native_library()` on Windows now locates `vswhere.exe` / `vcvars64.bat` and initializes MSVC/LLVM (`clang-cl` / `cl`) environments automatically without launching Blender from a Developer Command Prompt.

### Honest Diagnostics & Release Integrity
- **Accurate BLAS & Native Load Diagnostics**: Replaced hardcoded `"NumPy (BLAS)"` and `"Not initialized"` labels with live `numpy_has_blas()` detection, clear `"NumPy (No BLAS — Slow)"` warnings on Windows Blender when the native DLL is absent, `get_native_load_error()` reporting, and ready-state session diagnostics.
- **Hardened CI & Release Verification**: Added `test-windows-x64` to `.github/workflows/ci.yml` and added zip native-binary assertions to `.github/workflows/release.yml` so platform and universal release archives cannot ship without `.dylib`, `.dll`, and `.so`.

## [1.4.0] — Cross-Platform Acceleration, Coupled Physics & Production Workflow

### Native Performance & Cross-Platform CI/Release
- **Multi-core C99 + Tiled GEMM for Windows & Linux**: Added built-in Win32 ThreadPool + `SRWLOCK` on Windows, a persistent pthread worker pool on Linux, and a cache-blocked `4×64×64` tiled `sgemm_nn` kernel (`nedo_core.c`) so non-macOS builds accelerate in parallel with zero extra DLLs (`/MT`).
- **Prebuilt Windows x64 DLL & Automated 3-OS Releases**: Added `.github/workflows/release.yml` to compile, test, and package `macos-arm64`, `windows-x64`, `linux-x64`, and universal bundles on version tags (`v*`), plus updated `scripts/package_addon.py` (`--platform`).
- **Multi-depth C99 inference**: Added `nedo_network_forward_dn` supporting arbitrary `depth >= 1` networks, plus `nedo_cloth_elasticity_grad_ex` and `nedo_tet_elasticity_grad_ex`.
- **Dynamic DLL cache invalidation**: Fixed stale backend caching in `native_bridge.py` (`_lib_key` mtime/size fingerprinting).

### Core Solver & Physics Fixes
- **Animated Soft Body Pins**: Fixed `evaluate_pin_targets` so pinned tetrahedral soft-body nodes follow `obj.matrix_world` transforms instead of staying frozen at rest.
- **Heterogeneous Multi-Object Coupling (`CoupledSolverGroup`)**: Replaced single-material cloth merging with per-object solvers coupled via unified `CoupledSurfaceContacts` (supporting **Cloth↔Cloth**, **SoftBody↔SoftBody**, and **Cloth↔SoftBody** collision + DAT while preserving distinct materials such as Cotton + Silk).
- **Stitch-Aware Contact Filtering (`build_stitch_contact_filter_keys`)**: Ported upstream seam welding exclusions so sewn panels close cleanly without fighting self-collision or DAT.
- **Cloth Membrane & Crease Plasticity**: Implemented 2D membrane stretch yielding (`dm_inv_runtime`) and dihedral crease angle yielding (`rest_angles_runtime`) for cloth when `Enable Plasticity` is active.
- **Joint Cloth-Body DAT (`JointBodyDAT`)**: Ported upstream coupled deformable-collider DAT projection + cross-contact forces (`Enable Joint Body DAT`) to prevent fast animated colliders from tunneling through cloth.
- **Non-Zero Rest Dihedral Angles & Morton Reordering**: Added `Preserve Rest Shape` for curved garments and 3D Z-order Morton vertex/face reordering for large meshes (`>= 2048` verts).

### Blender Workflow & UI
- **Point Cache (`.pc2`) Baking & Modal Progress UI**: Added compact, non-destructive `.pc2` caching (`MESH_CACHE` modifier) alongside Shape Keys, plus interactive `wm.progress` feedback and `ESC` cancellation during baking.
- **Armature / Deformer Pin Target & Soft Attachments**: Added `Pin Target` object binding (same-topology fast path or BVH triangle-frame surface binding for rigged characters) and `Soft Attach` spring constraints.
- **Visual Tearing**: Over-stretched torn cloth triangles are now cleanly hidden in the viewport and renders via a `nedo_torn` face attribute and `NeDO_TearMask` Geometry Nodes modifier (non-destructive; restored on Reset).
- **Vertex Group Weight Maps**: Added per-vertex `Stiffness Map`, `Density Map`, and `Bending Map` weight painting for both Cloth and Soft Body meshes.

## [1.3.0] — Security, Correctness & Release Integrity Audit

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
