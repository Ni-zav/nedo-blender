# NeDO Neural Physics for Blender

![2-Layer Cotton + Silk Draping Over Animated Rotating Sphere (168 frames, 0 intersections, 12.6 FPS on Apple M4)](docs/media/nedo_motion_stress.gif)

*Multi-layer Cotton + Silk (`1,682` verts, Self-Collision + DAT + Subsurf L2) over an animated rotating/translating collider sphere on Apple M4 CPU (`79.3 ms/frame`, `12.6 FPS`, `0` cloth-cloth overlaps across 168 frames) — [Watch full-resolution MP4](docs/media/nedo_motion_stress.mp4).*

> **Independent, Unofficial Integration**: This repository is an independent, community-built Blender add-on/extension integrating **Neural Deformable Optimizer (NeDO)**. It is **not** officially affiliated with, endorsed by, or maintained by NVIDIA, Dalian University of Technology, or the original NeDO authors.
>
> - **Original NeDO Research & Authors**: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (Dalian University of Technology & NVIDIA)
> - **Upstream Repository**: https://github.com/zhojyu/nedo
> - **Official Project Page & WebGPU Demo**: https://zhoujingyu.com/nedo/
> - **Original Paper**: https://zhoujingyu.com/nedo.pdf

---

**Making clothes for a character?** [Fit a garment, attach it to an animated body and bake your first movement](docs/GARMENTS.md).

## What Is Upstream vs. What This Project Contributes

- **From Upstream Research (`zhojyu/nedo` & Newton Physics, Apache-2.0)**:
  - The 113,574-parameter `LearnedOptimizer` neural network architecture and physical incremental-potential formulation.
  - Pretrained weights converted from `checkpoints/2026-12-05.pt`, `checkpoints/2026-12-08.pt`, and `checkpoints/2026-12-28.pt` (SHA-256 verified; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
  - Divide-and-Truncate (DAT) separating-plane contact truncation adapted from Newton Physics (`Copyright (c) 2025-2026 The Newton Developers`).
- **Original Engineering in This Repository (GPL-3.0-or-later)**:
  - Zero-external-dependency Blender 4.2+ / 5.2 integration (no PyTorch, CUDA, Warp, or Conda required).
  - Non-executable `.npz` weight loading (`allow_pickle=False`) with SHA-256 integrity checks and an offline fail-closed `.pt` converter (`scripts/convert_weights.py`).
  - Native multi-threaded C99 kernels across macOS (Apple Accelerate BLAS / vForce SIMD / GCD), Windows (persistent Win32 ThreadPool + runtime AVX2/FMA GEMM), and Linux (Pthread Worker Pool + runtime AVX2/FMA GEMM) with automatic NumPy fallback.
  - Non-blocking substep-level async Live Playback & Modal Baking (`ThreadPoolExecutor` worker), honest Windows BLAS/DLL diagnostics, easy-first Blender N-Panel UI (`View3D > N > NeDO`), material & quality presets, `.pc2` Point Cache & Shape Key baking, Armature/Deformer `Pin Target` & soft attachment springs, coupled Cloth↔SoftBody/multi-layer solver, Joint Body DAT, Vertex Group stiffness/density/bending maps, and visual tearing (`Geometry Nodes`).

---

## Compute devices and weights in 1.7.0

Open **NeDO → Advanced → Neural Solver & Engine**. Auto keeps small meshes on native CPU and compares inference times on larger meshes when a GPU is available. You can also select **Metal**, **CUDA**, **CPU** or **Pure NumPy**. Metal ships in the Apple Silicon wheel. CUDA requires CUDA-enabled PyTorch in Blender’s Python environment. Collision detection, projection and material forces stay on CPU.

The **Bundled Model** menu includes the December 8 and December 28 upstream checkpoints. December 5 remains the default for existing simulations. See the [device and model guide](docs/USER_GUIDE.md#5-neural-solver--engine) for setup and fallback behavior.

## Verified Benchmarks

### GPU Inference vs. Native CPU (v1.7.0, `2026-12-28` Checkpoint)

Core solver substep timings (`dt = 1/240`, `5` NeDO iterations, Self-Col OFF, `scripts/benchmark.py --compare <DEVICE> --checkpoint 2026-12-28`; full tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

#### Windows x64 — AMD Ryzen 7 1700 + NVIDIA GeForce RTX 3060 12 GB (`PyTorch 2.6.0+cu124`)

| Vertices | Native CPU Mean (P95) | CUDA Mean (P95) | CUDA Speedup | Auto Backend & Mean |
|---:|---:|---:|---:|---|
| 1,024 | 20.43 ms (22.29) | **10.05 ms** (11.40) | **2.03×** | Native CPU (`20.74 ms`, `< 8,192v`) |
| 5,041 | 73.21 ms (77.25) | **16.45 ms** (17.57) | **4.45×** | Native CPU (`83.40 ms`, `< 8,192v`) |
| 10,000 | 131.16 ms (146.03) | **22.69 ms** (23.21) | **5.78×** | CUDA + CPU physics (**26.52 ms**) |
| 24,964 | 375.38 ms (399.43) | **40.99 ms** (43.87) | **9.16×** | CUDA + CPU physics (**44.31 ms**) |
| 50,176 | 808.00 ms (854.53) | **86.48 ms** (95.41) | **9.34×** | CUDA + CPU physics (**87.83 ms**) |

#### macOS arm64 — Apple M4 MacBook Air (`macOS 27.2.1`, bundled Metal wheel)

| Vertices | Native CPU Mean (P95) | Metal Mean (P95) | Metal Speedup | Auto Backend & Mean |
|---:|---:|---:|---:|---|
| 1,024 | 5.41 ms (6.07) | **5.00 ms** (7.46) | 1.08× | Native CPU (`4.93 ms`, `< 8,192v`) |
| 5,041 | 17.66 ms (18.30) | **10.36 ms** (12.33) | **1.70×** | Native CPU (`17.35 ms`, `< 8,192v`) |
| 10,000 | 30.45 ms (31.08) | **16.68 ms** (18.30) | **1.83×** | Metal + CPU physics (**16.41 ms**) |
| 24,964 | 73.64 ms (79.40) | **48.05 ms** (53.15) | **1.53×** | Metal + CPU physics (**47.03 ms**) |
| 50,176 | **154.02 ms** (175.27) | 192.44 ms (235.82) | 0.80× | Native CPU (`176.68 ms`, auto fallback) |

### Apple M4 MacBook Air (macOS arm64 — v1.6.0)

Core solver timings (`dt = 1/240`, `5` NeDO iterations, AC power, `scripts/benchmark.py`; full report in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Scenario | Vertices | Triangles | Backend | Mean / Substep |
|---|---:|---:|---|---:|
| 1K Cloth (no self-col) | 1,024 | 1,922 | Native C99 + Accelerate + GCD | **3.49 ms** (vs 16.44 ms NumPy BLAS) |
| 5K Cloth (no self-col) | 5,041 | 9,800 | Native C99 + Accelerate + GCD | **11.46 ms** (vs 83.48 ms NumPy BLAS) |
| 10K Cloth (no self-col) | 10,000 | 19,602 | Native C99 + Accelerate + GCD | **20.72 ms** |
| 25K Cloth (no self-col) | 24,964 | 49,298 | Native C99 + Accelerate + GCD | **51.76 ms** |
| 50K Cloth (no self-col) | 50,176 | 99,458 | Native C99 + Accelerate + GCD | **98.76 ms** |
| 2-Layer Cloth + Self-Col + DAT | 1,152 | 2,116 | Native C99 + Accelerate + GCD | **5.03 ms** |

In **Blender 5.3.0** headless integration tests on Apple M4 (including Blender BVH queries and mesh sync):
- **841-vert Cloth Demo** (`LIVE` quality, `4 substeps × 5 iters`): **15.8 ms/frame (63.2 FPS)**
- **841-vert Cloth Demo** (`4 substeps × 6 iters`): **17.9 ms/frame (55.8 FPS)** sync / **20.1 ms/frame (49.8 FPS)** async vs **73.2 ms/frame (13.7 FPS)** NumPy BLAS (**4.08× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col OFF): **55.3 ms/frame (18.1 FPS)** sync / **57.2 ms/frame (17.5 FPS)** async vs **316.4 ms/frame (3.2 FPS)** NumPy BLAS (**5.73× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col ON + DAT): **136.6 ms/frame (7.3 FPS)** sync / **139.3 ms/frame (7.2 FPS)** async vs **1,970.2 ms/frame (0.5 FPS)** NumPy BLAS (**14.43× faster**; **8.65× faster** than v1.5.0 native)
- **1,682-vert 2-Layer `MULTI_LAYER` (`4×6` SC + DAT)**: **81.7 ms/frame (12.2 FPS)** steady contact (`79.3 ms/frame` over 168-frame moving-sphere stress test, **0 cloth-cloth intersections**)

### Windows x64 (AMD Ryzen 7 1700, 8C/16T — v1.6.0)

Core solver substep timings (`dt = 1/240`, `5` iterations, `benchmarks/results_windows_x64.json`):

| Scenario | Vertices | Triangles | Backend | Mean / Substep |
|---|---:|---:|---|---:|
| 1K Cloth (no self-col) | 1,024 | 1,922 | Native C99 + Win32 ThreadPool + AVX2/FMA | **22.98 ms** (vs 125.95 ms NumPy BLAS) |
| 5K Cloth (no self-col) | 5,041 | 9,800 | Native C99 + Win32 ThreadPool + AVX2/FMA | **83.34 ms** (vs 703.96 ms NumPy BLAS) |
| 10K Cloth (no self-col) | 10,000 | 19,602 | Native C99 + Win32 ThreadPool + AVX2/FMA | **144.99 ms** |
| 25K Cloth (no self-col) | 24,964 | 49,298 | Native C99 + Win32 ThreadPool + AVX2/FMA | **428.40 ms** |
| 50K Cloth (no self-col) | 50,176 | 99,458 | Native C99 + Win32 ThreadPool + AVX2/FMA | **967.01 ms** |
| 2-Layer Cloth + Self-Col + DAT | 1,152 | 2,116 | Native C99 + Win32 ThreadPool + AVX2/FMA | **29.90 ms** |

In **Blender 5.2.5 LTS** headless integration tests on Windows (official Blender Windows builds ship NumPy without BLAS):
- **841-vert Cloth Demo** (`LIVE` quality, `4 substeps × 5 iters`): **88.3 ms/frame (11.3 FPS)**
- **841-vert Cloth Demo** (`4 substeps × 6 iters`): **106.5 ms/frame (9.4 FPS)** sync / **104.6 ms/frame (9.6 FPS)** async vs **2,255.3 ms/frame (0.44 FPS)** without native DLL (**21.2× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col OFF): **337.8 ms/frame (3.0 FPS)** sync / **328.5 ms/frame (3.0 FPS)** async vs **10,395.2 ms/frame (0.10 FPS)** without native DLL (**30.8× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col ON + DAT): **499.0 ms/frame (2.0 FPS)** sync / **515.5 ms/frame (1.9 FPS)** async vs **14,091.9 ms/frame (0.07 FPS)** without native DLL (**28.2× faster**; **4.39× faster** than v1.5.0 native)
- **1,682-vert 2-Layer `MULTI_LAYER` (`4×6` SC + DAT)**: **354.9 ms/frame (2.8 FPS)** sync / **382.4 ms/frame (2.6 FPS)** async (**0 cloth-cloth intersections** verified over 28 frames)

---

## Installation (Blender 4.2+ / Tested on Blender 4.2, 4.5, 5.2 LTS & 5.3)

1. Download the latest extension ZIP from [GitHub Releases](https://github.com/Ni-zav/nedo-blender/releases) and verify its SHA-256 against `SHA256SUMS.txt`. Choose the ZIP for your platform (Windows x64, macOS ARM64, or Linux x64), or the ZIP that includes all three wheels. On other platforms, use the `-numpy.zip` build.
2. In Blender, open **Edit → Preferences → Get Extensions**, choose **Install from Disk** from the menu, and select the downloaded ZIP.
3. Enable **NeDO Neural Physics** and open **3D Viewport → Sidebar (`N`) → NeDO**.

---

## Security & Offline Weight Conversion

- **No `.pt` pickle execution inside Blender**: The runtime loader strictly accepts non-executable `.npz` files with `allow_pickle=False` and verifies the bundled weights against their SHA-256 checksum.
- **No network access**: The add-on performs zero network requests.
- **Native acceleration**: Starting with 1.6.2, Blender installs the prebuilt accelerator from a bundled Python wheel. NeDO imports the module during use and falls back to NumPy if the accelerator is unavailable.
- To convert a new upstream `.pt` checkpoint offline: `python3 scripts/convert_weights.py path/to/checkpoint.pt path/to/output.npz`.
- See [SECURITY.md](SECURITY.md) for full security architecture and vulnerability reporting.

---

## Documentation

- [User Guide](docs/USER_GUIDE.md)
- [Simulate clothing on an animated character](docs/GARMENTS.md)
- [Technical Architecture](docs/ARCHITECTURE.md)
- [Reproducible Benchmarks](docs/BENCHMARKS.md)
- [Security Policy](SECURITY.md)
- [Third-Party Notices & Provenance](THIRD_PARTY_NOTICES.md)
- [Changelog](CHANGELOG.md)
- [Audit Report](AUDIT_REPORT.md)

---

## License

This Blender add-on/extension is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)** — see [LICENSE](LICENSE).
Upstream Apache-2.0 copyright notices and attributions (Neural Deformable Optimizer and Newton Physics DAT) are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
