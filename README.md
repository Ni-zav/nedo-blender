# NeDO Neural Physics for Blender

> **Independent, Unofficial Integration**: This repository is an independent, community-built Blender add-on/extension integrating **Neural Deformable Optimizer (NeDO)**. It is **not** officially affiliated with, endorsed by, or maintained by NVIDIA, Dalian University of Technology, or the original NeDO authors.
>
> - **Original NeDO Research & Authors**: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (Dalian University of Technology & NVIDIA)
> - **Upstream Repository**: https://github.com/zhojyu/nedo
> - **Official Project Page & WebGPU Demo**: https://zhoujingyu.com/nedo/
> - **Original Paper**: https://zhoujingyu.com/nedo.pdf

---

## What Is Upstream vs. What This Project Contributes

- **From Upstream Research (`zhojyu/nedo` & Newton Physics, Apache-2.0)**:
  - The 113,574-parameter `LearnedOptimizer` neural network architecture and physical incremental-potential formulation.
  - Pretrained weights converted from `checkpoints/2026-12-05.pt` (SHA-256 verified; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
  - Divide-and-Truncate (DAT) separating-plane contact truncation adapted from Newton Physics (`Copyright (c) 2025-2026 The Newton Developers`).
- **Original Engineering in This Repository (GPL-3.0-or-later)**:
  - Zero-external-dependency Blender 4.2+ / 5.2 integration (no PyTorch, CUDA, Warp, or Conda required).
  - Non-executable `.npz` weight loading (`allow_pickle=False`) with SHA-256 integrity checks and an offline fail-closed `.pt` converter (`scripts/convert_weights.py`).
  - Native multi-threaded C99 kernels across macOS (Apple Accelerate BLAS / vForce SIMD / GCD), Windows (persistent Win32 ThreadPool + runtime AVX2/FMA GEMM), and Linux (Pthread Worker Pool + runtime AVX2/FMA GEMM) with automatic NumPy fallback.
  - Non-blocking substep-level async Live Playback & Modal Baking (`ThreadPoolExecutor` worker), honest Windows BLAS/DLL diagnostics, easy-first Blender N-Panel UI (`View3D > N > NeDO`), material & quality presets, `.pc2` Point Cache & Shape Key baking, Armature/Deformer `Pin Target` & soft attachment springs, coupled Cloth↔SoftBody/multi-layer solver, Joint Body DAT, Vertex Group stiffness/density/bending maps, and visual tearing (`Geometry Nodes`).

---

## Verified Benchmarks

### Apple M4 MacBook Air (macOS arm64 — v1.5.0)

Core solver timings (`dt = 1/240`, `5` NeDO iterations, AC power, `scripts/benchmark.py`; full report in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Scenario | Vertices | Triangles | Backend | Mean / Substep |
|---|---:|---:|---|---:|
| 1K Cloth (no self-col) | 1,024 | 1,922 | Native C99 + Accelerate + GCD | **4.53 ms** (vs 16.68 ms NumPy BLAS) |
| 5K Cloth (no self-col) | 5,041 | 9,800 | Native C99 + Accelerate + GCD | **14.08 ms** (vs 82.43 ms NumPy BLAS) |
| 10K Cloth (no self-col) | 10,000 | 19,602 | Native C99 + Accelerate + GCD | **27.49 ms** |
| 25K Cloth (no self-col) | 24,964 | 49,298 | Native C99 + Accelerate + GCD | **71.29 ms** |
| 50K Cloth (no self-col) | 50,176 | 99,458 | Native C99 + Accelerate + GCD | **146.64 ms** |
| 2-Layer Cloth + Self-Col + DAT | 1,152 | 2,116 | Native C99 + Accelerate + GCD | **12.45 ms** |

In **Blender 5.3.0** headless integration tests on Apple M4 (including Blender BVH queries and mesh sync):
- **841-vert Cloth Demo** (`LIVE` quality, `4 substeps × 5 iters`): **20.1 ms/frame (49.7 FPS)**
- **841-vert Cloth Demo** (`4 substeps × 6 iters`): **22.4 ms/frame (44.6 FPS)** sync / **24.2 ms/frame (41.3 FPS)** async vs **71.0 ms/frame (14.1 FPS)** NumPy BLAS (**3.17× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`): **59.0 ms/frame (16.9 FPS)** sync / **60.5 ms/frame (16.5 FPS)** async vs **310.3 ms/frame (3.2 FPS)** NumPy BLAS (**5.26× faster**, bit-exact async parity `0.00e+00`)

### Windows x64 (AMD Ryzen 7 1700, 8C/16T — v1.5.0)

Core solver substep timings (`dt = 1/240`, `5` iterations, `benchmarks/results_windows_x64.json`):

| Scenario | Vertices | Triangles | Backend | Mean / Substep |
|---|---:|---:|---|---:|
| 1K Cloth (no self-col) | 1,024 | 1,922 | Native C99 + Win32 ThreadPool + AVX2/FMA | **38.10 ms** (vs 150.08 ms NumPy BLAS) |
| 5K Cloth (no self-col) | 5,041 | 9,800 | Native C99 + Win32 ThreadPool + AVX2/FMA | **150.97 ms** (vs 876.10 ms NumPy BLAS) |
| 10K Cloth (no self-col) | 10,000 | 19,602 | Native C99 + Win32 ThreadPool + AVX2/FMA | **319.37 ms** |
| 25K Cloth (no self-col) | 24,964 | 49,298 | Native C99 + Win32 ThreadPool + AVX2/FMA | **696.50 ms** |
| 50K Cloth (no self-col) | 50,176 | 99,458 | Native C99 + Win32 ThreadPool + AVX2/FMA | **1893.39 ms** |
| 2-Layer Cloth + Self-Col + DAT | 1,152 | 2,116 | Native C99 + Win32 ThreadPool + AVX2/FMA | **62.36 ms** |

In **Blender 5.2.5 LTS** on Windows (official Blender Windows builds ship NumPy without BLAS):
- **841-vert Cloth Demo** (`4 substeps × 5 iters`): **226.8 ms/frame (4.41 FPS)** with the v1.5.0 AVX2/FMA DLL vs **2,244.4 ms/frame (0.45 FPS)** without native DLL (**~9.9× faster**)
- **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`): **535.8 ms/frame (1.87 FPS)** with the v1.5.0 AVX2/FMA DLL vs **10,615.8–11,417.1 ms/frame** without native DLL (**~20.5× faster**, and non-blocking async so the UI never freezes)

---

## Installation (Blender 4.2+ / Tested on Blender 4.2, 4.5, 5.2 LTS & 5.3)

1. Download **`nedo_sim-1.5.0.zip`** (one universal ZIP containing prebuilt native libraries for **Windows x64, macOS arm64, and Linux x64** together; platform-specific zips are also attached for Blender Extensions store workflows) from [GitHub Releases](https://github.com/Ni-zav/nedo-blender/releases) and verify its SHA-256 against `SHA256SUMS.txt`. **Do not use GitHub's "Code → Download ZIP"**—source snapshots do not include the prebuilt Windows/Linux native libraries.
2. In Blender: **Edit → Preferences → Get Extensions** (or **Add-ons**) → `▾` → **Install from Disk...** → select `nedo_sim-1.5.0.zip`.
3. Enable **NeDO Neural Physics** and open **3D Viewport → Sidebar (`N`) → NeDO**.

---

## Security & Offline Weight Conversion

- **No `.pt` pickle execution inside Blender**: The runtime loader strictly accepts non-executable `.npz` files with `allow_pickle=False` and verifies the bundled weights against their SHA-256 checksum.
- **No network access**: The add-on performs zero network requests.
- **Explicit native compilation**: Pre-built native libraries are optional; local compilation only runs if the user explicitly clicks *Compile Native Accelerator*.
- To convert a new upstream `.pt` checkpoint offline: `python3 scripts/convert_weights.py path/to/checkpoint.pt path/to/output.npz`.
- See [SECURITY.md](SECURITY.md) for full security architecture and vulnerability reporting.

---

## Documentation

- [User Guide](docs/USER_GUIDE.md)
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
