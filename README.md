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
  - Native multi-threaded C99 kernels across macOS (Apple Accelerate BLAS / vForce SIMD / GCD), Windows (Win32 ThreadPool + Tiled GEMM), and Linux (Pthread Worker Pool + Tiled GEMM) with automatic NumPy fallback.
  - Easy-first Blender N-Panel UI (`View3D > N > NeDO`), material & quality presets, `.pc2` Point Cache & Shape Key modal baking, Armature/Deformer `Pin Target` & soft attachment springs, coupled Cloth↔SoftBody/multi-layer solver, Joint Body DAT, Vertex Group stiffness/density/bending maps, visual tearing (`Geometry Nodes`), cloth stretch/crease plasticity, and live viewport playback.

---

## Verified Benchmarks (Apple M4 MacBook Air)

Reproducible core solver timings (`dt = 1/240`, `5` NeDO iterations, `scripts/benchmark.py`; full report in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Scenario | Vertices | Triangles | Backend | Mean / Substep |
|---|---:|---:|---|---:|
| 1K Cloth (no self-col) | 1,024 | 1,922 | Native C99 + Accelerate + GCD | **6.14 ms** (vs 32.91 ms NumPy) |
| 5K Cloth (no self-col) | 5,041 | 9,800 | Native C99 + Accelerate + GCD | **21.21 ms** (vs 157.63 ms NumPy) |
| 10K Cloth (no self-col) | 10,000 | 19,602 | Native C99 + Accelerate + GCD | **48.49 ms** |
| 25K Cloth (no self-col) | 24,964 | 49,298 | Native C99 + Accelerate + GCD | **124.88 ms** |
| 50K Cloth (no self-col) | 50,176 | 99,458 | Native C99 + Accelerate + GCD | **238.21 ms** |
| 2-Layer Cloth + Self-Col + DAT | 1,152 | 2,116 | Native C99 + Accelerate + GCD | **20.64 ms** |

In Blender 5.2.5 LTS headless integration tests (including Blender BVH queries and mesh sync):
- Single-layer Cloth Demo (`LIVE` quality, 4 substeps × 5 iters): **46.1 FPS**
- Two-layer Cloth + Self-Collision + DAT (2 substeps × 4 iters): **33.1 FPS**

---

## Installation (Blender 4.2+ / Tested on Blender 5.2.5 LTS)

1. Download `nedo_sim-1.4.0.zip` (or the platform-specific `nedo_sim-1.4.0-<platform>.zip`) from [GitHub Releases](https://github.com/Ni-zav/nedo-blender/releases) (verify its SHA-256 against `SHA256SUMS.txt`).
2. In Blender: **Edit → Preferences → Get Extensions** (or **Add-ons**) → `▾` → **Install from Disk...** → select the `.zip`.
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
