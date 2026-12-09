# NeDO Blender — Reproducible Benchmarks

## 1. Apple M4 MacBook Air (macOS arm64 — v1.6.0)

- **Hardware**: Apple M4 (10-core: 4P + 6E, arm64, AC power, Low Power Mode off)
- **OS**: macOS-27.2.1-arm64-arm-64bit-Mach-O
- **Python / NumPy**: Python 3.13.18 / NumPy 2.5.5
- **Command**: `uv run --with numpy python3 scripts/benchmark.py --output-json benchmarks/results.json --no-write-md`
- **Results JSON**: `benchmarks/results.json`
- **Note**: Core solver substep benchmarks (`dt = 1/240`, `iterations = 5`), separated from Blender viewport/Eevee rendering overhead.

| Case | Backend | Verts | Tris | Self-Col / DAT | Init (ms) | Mean (ms) | Median (ms) | P95 (ms) | Substeps/s | Max Stretch | Finite |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| `1K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | OFF | 6.4 | **3.49** | 3.47 | 4.05 | 286.8 | 1.036 | Yes |
| `1K_numpy` | NumPy (BLAS) | 1,024 | 1,922 | OFF | 5.5 | **16.44** | 16.39 | 16.65 | 60.8 | 1.015 | Yes |
| `5K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 5,041 | 9,800 | OFF | 25.9 | **11.46** | 11.44 | 11.78 | 87.2 | 1.033 | Yes |
| `5K_numpy` | NumPy (BLAS) | 5,041 | 9,800 | OFF | 26.7 | **83.48** | 83.50 | 84.84 | 12.0 | 1.008 | Yes |
| `10K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 10,000 | 19,602 | OFF | 52.0 | **20.72** | 20.70 | 21.48 | 48.3 | 1.027 | Yes |
| `25K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 24,964 | 49,298 | OFF | 146.5 | **51.76** | 51.86 | 52.12 | 19.3 | 1.026 | Yes |
| `50K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 50,176 | 99,458 | OFF | 307.1 | **98.76** | 99.15 | 99.45 | 10.1 | 1.030 | Yes |
| `1K_selfcol_dat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | ON + DAT | 16.8 | **4.33** | 4.32 | 5.05 | 230.9 | 1.015 | Yes |
| `1K_selfcol_nodat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | ON (no DAT) | 10.8 | **4.11** | 4.18 | 4.45 | 243.5 | 1.015 | Yes |
| `2layer_1K_dat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,152 | 2,116 | ON + DAT | 11.2 | **5.03** | 5.00 | 5.78 | 198.7 | 1.011 | Yes |
| `5K_sustained_60` | Native C99 + Accelerate BLAS + GCD Multi-Core | 5,041 | 9,800 | OFF | 27.2 | **11.16** | 11.15 | 11.69 | 89.6 | 3.869 | Yes |

---

## 2. Windows x64 (AMD Ryzen 7 1700, 8C/16T) — v1.6.0

- **Hardware**: AMD Ryzen 7 1700 Eight-Core Processor (AMD64)
- **OS**: Windows-10-10.0.19045-SP0
- **Python / NumPy**: Python 3.14.7 / NumPy 2.5.4 (with `scipy-openblas` for the standalone NumPy control)
- **Command**: `python scripts/benchmark.py --output-json benchmarks/results_windows_x64.json --no-write-md`
- **Results JSON**: `benchmarks/results_windows_x64.json`

| Case | Backend | Verts | Tris | Self-Col / DAT | Init (ms) | Mean (ms) | Median (ms) | P95 (ms) | Substeps/s | Max Stretch | Finite |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| `1K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | OFF | 89.4 | **22.98** | 22.40 | 25.55 | 43.5 | 1.037 | Yes |
| `1K_numpy` | NumPy (BLAS) | 1,024 | 1,922 | OFF | 23.9 | **125.95** | 124.22 | 133.84 | 7.9 | 1.015 | Yes |
| `5K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 5,041 | 9,800 | OFF | 116.6 | **83.34** | 83.62 | 91.71 | 12.0 | 1.032 | Yes |
| `5K_numpy` | NumPy (BLAS) | 5,041 | 9,800 | OFF | 125.8 | **703.96** | 707.62 | 736.51 | 1.4 | 1.008 | Yes |
| `10K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 10,000 | 19,602 | OFF | 227.9 | **144.99** | 144.39 | 153.74 | 6.9 | 1.026 | Yes |
| `25K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 24,964 | 49,298 | OFF | 810.8 | **428.40** | 419.63 | 452.21 | 2.3 | 1.026 | Yes |
| `50K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 50,176 | 99,458 | OFF | 1388.6 | **967.01** | 992.78 | 998.73 | 1.0 | 1.033 | Yes |
| `1K_selfcol_dat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | ON + DAT | 41.0 | **28.97** | 28.50 | 32.14 | 34.5 | 1.015 | Yes |
| `1K_selfcol_nodat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | ON (no DAT) | 43.2 | **26.27** | 26.62 | 27.36 | 38.1 | 1.015 | Yes |
| `2layer_1K_dat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,152 | 2,116 | ON + DAT | 40.7 | **29.90** | 29.75 | 32.41 | 33.4 | 1.011 | Yes |
| `5K_sustained_60` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 5,041 | 9,800 | OFF | 116.3 | **86.77** | 85.12 | 100.27 | 11.5 | 3.882 | Yes |

---

## 3. Blender 5.2.5 LTS Windows Real-World Viewport Comparison

Official Blender Windows builds (4.2 LTS, 4.5 LTS, 5.2 LTS, 5.3) ship NumPy compiled without BLAS (`blas: auto` / `{}`). Without the Windows native DLL, matmuls fall back to single-threaded scalar loops (`135.5 ms` vs `3.05 ms` for `(3844×96) @ (96×384)`), blocking the UI thread past Windows' 5-second `(Not Responding)` threshold.

With v1.6.0's upgraded `4×16` AVX2/FMA GEMM, Morton LBVH broad-phase, parallel elasticity/contact/DAT kernels, and fused NN tiling, measured in headless **Blender 5.2.5 LTS** on the same AMD Ryzen 7 1700 (including BVH body colliders and mesh sync):

| Scenario | Blender NumPy (No BLAS) | v1.6.0 Native Sync | v1.6.0 Native Async | Native Speedup vs NumPy |
|---|---:|---:|---:|---:|
| **841-vert Cloth Demo** (`4 substeps × 5 iters`, LIVE, Self-Col OFF) | — | **88.3 ms/frame** *(11.3 FPS)* | — | — |
| **841-vert Cloth Demo** (`4 substeps × 6 iters`, Self-Col OFF) | 2,255.3 ms/frame *(0.44 FPS)* | **106.5 ms/frame** *(9.4 FPS)* | **104.6 ms/frame** *(9.6 FPS)* | **21.2×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col OFF) | 10,395.2 ms/frame *(0.10 FPS)* | **337.8 ms/frame** *(3.0 FPS)* | **328.5 ms/frame** *(3.0 FPS)* | **30.8×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col ON + DAT) | 14,091.9 ms/frame *(0.07 FPS)* | **499.0 ms/frame** *(2.0 FPS)* | **515.5 ms/frame** *(1.9 FPS)* | **28.2×** *(4.39× vs v1.5.0)* |
| **1,682-vert `MULTI_LAYER` (2-Layer Cotton+Silk)** (`4 substeps × 6 iters`, SC + DAT) | — | **354.9 ms/frame** *(2.8 FPS)* | **382.4 ms/frame** *(2.6 FPS)* | **0 overlapping tris** |

- Async vs. Sync vertex positions verified bit-exact (`max diff = 0.00e+00`) and 28-frame `MULTI_LAYER` verified zero-interpenetration (`max_tri_overlaps = 0`) in `tests/test_async_and_diagnostics.py` under Blender 5.2.5 LTS.
- Live Playback and Modal Baking run asynchronously on a background worker thread per substep so Blender's UI stays responsive even on dense scenes.

---

## 4. Blender 5.3.0 macOS ARM64 (Apple M4) Real-World Viewport Comparison

Unlike Windows builds, official macOS Blender builds ship NumPy linked against Apple Accelerate BLAS (`has_blas: True`). With v1.6.0's Morton LBVH broad-phase, parallel collision/DAT, and fused NN tiling, even dense self-collision + DAT scenes run **8.7×–14.4× faster**:

Measured in headless **Blender 5.3.0** on the same Apple M4 MacBook Air (AC power, Low Power Mode off; including BVH body colliders and mesh sync):

| Scenario | Blender NumPy (Accelerate BLAS) | v1.6.0 Native Sync | v1.6.0 Native Async | Native Speedup vs NumPy |
|---|---:|---:|---:|---:|
| **841-vert Cloth Demo** (`4 substeps × 5 iters`, LIVE, Self-Col OFF) | — | **15.8 ms/frame** *(63.2 FPS)* | — | — |
| **841-vert Cloth Demo** (`4 substeps × 6 iters`, Self-Col OFF) | 73.2 ms/frame *(13.7 FPS)* | **17.9 ms/frame** *(55.8 FPS)* | **20.1 ms/frame** *(49.8 FPS)* | **4.08×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col OFF) | 316.4 ms/frame *(3.2 FPS)* | **55.3 ms/frame** *(18.1 FPS)* | **57.2 ms/frame** *(17.5 FPS)* | **5.73×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col ON + DAT) | 1,970.2 ms/frame *(0.5 FPS)* | **136.6 ms/frame** *(7.3 FPS)* | **139.3 ms/frame** *(7.2 FPS)* | **14.43×** |
| **1,682-vert `MULTI_LAYER` (2-Layer Cotton+Silk)** (`4 substeps × 6 iters`, SC + DAT) | — | **81.7 ms/frame** *(12.2 FPS)* | — | **0 overlapping tris** |

- Over the **168-frame animated sphere twist & sway stress test** (`MULTI_LAYER` 1,682v + `SC + DAT` + `Subsurf L2`), v1.6.0 averaged **79.3 ms/frame (`12.6 FPS`)** with **`0` simulated cloth-cloth overlaps** and `+11.03 mm` minimum sphere clearance.
- Async vs. Sync vertex positions verified bit-exact (`max diff = 0.00e+00`) in `tests/test_async_and_diagnostics.py` under Blender 5.3.0.
