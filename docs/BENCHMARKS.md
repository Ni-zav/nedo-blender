# NeDO Blender — Reproducible Benchmarks

## 1. Apple M4 MacBook Air (macOS arm64)

- **Hardware**: Apple M4 (arm64)
- **OS**: macOS-27.2.1-arm64-arm-64bit-Mach-O
- **Python / NumPy**: Python 3.13.18 / NumPy 2.5.5
- **Command**: `uv run --with numpy python3 scripts/benchmark.py`
- **Note**: Core solver substep benchmarks (`dt = 1/240`, `iterations = 5`), separated from Blender viewport/Eevee rendering overhead.

| Case | Backend | Verts | Tris | Self-Col / DAT | Init (ms) | Mean (ms) | Median (ms) | P95 (ms) | Substeps/s | Max Stretch | Finite |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| `1K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | OFF | 13.3 | **6.14** | 6.14 | 6.73 | 162.7 | 1.036 | Yes |
| `1K_numpy` | NumPy (BLAS) | 1,024 | 1,922 | OFF | 10.5 | **32.91** | 32.88 | 33.44 | 30.4 | 1.015 | Yes |
| `5K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 5,041 | 9,800 | OFF | 52.1 | **21.21** | 21.18 | 21.55 | 47.1 | 1.032 | Yes |
| `5K_numpy` | NumPy (BLAS) | 5,041 | 9,800 | OFF | 51.1 | **157.63** | 157.84 | 159.22 | 6.3 | 1.008 | Yes |
| `10K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 10,000 | 19,602 | OFF | 102.2 | **48.49** | 48.70 | 50.82 | 20.6 | 1.027 | Yes |
| `25K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 24,964 | 49,298 | OFF | 269.8 | **124.88** | 125.74 | 126.48 | 8.0 | 1.026 | Yes |
| `50K_native` | Native C99 + Accelerate BLAS + GCD Multi-Core | 50,176 | 99,458 | OFF | 594.9 | **238.21** | 238.92 | 239.20 | 4.2 | 1.030 | Yes |
| `1K_selfcol_dat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | ON + DAT | 20.7 | **10.78** | 9.08 | 17.65 | 92.8 | 1.017 | Yes |
| `1K_selfcol_nodat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,024 | 1,922 | ON (no DAT) | 19.4 | **15.52** | 14.14 | 19.18 | 64.4 | 1.015 | Yes |
| `2layer_1K_dat` | Native C99 + Accelerate BLAS + GCD Multi-Core | 1,152 | 2,116 | ON + DAT | 21.1 | **20.64** | 17.82 | 33.43 | 48.5 | 1.014 | Yes |
| `5K_sustained_60` | Native C99 + Accelerate BLAS + GCD Multi-Core | 5,041 | 9,800 | OFF | 51.8 | **21.14** | 21.03 | 22.15 | 47.3 | 3.870 | Yes |

---

## 2. Windows x64 (AMD Ryzen 7 1700, 8C/16T) — v1.5.0

- **Hardware**: AMD Ryzen 7 1700 Eight-Core Processor (AMD64)
- **OS**: Windows-10-10.0.19045-SP0
- **Python / NumPy**: Python 3.14.7 / NumPy 2.5.4 (with `scipy-openblas` for the standalone NumPy control)
- **Command**: `python scripts/benchmark.py --output-json benchmarks/results_windows_x64.json --no-write-md`
- **Results JSON**: `benchmarks/results_windows_x64.json`

| Case | Backend | Verts | Tris | Self-Col / DAT | Init (ms) | Mean (ms) | Median (ms) | P95 (ms) | Substeps/s | Max Stretch | Finite |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| `1K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | OFF | 176.5 | **38.10** | 36.03 | 46.81 | 26.2 | 1.036 | Yes |
| `1K_numpy` | NumPy (BLAS) | 1,024 | 1,922 | OFF | 22.9 | **150.08** | 145.00 | 179.04 | 6.7 | 1.015 | Yes |
| `5K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 5,041 | 9,800 | OFF | 121.2 | **150.97** | 149.86 | 160.22 | 6.6 | 1.032 | Yes |
| `5K_numpy` | NumPy (BLAS) | 5,041 | 9,800 | OFF | 122.3 | **876.10** | 867.06 | 1004.06 | 1.1 | 1.008 | Yes |
| `10K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 10,000 | 19,602 | OFF | 261.9 | **319.37** | 297.13 | 427.19 | 3.1 | 1.026 | Yes |
| `25K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 24,964 | 49,298 | OFF | 693.1 | **696.50** | 678.68 | 751.98 | 1.4 | 1.026 | Yes |
| `50K_native` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 50,176 | 99,458 | OFF | 1500.6 | **1893.39** | 1681.62 | 2351.45 | 0.5 | 1.033 | Yes |
| `1K_selfcol_dat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | ON + DAT | 43.7 | **60.44** | 55.75 | 88.62 | 16.5 | 1.019 | Yes |
| `1K_selfcol_nodat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,024 | 1,922 | ON (no DAT) | 40.1 | **48.64** | 45.03 | 69.40 | 20.6 | 1.015 | Yes |
| `2layer_1K_dat` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 1,152 | 2,116 | ON + DAT | 44.4 | **62.36** | 54.75 | 83.17 | 16.0 | 1.018 | Yes |
| `5K_sustained_60` | Native C99 + Win32 ThreadPool + AVX2/FMA GEMM | 5,041 | 9,800 | OFF | 126.4 | **162.20** | 149.90 | 220.06 | 6.2 | 3.875 | Yes |

---

## 3. Blender 5.2.5 LTS Windows Real-World Viewport Comparison

Official Blender Windows builds (4.2 LTS, 4.5 LTS, 5.2 LTS, 5.3) ship NumPy compiled without BLAS (`blas: auto` / `{}`). Without the Windows native DLL, matmuls fall back to single-threaded scalar loops (`135.5 ms` vs `3.05 ms` for `(3844×96) @ (96×384)`), blocking the UI thread past Windows' 5-second `(Not Responding)` threshold.

Measured in headless **Blender 5.2.5 LTS** on the same AMD Ryzen 7 1700 (including BVH body colliders and mesh sync):

| Scenario | Blender NumPy (No BLAS) | v1.5.0 Native C99 AVX2/FMA DLL | Speedup |
|---|---:|---:|---:|
| **841-vert Cloth Demo** (`4 substeps × 5/6 iters`, Self-Col OFF) | 2,244.4 ms/frame *(0.45 FPS)* | **226.8 ms/frame** *(4.41 FPS)* | **~9.9×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col OFF) | 10,615.8–11,417.1 ms/frame *(~0.09 FPS)* | **535.8 ms/frame** *(1.87 FPS)* | **~20.5×** |
| **3,844-vert Cloth + Sphere/Floor** (`4 substeps × 6 iters`, Self-Col ON + DAT) | 12,948.9 ms/frame *(~0.08 FPS)* | **2,188.4 ms/frame** *(0.46 FPS)* | **~5.9×** |

In addition, v1.5.0 runs Live Playback and Modal Baking asynchronously on a background worker thread per substep so Blender's UI stays responsive even on dense scenes.
