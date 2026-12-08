# NeDO Blender — Reproducible Benchmarks

- **Hardware**: Apple M4 (arm64)
- **OS**: macOS-27.2.1-arm64-arm-64bit-Mach-O
- **Python / NumPy**: Python 3.13.18 / NumPy 2.5.5
- **Command**: `uv run --with numpy python3 scripts/benchmark.py`
- **Note**: These are core solver substep benchmarks (`dt = 1/240`, `iterations = 5`), separated from Blender viewport/Eevee rendering overhead.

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
