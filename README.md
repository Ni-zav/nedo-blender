# NeDO Neural Physics for Blender (4.2 LTS – 5.2+ LTS)

A fast, zero-dependency Blender add-on / extension powered by **Neural Deformable Optimizer (NeDO)** — the 113K-parameter learned iterative physics solver by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen (NVIDIA & Dalian University of Technology).

- **Super Easy by Default**: 1-click **Cloth**, **Soft Body**, **Collider**, **Material Presets**, **Play Live**, **Bake Timeline**, and **Demo Scenes**.
- **Full Complexity Inside `Advanced`**: All physical elasticity parameters, DAT penetration-free self-collision, loose-edge sewing/stitching, plasticity, tearing/fracture, wind, custom `.pt`/`.npz` checkpoints, and live diagnostics — tucked cleanly inside a collapsed **Advanced** section.
- **Zero External Python Dependencies**: Ships with the official pretrained 113K-parameter NeDO weights (`nedo_2026_12_05.npz`) and a pure-Python `.pt` checkpoint loader. **No PyTorch, CUDA, Warp, or Conda required.**
- **Blazing Fast**: Includes a compiled **Native C99 + Apple Accelerate BLAS / vForce SIMD** accelerator (`3.5x–10x` faster than pure NumPy), with automatic cross-platform NumPy fallback.

---

## Benchmarks (Apple M4 MacBook Air, Blender 5.2.5 LTS)

| Scenario | Mesh Complexity | Backend | Speed |
|---|---|---|---|
| Cloth Drop on Sphere | 841 verts / 1,568 tris (4 substeps × 6 iters) | Native C99 + Accelerate | **26.9 FPS** live / **26.6 FPS** bake |
| Squishy Soft Body | 320 tetrahedra + barycentric skinning | Native C99 + Accelerate | **76.2 FPS** live |
| Core Substep Microbenchmark | 1,089 verts / 2,048 tris (6 iters) | Native C99 + Accelerate | **6.25 ms/substep** (vs 21.71 ms NumPy) |

---

## Installation (Blender 5.2 LTS / 4.5 LTS / 4.2 LTS)

### Option A — Install Pre-Packaged Zip (Recommended)
1. Locate `dist/nedo_sim-1.0.0.zip` (or build it via `python3 scripts/package_addon.py`).
2. In Blender: **Edit → Preferences → Get Extensions** (or **Add-ons**) → click the top-right dropdown `▾` → **Install from Disk...**
3. Select `dist/nedo_sim-1.0.0.zip` and enable **NeDO Neural Physics**.
4. Open the 3D Viewport sidebar (`N` key) → click the **NeDO** tab.

### Option B — Symlink for Live Development
```bash
# macOS (Blender 5.2)
ln -s /Users/nigel/Documents/code/blender/nedo-blender/nedo_sim \
  "$HOME/Library/Application Support/Blender/5.2/scripts/addons/nedo_sim"
```
(Replace `5.2` with `4.2` or `4.5` for other LTS versions.)

---

## Quick Start (30 Seconds)

1. Open **3D Viewport → Sidebar (`N`) → NeDO**.
2. Click **Demo: Cloth**, **2-Layer**, or **Soft Body** — or select your own mesh and click **Cloth** / **Soft Body** / **Collider**.
3. Pick a **Preset** (*Cotton*, *Silk*, *Denim*, *Leather*, *Squishy Rubber*, *Soft Jelly*, etc.).
4. Click **Play Live** to watch real-time simulation in the viewport, or **Bake Timeline** to bake animated Shape Keys for Cycles/Eevee rendering and FBX/USD/glTF export.

---

## Folder Structure

```text
nedo-blender/
├── README.md                      # This overview
├── docs/
│   ├── USER_GUIDE.md              # Easy mode + every Advanced parameter explained
│   └── ARCHITECTURE.md            # Exact NeDO math, Y-up<->Z-up bridge, C99/Accelerate kernel
├── dist/
│   └── nedo_sim-1.0.0.zip         # Ready-to-install Blender 4.2–5.2+ LTS addon/extension zip
├── nedo_sim/                      # The Blender addon package
│   ├── blender_manifest.toml      # Blender 4.2+/5.2 Extension manifest
│   ├── __init__.py                # Registration, bl_info, Add-on Preferences
│   ├── properties.py              # Scene/Object properties & material presets
│   ├── operators.py               # 1-click setup, Play Live, Bake, Demo Scenes, Native Build
│   ├── ui.py                      # Easy-first N-Panel with collapsible Advanced section
│   ├── weights/
│   │   └── nedo_2026_12_05.npz    # Bundled 113K-param official NeDO weights
│   ├── core/                      # Pure-NumPy + Native C99/Accelerate solver engine
│   └── bridge/                    # Blender Mesh, BVHTree colliders, Tet cage, Shape Key baker
├── scripts/
│   ├── convert_weights.py         # Convert any official NeDO .pt checkpoint -> .npz (no PyTorch)
│   ├── build_native.py            # Compile nedo_core.c for current CPU/OS
│   └── package_addon.py           # Build dist/nedo_sim-1.0.0.zip
└── tests/
    └── test_core_parity.py        # Finite-diff gradient checks, C vs NumPy parity & benchmark
```

---

## Credits & License

- **NeDO Paper & Pretrained Weights**: Zhou et al., *Neural Deformable Optimizer* (2026), [zhoujingyu.com/nedo](https://zhoujingyu.com/nedo/) ([Apache-2.0](reference_nedo/LICENSE)).
- **DAT Collision**: Adapted from Newton Physics (Apache-2.0).
- **NeDO Blender Add-on**: Licensed under **Apache-2.0**.
