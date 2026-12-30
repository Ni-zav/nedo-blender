# NeDO Blender Add-on — Technical Architecture

## 1. Faithful Implementation of NeDO (Zhou et al., 2026)

NeDO solves the implicit Euler incremental potential at every substep $\Delta t$:
$$x^{t+1} = \arg\min_x \frac{1}{2 \Delta t^2} \|x - \tilde{x}\|_M^2 + E_{\text{elastic}}(x) + E_{\text{gravity}}(x) + E_{\text{contact}}(x) + E_{\text{friction}}(x) + E_{\text{stitch}}(x)$$

Instead of assembling sparse Hessians or running hundreds of Gauss-Seidel/VBD passes, NeDO runs $K$ iterations (typically $5\text{–}15$) of a **113,574-parameter Graph Neural Optimizer** (`LearnedOptimizer`) whose sole inputs are:
1. Normalized current analytical gradient $\nabla E(x^{(k)}) / \text{RMS}$
2. Normalized previous gradient $\nabla E(x^{(k-1)}) / \text{RMS}$
3. Normalized previous displacement $\Delta x^{(k-1)} / \exp(\log s^{(k-1)})$

All three channels are soft-clipped via $10 \tanh(v / 10)$, passed through a 96-wide encoder, 1 `MeanGraphBlock` (LayerNorm → CSR neighbor mean with self-loops → Linear + Residual → LayerNorm → 384-wide GELU MLP + Residual), output LayerNorm, a per-vertex `direction_head` ($\tanh$), and a global mean-pooled `scale_head` updating per-axis $\log s$.

## 2. Coordinate Frame Fidelity (Z-up ↔ Y-up)

Because the pretrained NeDO checkpoint (`2026-12-05.pt`) was trained on Y-up scenes (gravity along $-Y$) and has a 3-channel per-axis scale controller, the Blender bridge converts world-space coordinates via an exact orthogonal rotation:
- Blender → NeDO: $(x, y, z) \mapsto (x, z, -y)$
- NeDO → Blender: $(x, y, z) \mapsto (x, -z, y)$

This guarantees 100% parity with the pretrained weights.

## 3. Zero-Dependency Secure Weight Loader

`nedo_sim/core/weights.py` exclusively loads non-executable `.npz` archives (`allow_pickle=False`) with strict schema/shape/finiteness validation and SHA-256 verification of the bundled weights (December 5, December 8, and December 28, 2026). Upstream PyTorch `.pt` checkpoints are converted offline via the fail-closed converter `scripts/convert_weights.py` (no PyTorch dependency).

## 4. Cross-Platform Compute Backends (Native C99 + Multi-Core / Pure NumPy)

- **Native C99 Kernel (`nedo_sim/core/native/nedo_core.c`)**:
  - `nedo_cloth_elasticity_grad_ex`: Tight C99 loop for 2D Neo-Hookean stretching + dihedral bending supporting per-face stiffness scales and non-zero rest angles.
  - `nedo_tet_elasticity_grad_ex`: Tight C99 loop for 3D Stable Neo-Hookean tetrahedral elasticity with per-tet stiffness scales.
  - `nedo_network_forward_dn`: Arbitrary-depth graph neural forward pass using **Apple Accelerate `cblas_sgemm` + vForce SIMD + GCD** on macOS, **Persistent Win32 ThreadPool + `SRWLOCK` + Runtime CPUID AVX2/FMA `8×4` Tiled GEMM** on Windows, and **Persistent Pthread Pool + Runtime AVX2/FMA Tiled GEMM** on Linux, scaling dynamically up to 32 hardware workers.
  - `nedo_vertex_grad`: Parallelized across vertices (`N >= 2048`) via the same cross-platform worker dispatch.
- **Pure NumPy Fallback**: Identical mathematical formulas verified to `< 1e-6` relative finite-difference error and `< 1e-9` NN parity against the C99 kernel. Note that official Windows Blender builds bundle NumPy without BLAS, so `native_bridge.py` detects BLAS availability explicitly (`numpy_has_blas()`) and surfaces warnings when falling back.

## 5. Blender 4.2 LTS – 5.3+ Compatibility & Non-Blocking Async Execution

- Ships with both `blender_manifest.toml` (Blender 4.2+–5.3 Extension format) and `bl_info` (legacy Add-on format).
- **Substep-Level Async Worker**: Live Playback (`Play Live`) and Modal Baking (`Bake Timeline`) run main-thread `depsgraph`/BVH extraction, submit pure-NumPy/C99 solver substeps onto a single `ThreadPoolExecutor` worker (GIL released inside `ctypes` and NumPy), and poll every `0.016s` to apply mesh updates back on the main thread. A `load_pre` handler and `unregister()` hook drain in-flight work safely before scene teardown.
- Uses only stable bulk APIs: `mesh.vertices.foreach_get/set`, `mesh.calc_loop_triangles()`, `mathutils.bvhtree.BVHTree.FromPolygons`, `MESH_CACHE` (`.pc2`), `GeometryNodeDeleteGeometry` + `nedo_torn` attribute, `bpy.app.timers`, `bpy.app.handlers.frame_change_post`, and `bpy.app.handlers.load_pre`.
