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

`nedo_sim/core/weights.py` exclusively loads non-executable `.npz` archives (`allow_pickle=False`) with strict schema/shape/finiteness validation and SHA-256 verification of the bundled weights (`nedo_sim/weights/nedo_2026_12_05.npz`). Upstream PyTorch `.pt` checkpoints are converted offline via the fail-closed converter `scripts/convert_weights.py` (no PyTorch dependency).

## 4. Cross-Platform Compute Backends (Native C99 + Multi-Core / Pure NumPy)

- **Native C99 Kernel (`nedo_sim/core/native/nedo_core.c`)**:
  - `nedo_cloth_elasticity_grad_ex`: Tight C99 loop for 2D Neo-Hookean stretching + dihedral bending supporting per-face stiffness scales and non-zero rest angles.
  - `nedo_tet_elasticity_grad_ex`: Tight C99 loop for 3D Stable Neo-Hookean tetrahedral elasticity with per-tet stiffness scales.
  - `nedo_network_forward_dn`: Arbitrary-depth graph neural forward pass using **Apple Accelerate `cblas_sgemm` + vForce SIMD + GCD** on macOS, **Win32 ThreadPool + `SRWLOCK` + Cache-Blocked `4×64×64` Tiled GEMM** on Windows, and **Persistent Pthread Pool + Tiled GEMM** on Linux.
- **Pure NumPy Fallback**: Identical mathematical formulas verified to `< 1e-6` relative finite-difference error and `< 1e-9` NN parity against the C99 kernel.

## 5. Blender 4.2 LTS – 5.2+ LTS Compatibility

- Ships with both `blender_manifest.toml` (Blender 4.2+/5.2 Extension format) and `bl_info` (legacy Add-on format).
- Uses only stable bulk APIs: `mesh.vertices.foreach_get/set`, `mesh.calc_loop_triangles()`, `mathutils.bvhtree.BVHTree.FromPolygons`, `MESH_CACHE` (`.pc2`), `GeometryNodeDeleteGeometry` + `nedo_torn` attribute, `bpy.app.timers`, and `bpy.app.handlers.frame_change_post`.
