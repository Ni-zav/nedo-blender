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

## 3. Zero-Dependency Weight Loader

`nedo_sim/core/weights.py` reads both:
- Bundled compressed NumPy archives (`nedo_sim/weights/nedo_2026_12_05.npz`, ~400 KB)
- Official PyTorch `.pt` zip checkpoints directly via a custom `pickle.Unpickler` + raw storage buffer reader — **zero PyTorch dependency**.

## 4. Dual Compute Backend (Native C99 + Accelerate BLAS / Pure NumPy)

- **Native C99 Kernel (`nedo_sim/core/native/nedo_core.c`)**:
  - `nedo_cloth_elasticity_grad`: Tight C99 loop for 2D Neo-Hookean stretching + dihedral bending (`0.11 ms` for 2,048 triangles on Apple M4).
  - `nedo_tet_elasticity_grad`: Tight C99 loop for 3D Stable Neo-Hookean tetrahedral elasticity.
  - `nedo_network_forward_d1`: Full 113K-parameter forward pass using Apple **Accelerate `cblas_sgemm`** (AMX) + **vForce SIMD (`vvexpf`, `vvtanhf`)** + persistent scratch buffer (`~1.0 ms` per iteration for 1,089 vertices).
- **Pure NumPy Fallback**: Identical mathematical formulas verified to `< 1e-6` relative finite-difference error and `< 1e-9` NN parity against the C99 kernel.

## 5. Blender 4.2 LTS – 5.2+ LTS Compatibility

- Ships with both `blender_manifest.toml` (Blender 4.2+/5.2 Extension format) and `bl_info` (legacy Add-on format).
- Uses only stable bulk APIs: `mesh.vertices.foreach_get/set`, `mesh.calc_loop_triangles()`, `mathutils.bvhtree.BVHTree.FromPolygons`, `bpy.app.timers`, and `bpy.app.handlers.frame_change_post`.
