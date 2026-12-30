# NeDO Neural Physics — User Guide

For a step-by-step project, follow [Simulate clothing on an animated character](GARMENTS.md) from the fitting pose through the final render.

## Easy Mode (Default Panel)

Everything you need for 90% of simulations is right at the top of the **NeDO** sidebar (`N` key in 3D Viewport):

1. **Selected Object Roles**:
   - **Cloth**: Simulates any quad or triangle mesh as a flexible fabric/garment. With Penetration-Free DAT and either Self-Collision or Joint Body DAT enabled, evaluated quads use the solver's rest diagonals during preview and after baking. The editable mesh retains its quad faces.
   - **Soft Body**: Automatically wraps any mesh in a volumetric tetrahedral cage with barycentric skinning and simulates 3D Stable Neo-Hookean elasticity.
   - **Collider**: Marks any static, keyframed, or armature-deformed mesh as a collision surface with friction.
   - **`×` (Remove)**: Removes the object from NeDO simulation.
2. **Material Presets**:
   - *Cloth*: **Cotton**, **Cotton jersey** (165 gsm), **Cotton twill** (265 gsm), **Cotton fleece** (380 gsm), **Silk**, **Chiffon**, **Denim**, **Leather**, **Canvas**, or **Custom**.
   - *Soft Body*: **Squishy Rubber**, **Soft Jelly**, **Firm Foam**, **Stiff Silicone**, or **Custom**.
3. **Pin Group**:
   - Select any Blender **Vertex Group** to pin vertices with weight `>= 0.5`. Moving or keyframing the object moves pinned vertices live.
4. **Simulate**:
   - **Play Live**: Non-blocking, real-time interactive simulation right in the viewport (runs solver substeps in a background worker thread so the UI stays responsive). You can move colliders or pinned cloth while it runs!
   - **Step 1 Frame (`▶|`)**: Advance one frame at a time.
   - **Reset (`↺`)**: Stop live playback and restore all meshes to their rest positions. A `.blend` saved during a preview includes the rest positions so you can reset after reopening.
     If you edit the mesh coordinates after pausing, the edited mesh becomes the rest pose when NeDO rebuilds the simulation.
   - **Bake Timeline**: Starts from rest and simulates `Start..End` asynchronously with interactive progress feedback (`ESC` to cancel immediately). It writes either a compact **Point Cache (`.pc2`)** with a non-destructive `NeDO_Cache` modifier (`MESH_CACHE`) or classic animated **Shape Keys** (`NeDO_F0001`, ...). Both modes preserve cloth tears with a Geometry Nodes modifier saved in the `.blend` file. **Clear Bake** also removes the baked tear mask.
   - Baking gives each simulated object its own mesh data if it shares a mesh with another object. Discarding bake output restores the original mesh links.
   - Press Esc to stop a bake. If the bake has recorded frames, NeDO keeps those frames and their separate meshes.
   - Preview also gives simulated objects their own mesh data when needed. Reset restores their coordinates and keeps the separate meshes.
   - **Weight (gsm)** sets surface mass. A mesh with a Solidify modifier also exposes **Visual thickness**. For two or more cloth objects, enable **Collide cloth layers** to include cloth-to-cloth contact. The physical contact distances are under Advanced.
   - **Demo Buttons**: One-click **Cloth**, **2-Layer**, and **Soft Body** test scenes.

---

## Advanced Section (Collapsed by Default)

Click **`▸ Advanced`** to unlock full solver control:

### 1. Material & Elasticity
- **Cloth**: `Density (kg/m²)`, `Stretch Stiffness (tri_ke)`, `Area Stiffness (tri_ka)`, `Bending Stiffness (edge_ke)`, `Preserve Rest Shape` (keeps non-flat rest dihedral angles), `Body Friction`, `Self Friction`.
- **Soft Body**: `Tet Cage Resolution` (2–12; 4–6 is fast and smooth), `Density (kg/m³)`, `Young's Modulus (Pa)`, `Poisson Ratio` (0.0–0.49).
- **Pin Target & Soft Attach**: Bind pinned vertices to an external animated/armature-deformed mesh (`Pin Target`) and choose between `Hard Pin` or spring-based `Soft Attach` (`Attach Stiffness`).
- **Vertex Group Maps**: Paint `Stiffness Map`, `Density Map`, and `Bending Map` Vertex Groups to vary stiffness, mass, or bending rigidity smoothly across a garment or soft body.

### 2. Physics & Wind
- **Sync with Timeline**: Simulates unbaked objects as the timeline moves. Forward jumps simulate each skipped frame. Backward seeks replay from rest at the scene start through the requested frame. Bake Timeline controls its own stepping in both bake modes.
- **Substeps / Frame**: Higher substeps reduce `dt` for stiffer materials or fast motion (4 is a great default).
- **Gravity (m/s²)** & **Air Damping**: Standard gravity and exponential velocity damping.
- **Wind Strength & Direction**: Aerodynamic wind pressure projected onto cloth face normals.

### 3. Collision & DAT (Penetration-Free Contact)
- **Body Contact Thickness & Stiffness**: Distance margin and penalty stiffness against Collider meshes.
- **Self-Collision**: Enables spatial-hash Vertex-Triangle (VT) and Edge-Edge (EE) collision across Cloth↔Cloth, SoftBody↔SoftBody, and Cloth↔SoftBody meshes while preserving each object's own material settings.
- **Penetration-Free DAT**: Enables Divide-and-Truncate (DAT) step truncation to prevent layers from passing through each other.
- **Joint Body DAT**: Enabled by default. With Penetration-Free DAT, it checks cloth faces and edges against colliders for both single garments and coupled cloth layers, including translating colliders. Mixed cloth and soft body groups use point contacts against colliders. Dense colliders can take longer to solve.
- **Broad-Phase Radius / DAT Gamma / Filter Rings / Reuse Contacts**: Fine-tune contact query radius, truncation safety factor (`0.85`), topological k-ring exclusion (`2`), and snapshot reuse.
- **Cache Folder**: Optional output directory when `Bake Mode` is `Point Cache (.pc2)`.

### 4. Stitching, Plasticity & Tearing
- **Stitch Stiffness**: Any **loose edges** (edges not belonging to a face, just like Blender's Cloth Sewing) automatically act as NeDO sewing/stitching springs with stitch-aware contact exclusion!
- **Enable Plasticity**: Permanently yields rest shapes (`dm_inv_runtime` for both Soft Body and Cloth stretch, plus dihedral `rest_angles_runtime` creases for Cloth) beyond `Yield Strain`, controlled by `Plastic Flow Rate`.
- **Enable Tearing / Fracture**: Deactivates cloth triangles whose edge stretch exceeds `Tear Stretch Ratio` and hides torn faces visually via a `nedo_torn` face attribute + `NeDO_TearMask` Geometry Nodes modifier.

### 5. Neural Solver & Engine
- **Solver Iterations**: Number of NeDO neural iterations per substep (`5–8` for fast cloth, `10–20` for stiff/volumetric precision).
- **Initialization**: `Adaptive` (NeDO default), `Inertial`, or `Gravity`.
- **Scale Scope**: `Global` (default) shares one gradient normalization and 3-channel step-size controller across the entire mesh. `Per-Component` normalizes and scales each disconnected mesh island independently so high forces on one island do not shrink or inflate updates on unrelated islands within the same object (supported on NumPy, Native C99, Metal, and CUDA).
- **Gradient Clip**: Limits each vertex gradient to this multiple of the unpinned, nonzero median gradient before the neural optimizer (`0` turns it off). Under **Global** scope it uses the whole object's median; under **Per-Component** scope it uses each disconnected island's own unpinned, nonzero gradient median, so changing **Scale Scope** can change the clipping threshold even when **Gradient Clip** stays fixed. Try `300` when a fast collider leaves cloth over-stretched; it acts in most iterations on a draped garment, so compare the result with the clip off.
- **Auto** keeps meshes below 8,192 vertices on native CPU when available. Larger meshes get a one-time comparison of native CPU and GPU inference after warmup. The first step can take longer. Auto checks prediction agreement, chooses the lower median time and switches back to CPU after eight consecutive GPU predictions slower than the CPU baseline. Timings depend on power mode, concurrent workloads and mesh topology.
- **Metal** runs FP32 neural inference on Apple Silicon using the macOS extension wheel. All bundled checkpoints work. Custom networks need width 96 and depth 1.
- **CUDA** uses an optional CUDA-enabled PyTorch installation visible to Blender’s Python interpreter on an NVIDIA system. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with the interpreter and driver. Check `import torch; print(torch.cuda.is_available())` in Blender’s Python console. Changing Cycles render devices has no effect on NeDO.
- **CPU** uses the native accelerator with a NumPy fallback. **Pure NumPy** disables native and GPU execution. Choose a fixed device for repeatable bakes. Floating-point differences can accumulate across simulation steps.
- The GPU handles the neural encoder, graph aggregation and direction prediction. Physics, contacts and the scale controller run on CPU. A failed GPU prediction is retried on CPU with unchanged history. The solver panel shows the fallback reason. Change the selection or reset to retry.
- **Bundled Model** selects December 5 (default, used in upstream examples), December 8, or December 28 (latest upstream checkpoint trained with a 1-ring collision filter). A custom path overrides this menu. Changes apply at the next simulated frame. Reset and rebake to apply them from the start.
- **Custom Weights (`.npz`)**: Load non-executable `.npz` weight files verified with `allow_pickle=False`. Convert upstream `.pt` checkpoints offline via `python3 scripts/convert_weights.py`.

### 6. Live Diagnostics
Displays the active compute engine (`Native C99 ...` or `NumPy (No BLAS — Slow)` warning if the native accelerator wheel is unavailable), session readiness, per-frame milliseconds, effective FPS, vertex/triangle/tet counts, and maximum edge stretch ratio.
