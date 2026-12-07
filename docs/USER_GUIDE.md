# NeDO Neural Physics — User Guide

## Easy Mode (Default Panel)

Everything you need for 90% of simulations is right at the top of the **NeDO** sidebar (`N` key in 3D Viewport):

1. **Selected Object Roles**:
   - **Cloth**: Simulates any quad or triangle mesh as a flexible fabric/garment. Your original quad topology is preserved (triangulation happens virtually).
   - **Soft Body**: Automatically wraps any mesh in a volumetric tetrahedral cage with barycentric skinning and simulates 3D Stable Neo-Hookean elasticity.
   - **Collider**: Marks any static, keyframed, or armature-deformed mesh as a collision surface with friction.
   - **`×` (Remove)**: Removes the object from NeDO simulation.
2. **Material Presets**:
   - *Cloth*: **Cotton**, **Silk**, **Chiffon**, **Denim**, **Leather**, **Canvas**, or **Custom**.
   - *Soft Body*: **Squishy Rubber**, **Soft Jelly**, **Firm Foam**, **Stiff Silicone**, or **Custom**.
3. **Pin Group**:
   - Select any Blender **Vertex Group** to pin vertices with weight `>= 0.5`. Moving or keyframing the object moves pinned vertices live.
4. **Simulate**:
   - **Play Live**: Real-time interactive simulation right in the viewport. You can move colliders or pinned cloth while it runs!
   - **Step 1 Frame (`▶|`)**: Advance one frame at a time.
   - **Reset (`↺`)**: Stop live playback and restore all meshes to their rest positions.
   - **Bake Timeline**: Simulates `Start..End` and writes clean animated **Shape Keys** (`NeDO_F0001`, ...) so timeline scrubbing runs at 120 FPS and renders seamlessly in Cycles/Eevee.
   - **Demo Buttons**: One-click **Cloth**, **2-Layer**, and **Soft Body** test scenes.

---

## Advanced Section (Collapsed by Default)

Click **`▸ Advanced`** to unlock full solver control:

### 1. Material & Elasticity
- **Cloth**: `Density (kg/m²)`, `Stretch Stiffness (tri_ke)`, `Area Stiffness (tri_ka)`, `Bending Stiffness (edge_ke)`, `Body Friction`, `Self Friction`.
- **Soft Body**: `Tet Cage Resolution` (2–12; 4–6 is fast and smooth), `Density (kg/m³)`, `Young's Modulus (Pa)`, `Poisson Ratio` (0.0–0.49).

### 2. Physics & Wind
- **Sync with Timeline**: Steps NeDO automatically when scrubbing/playing Blender's timeline (resets on `frame_start`).
- **Substeps / Frame**: Higher substeps reduce `dt` for stiffer materials or fast motion (4 is a great default).
- **Gravity (m/s²)** & **Air Damping**: Standard gravity and exponential velocity damping.
- **Wind Strength & Direction**: Aerodynamic wind pressure projected onto cloth face normals.

### 3. Collision & DAT (Penetration-Free Contact)
- **Body Contact Thickness & Stiffness**: Distance margin and penalty stiffness against Collider meshes.
- **Self-Collision**: Enables spatial-hash Vertex-Triangle (VT) and Edge-Edge (EE) self-collision.
- **Penetration-Free DAT**: Enables Divide-and-Truncate (DAT) step truncation to prevent cloth layers from passing through each other.
- **Broad-Phase Radius / DAT Gamma / Filter Rings / Reuse Contacts**: Fine-tune contact query radius, truncation safety factor (`0.85`), topological k-ring exclusion (`2`), and snapshot reuse.

### 4. Stitching, Plasticity & Tearing
- **Stitch Stiffness**: Any **loose edges** (edges not belonging to a face, just like Blender's Cloth Sewing) automatically act as NeDO sewing/stitching springs!
- **Enable Plasticity**: Permanently blends the rest shape (`Dm⁻¹`) when deformation strain exceeds `Yield Strain`, controlled by `Plastic Flow Rate`.
- **Enable Tearing / Fracture**: Deactivates cloth triangles whose edge stretch exceeds `Tear Stretch Ratio`.

### 5. Neural Solver & Engine
- **Solver Iterations**: Number of NeDO neural iterations per substep (`5–8` for fast cloth, `10–20` for stiff/volumetric precision).
- **Initialization**: `Adaptive` (NeDO default), `Inertial`, or `Gravity`.
- **Compute Backend**: `Auto (Native C99 + BLAS)` or `Pure NumPy`.
- **Custom Weights (`.npz` / `.pt`)**: Drop in any future official or custom-trained NeDO PyTorch `.pt` checkpoint directly — no PyTorch installation needed!
- **Compile Native Accelerator**: One-click local compilation of `nedo_core.c` if running on a new OS/architecture.

### 6. Live Diagnostics
Displays active compute backend, per-frame milliseconds, effective FPS, vertex/triangle/tet counts, and maximum edge stretch ratio.
