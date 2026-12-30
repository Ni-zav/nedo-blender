"""Blender PropertyGroups and physically-tuned Material Presets for NeDO."""
from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


CLOTH_PRESETS = {
    "COTTON":  {"density": 0.20, "tri_ke": 12.0, "tri_ka": 24.0, "edge_ke": 0.0010, "friction": 0.60, "cloth_friction": 0.65},
    "COTTON_JERSEY": {"density": 0.165, "tri_ke": 11.0, "tri_ka": 22.0, "edge_ke": 0.00065, "friction": 0.58, "cloth_friction": 0.63},
    "COTTON_TWILL": {"density": 0.265, "tri_ke": 19.0, "tri_ka": 38.0, "edge_ke": 0.0019, "friction": 0.58, "cloth_friction": 0.63},
    "COTTON_FLEECE": {"density": 0.38, "tri_ke": 23.0, "tri_ka": 46.0, "edge_ke": 0.003, "friction": 0.58, "cloth_friction": 0.63},
    "SILK":    {"density": 0.10, "tri_ke": 8.0,  "tri_ka": 16.0, "edge_ke": 0.0001, "friction": 0.35, "cloth_friction": 0.30},
    "CHIFFON": {"density": 0.07, "tri_ke": 6.0,  "tri_ka": 12.0, "edge_ke": 0.00005, "friction": 0.30, "cloth_friction": 0.25},
    "DENIM":   {"density": 0.40, "tri_ke": 25.0, "tri_ka": 45.0, "edge_ke": 0.0040, "friction": 0.75, "cloth_friction": 0.80},
    "LEATHER": {"density": 0.65, "tri_ke": 45.0, "tri_ka": 80.0, "edge_ke": 0.0150, "friction": 0.65, "cloth_friction": 0.70},
    "CANVAS":  {"density": 0.50, "tri_ke": 35.0, "tri_ka": 60.0, "edge_ke": 0.0080, "friction": 0.70, "cloth_friction": 0.75},
}

SOFTBODY_PRESETS = {
    "RUBBER":   {"tet_density": 1000.0, "young_modulus": 100000.0, "poisson_ratio": 0.42, "friction": 0.65},
    "JELLY":    {"tet_density": 1050.0, "young_modulus": 18000.0,  "poisson_ratio": 0.45, "friction": 0.35},
    "FOAM":     {"tet_density": 180.0,  "young_modulus": 12000.0,  "poisson_ratio": 0.28, "friction": 0.70},
    "SILICONE": {"tet_density": 1150.0, "young_modulus": 250000.0, "poisson_ratio": 0.46, "friction": 0.60},
}

QUALITY_PRESETS = {
    "LIVE":     {"substeps": 4,  "iterations": 5},
    "BALANCED": {"substeps": 6,  "iterations": 8},
    "HIGH":     {"substeps": 10, "iterations": 15},
}


def _on_quality_preset_update(self, context):
    preset = QUALITY_PRESETS.get(self.quality_preset)
    if preset:
        self.substeps = preset["substeps"]
        self.iterations = preset["iterations"]


def _on_cloth_preset_update(self, context):
    preset = CLOTH_PRESETS.get(self.cloth_preset)
    if preset:
        for k, v in preset.items():
            setattr(self, k, v)


def _on_softbody_preset_update(self, context):
    preset = SOFTBODY_PRESETS.get(self.softbody_preset)
    if preset:
        for k, v in preset.items():
            setattr(self, k, v)


def _poll_mesh_object(self, obj):
    return obj is not None and obj.type == "MESH"


class NedoObjectProperties(bpy.types.PropertyGroup):
    role: EnumProperty(
        name="Role",
        description="How this mesh participates in NeDO neural physics",
        items=[
            ("NONE", "None", "Not simulated"),
            ("CLOTH", "Cloth", "Neural cloth garment / sheet"),
            ("SOFTBODY", "Soft Body", "Volumetric tetrahedral Neo-Hookean soft body"),
            ("COLLIDER", "Collider", "Rigid or animated collision body"),
        ],
        default="NONE",
    )

    cloth_preset: EnumProperty(
        name="Preset",
        description="One-click cloth material preset",
        items=[
            ("COTTON", "Cotton", "Everyday balanced cotton fabric"),
            ("SILK", "Silk", "Light, flowing, low-bending silk"),
            ("CHIFFON", "Chiffon", "Ultra-light airy fabric"),
            ("DENIM", "Denim", "Stiff, heavy denim fabric"),
            ("LEATHER", "Leather", "Thick, stiff leather"),
            ("CANVAS", "Canvas", "Heavy structured canvas"),
            ("CUSTOM", "Custom", "Manual material parameters"),
            ("COTTON_JERSEY", "Cotton jersey · 165 gsm", "Light T-shirt knit"),
            ("COTTON_TWILL", "Cotton twill · 265 gsm", "Structured shorts or trousers"),
            ("COTTON_FLEECE", "Cotton fleece · 380 gsm", "Heavy sweatshirt or hoodie"),
        ],
        default="COTTON",
        update=_on_cloth_preset_update,
    )

    softbody_preset: EnumProperty(
        name="Preset",
        description="One-click volumetric soft body material preset",
        items=[
            ("RUBBER", "Squishy Rubber", "Bouncy elastic rubber (NeDO squishy-ball default)"),
            ("JELLY", "Soft Jelly", "Wobbly low-stiffness gelatin"),
            ("FOAM", "Firm Foam", "Light compressible foam"),
            ("SILICONE", "Stiff Silicone", "Dense, firm silicone"),
            ("CUSTOM", "Custom", "Manual volumetric parameters"),
        ],
        default="RUBBER",
        update=_on_softbody_preset_update,
    )

    pin_group: StringProperty(
        name="Pin Group",
        description="Optional Vertex Group whose vertices (weight >= 0.5) are pinned",
        default="",
    )
    pin_target_object: PointerProperty(
        name="Pin Target",
        description="Optional animated or armature-deformed mesh driving pinned vertices",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
    )
    pin_mode: EnumProperty(
        name="Pin Mode",
        description="How Pin Group / Pin Target vertices are constrained",
        items=[
            ("HARD", "Hard Pin", "Prescribe pinned vertices rigidly"),
            ("ATTACH", "Soft Attach", "Pull pinned vertices via attachment springs"),
        ],
        default="HARD",
    )
    attachment_stiffness: FloatProperty(
        name="Attach Stiffness",
        description="Spring stiffness when Pin Mode is Soft Attach",
        default=500.0, min=1.0, max=50000.0,
    )

    # --- Advanced: Cloth Material ---
    density: FloatProperty(name="Density (kg/m²)", default=0.20, min=0.005, max=10.0, precision=3)
    fabric_gsm: FloatProperty(
        name="Weight (gsm)", description="Fabric mass in grams per square metre. Adjusts density only",
        min=5, max=10000, precision=1, options={'SKIP_SAVE'},
        get=lambda self: self.density * 1000.0,
        set=lambda self, value: setattr(self, "density", value / 1000.0),
    )
    tri_ke: FloatProperty(name="Stretch Stiffness", default=12.0, min=0.01, max=5000.0)
    tri_ka: FloatProperty(name="Area Stiffness", default=24.0, min=0.01, max=5000.0)
    edge_ke: FloatProperty(name="Bending Stiffness", default=0.001, min=0.0, max=10.0, precision=5)
    preserve_rest_angles: BoolProperty(
        name="Preserve Rest Shape",
        description="Preserve initial non-flat dihedral bend angles instead of flattening to zero",
        default=False,
    )
    friction: FloatProperty(name="Body Friction", default=0.6, min=0.0, max=2.0)
    cloth_friction: FloatProperty(name="Self Friction", default=0.65, min=0.0, max=2.0)

    # --- Advanced: Vertex Group Weight Maps ---
    stiffness_group: StringProperty(
        name="Stiffness Map",
        description="Optional Vertex Group scaling stretch / tetrahedral stiffness",
        default="",
    )
    density_group: StringProperty(
        name="Density Map",
        description="Optional Vertex Group scaling mass density",
        default="",
    )
    bending_group: StringProperty(
        name="Bending Map",
        description="Optional Vertex Group scaling cloth bending stiffness",
        default="",
    )
    weight_min_scale: FloatProperty(
        name="Map Min Scale",
        description="Multiplier applied where Vertex Group weight is 0.0",
        default=0.10, min=0.01, max=1.0,
    )

    # --- Advanced: Soft Body Material ---
    tet_resolution: IntProperty(
        name="Tet Cage Resolution",
        description="Voxel resolution for automatic tetrahedral cage (higher = more detail, slower)",
        default=5, min=2, max=12,
    )
    tet_density: FloatProperty(name="Density (kg/m³)", default=1000.0, min=10.0, max=20000.0)
    young_modulus: FloatProperty(name="Young's Modulus (Pa)", default=100000.0, min=100.0, max=1e7)
    poisson_ratio: FloatProperty(name="Poisson Ratio", default=0.42, min=0.0, max=0.49)

    # --- Advanced: Stitching, Plasticity, Tearing ---
    stitch_stiffness: FloatProperty(
        name="Stitch Stiffness",
        description="Stiffness of loose sewing edges in the cloth mesh",
        default=10.0, min=0.0, max=5000.0,
    )
    enable_plasticity: BoolProperty(
        name="Enable Plasticity",
        description="Allow permanent plastic deformation beyond yield strain",
        default=False,
    )
    plastic_yield: FloatProperty(name="Yield Strain", default=0.15, min=0.01, max=2.0)
    plastic_rate: FloatProperty(name="Plastic Flow Rate", default=0.10, min=0.01, max=0.5)

    enable_tearing: BoolProperty(
        name="Enable Tearing / Fracture",
        description="Deactivate over-stretched cloth triangles beyond threshold",
        default=False,
    )
    tear_threshold: FloatProperty(name="Tear Stretch Ratio", default=2.2, min=1.1, max=10.0)


class NedoSceneProperties(bpy.types.PropertyGroup):
    # --- Easy Mode Quality Preset ---
    quality_preset: EnumProperty(
        name="Quality",
        description="Balance viewport speed vs NeDO solver convergence (substeps & iterations)",
        items=[
            ("LIVE", "Fast (Live)", "4 substeps × 5 iters — real-time viewport interaction"),
            ("BALANCED", "Balanced", "6 substeps × 8 iters — crisp folds & stable contact"),
            ("HIGH", "High (Paper)", "10 substeps (dt≈1/300) × 15 iters — NeDO paper accuracy for final bakes"),
            ("CUSTOM", "Custom", "Manual substeps and iterations in Advanced"),
        ],
        default="LIVE",
        update=_on_quality_preset_update,
    )

    # --- UI Disclosure Toggles (Advanced hidden by default!) ---
    show_advanced: BoolProperty(
        name="Advanced",
        description="Show full physics, DAT collision, plasticity, and neural solver controls",
        default=False,
    )
    adv_material: BoolProperty(name="Material & Elasticity", default=True)
    adv_physics: BoolProperty(name="Physics & Wind", default=False)
    adv_collision: BoolProperty(name="Collision & DAT", default=False)
    adv_plasticity: BoolProperty(name="Stitching, Plasticity & Tearing", default=False)
    adv_solver: BoolProperty(name="Neural Solver & Engine", default=False)
    adv_diagnostics: BoolProperty(name="Diagnostics", default=True)

    # --- Timeline & Bake ---
    sync_timeline: BoolProperty(
        name="Sync with Timeline",
        description="Simulate unbaked objects on timeline seeks. Rewind and replay from rest when seeking backward",
        default=False,
    )
    bake_start: IntProperty(name="Start Frame", default=1, min=0)
    bake_end: IntProperty(name="End Frame", default=120, min=1)
    bake_mode: EnumProperty(
        name="Bake Mode",
        description="Store baked animation as a compact .pc2 Point Cache or Blender Shape Keys",
        items=[
            ("POINT_CACHE", "Point Cache (.pc2)", "Fast .pc2 cache + non-destructive Mesh Cache modifier"),
            ("SHAPE_KEYS", "Shape Keys", "Classic per-frame Blender Shape Keys"),
        ],
        default="POINT_CACHE",
    )
    cache_dir: StringProperty(
        name="Cache Folder",
        description="Folder for .pc2 cache files (leave blank to auto-place next to .blend or temp)",
        subtype="DIR_PATH",
        default="",
    )

    # --- Advanced: Physics ---
    substeps: IntProperty(
        name="Substeps / Frame",
        description="Substeps per Blender frame (higher = smaller dt, more accurate)",
        default=4, min=1, max=30,
    )
    gravity: FloatProperty(name="Gravity (m/s²)", default=9.81, min=0.0, max=50.0)
    damping_rate: FloatProperty(name="Air Damping", default=0.5, min=0.0, max=20.0)
    wind_strength: FloatProperty(name="Wind Strength", default=0.0, min=0.0, max=50.0)
    wind_dir: FloatVectorProperty(
        name="Wind Direction",
        subtype="DIRECTION",
        default=(1.0, 0.0, 0.0),
        size=3,
    )

    # --- Advanced: Collision & DAT ---
    body_contact_radius: FloatProperty(name="Body Contact Thickness", default=0.004, min=0.0005, max=0.1, precision=4)
    body_contact_stiffness: FloatProperty(name="Body Contact Stiffness", default=2000.0, min=0.0, max=50000.0)
    enable_self_collision: BoolProperty(name="Self-Collision", default=False)
    cloth_contact_radius: FloatProperty(name="Self Contact Thickness", default=0.002, min=0.0005, max=0.05, precision=4)
    cloth_contact_stiffness: FloatProperty(name="Self Contact Stiffness", default=1000.0, min=0.0, max=50000.0)
    friction_eps: FloatProperty(name="Friction Smoothing", default=0.01, min=0.0001, max=0.5, precision=4)
    enable_dat: BoolProperty(
        name="Penetration-Free DAT",
        description="Enable Divide-and-Truncate (DAT) step truncation for zero self-intersections",
        default=True,
    )
    enable_joint_body_dat: BoolProperty(
        name="Joint Body DAT",
        description="Prevent cloth faces and edges from crossing collider surfaces when Penetration-Free DAT is enabled",
        default=True,
    )
    query_radius: FloatProperty(name="Broad-Phase Radius", default=0.012, min=0.002, max=0.2, precision=4)
    dat_gamma: FloatProperty(name="DAT Gamma", default=0.85, min=0.1, max=0.99)
    filter_rings: IntProperty(name="Topology Filter Rings", default=2, min=0, max=4)
    reuse_contacts: BoolProperty(name="Reuse Contacts", default=True)

    # --- Advanced: Neural Solver & Backend ---
    iterations: IntProperty(
        name="Solver Iterations",
        description="NeDO neural optimizer iterations per substep (5=fast cloth, 15=high precision)",
        default=6, min=1, max=60,
    )
    initialization: EnumProperty(
        name="Initialization",
        items=[
            ("adaptive", "Adaptive", "Adaptive inertial + clamped gravity (NeDO default)"),
            ("inertial", "Inertial", "Pure inertial prediction"),
            ("gravity", "Gravity", "Inertial + full gravity step"),
        ],
        default="adaptive",
    )
    gradient_clip: FloatProperty(
        name="Gradient Clip",
        description=(
            "Limit each vertex gradient to this multiple of the unpinned, nonzero median gradient before the "
            "neural optimizer (0 = off; uses the whole object under Global scope or each disconnected island "
            "under Per-Component scope, so changing Scale Scope can alter the clip threshold). Try 300 when a "
            "fast collider leaves cloth over-stretched"
        ),
        default=0.0, min=0.0, soft_max=1000.0,
    )
    scale_scope: EnumProperty(
        name="Scale Scope",
        description="Share optimizer step scale across the whole mesh or decouple disconnected mesh islands",
        items=[
            ("global", "Global", "Share one normalization and step-size controller across the entire mesh"),
            ("component", "Per-Component", "Normalize and scale each disconnected mesh island independently"),
        ],
        default="global",
    )
    backend: EnumProperty(
        name="Compute Backend",
        items=[
            ("AUTO", "Auto", "Try GPU inference for large meshes, CPU for smaller ones"),
            ("NUMPY", "Pure NumPy", "Force pure-Python/NumPy backend"),
            ("CPU", "CPU", "Use native CPU kernels when available"),
            ("METAL", "Metal · Apple GPU", "Use the macOS arm64 wheel for neural inference"),
            ("CUDA", "CUDA · NVIDIA GPU", "Requires CUDA-enabled PyTorch in Blender Python"),
        ],
        default="AUTO",
    )
    checkpoint: EnumProperty(
        name="Bundled Model",
        items=[
            ("2026-12-05", "Dec 5 · Original", "Upstream example model"),
            ("2026-12-08", "Dec 8 · Updated", "Newer upstream checkpoint, results may differ"),
            ("2026-12-28", "Dec 28 · Latest", "Latest upstream checkpoint trained with 1-ring collision filter"),
        ],
        default="2026-12-05",
    )
    weights_path: StringProperty(
        name="Custom Weights (.npz)",
        description="Leave blank to use the selected bundled model. Convert .pt offline via scripts/convert_weights.py",
        subtype="FILE_PATH",
        default="",
    )


CLASSES = (
    NedoObjectProperties,
    NedoSceneProperties,
)
