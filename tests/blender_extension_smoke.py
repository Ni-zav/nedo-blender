"""Run inside Blender after installing and enabling the packaged extension."""
import importlib
import sys

import bpy
import numpy as np

extension = next(
    addon.module for addon in bpy.context.preferences.addons
    if addon.module.startswith("bl_ext.") and addon.module.endswith(".nedo_sim")
)
backend_module = importlib.import_module(f"{extension}.core.native_bridge")
assert backend_module.get_native_backend() is not None, backend_module.get_native_load_error()
assert not hasattr(bpy.types, "NEDO_OT_build_native")
assert bpy.ops.nedo.create_demo(demo_type="CLOTH_SPHERE") == {"FINISHED"}

session = importlib.import_module(f"{extension}.bridge").get_session()
scene = bpy.context.scene
scene.nedo_scene.substeps = 2
scene.nedo_scene.iterations = 3
session.initialize(scene)
entry = next(iter(session.entries.values()))
initial = entry.state.positions.copy()
session.step_frame(bpy.context)
positions = entry.state.positions
assert entry.solver.backend_name.startswith("Native "), entry.solver.backend_name
assert np.isfinite(positions).all()
assert np.max(np.abs(positions - initial)) > 0.0
print(f"Installed NeDO extension ran a native simulation on Python {sys.version.split()[0]}")
