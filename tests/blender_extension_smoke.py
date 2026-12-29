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

# Change model and device without restarting the session. Exercise the same
# installed extension from Blender's background simulation worker.
import time

old_network = entry.solver.network
scene.nedo_scene.checkpoint = "2026-12-08"
scene.nedo_scene.backend = "METAL" if sys.platform == "darwin" else "CPU"
assert session.begin_frame_async(bpy.context)
deadline = time.monotonic() + 60
while True:
    status, _ = session.poll_frame_async(bpy.context)
    if status == "FRAME_DONE":
        break
    assert status in ("RUNNING", "SUBSTEP_DONE") and time.monotonic() < deadline
    time.sleep(0.002)
assert entry.solver.network is not old_network
assert np.isfinite(entry.state.positions).all()
print("Async device:", session.last_backend, entry.solver.device_warning)
if sys.platform == "darwin":
    assert session.last_backend.startswith("Metal"), entry.solver.device_warning
scene.nedo_scene.backend = "NUMPY"
session.step_frame(bpy.context)
assert session.last_backend.startswith("NumPy")
assert np.isfinite(entry.state.positions).all()
scene.nedo_scene.backend = "CPU"
scene.nedo_scene.checkpoint = "2026-12-28"
session.step_frame(bpy.context)
assert session.last_backend.startswith("Native ")
assert np.isfinite(entry.state.positions).all()
session.shutdown_executor()
