"""Run the bake, preview, and scene regressions inside Blender."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nedo_sim
from nedo_sim.bridge import get_session
from nedo_sim.bridge.point_cache import read_pc2


def cloth(name, height=0):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
    obj = bpy.context.object
    obj.name = name
    for vertex in obj.data.vertices:
        vertex.co.z += height
    obj.nedo_obj.role = "CLOTH"
    return obj


def coordinates(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([v.co[:] for v in evaluated.data.vertices])


def check_bakes(scene, directory):
    session = get_session()
    scene.nedo_scene.cache_dir = directory
    first = cloth("Panel A")
    second = cloth("Panel_A", 2)
    session.bake_to_point_cache(bpy.context, 1, 2)
    for obj, height in ((first, 0), (second, 2)):
        path = obj.modifiers["NeDO_Cache"].filepath
        assert np.all(read_pc2(path)[1][0, :, 2] == height)

    session.bake_to_shape_keys(bpy.context, 1, 3)
    scene.frame_set(3)
    previous = coordinates(first)
    assert previous[:, 2].min() < 0
    previous_keys = list(first.data.shape_keys.key_blocks.keys())
    step = session.step_bake_frame

    def fail_after_one(context, bake, frame):
        if frame == 2:
            raise RuntimeError("Injected bake failure")
        step(context, bake, frame)

    with patch.object(session, "step_bake_frame", side_effect=fail_after_one):
        np.testing.assert_raises_regex(
            RuntimeError, "Injected bake failure", session.bake_to_shape_keys, bpy.context, 1, 2
        )
    assert list(first.data.shape_keys.key_blocks.keys()) == previous_keys
    np.testing.assert_array_equal(coordinates(first), previous)
    session.bake_to_shape_keys(bpy.context, 1, 3)
    np.testing.assert_array_equal(coordinates(first), previous)


def check_preview_and_scenes(scene):
    session = get_session()
    bpy.ops.nedo.clear_bake()
    obj = scene.objects["Panel A"]
    key = obj.shape_key_add(name="User shape", from_mix=False)
    key.data[0].co.z += 0.25
    key.value = 0.5
    before = coordinates(obj)
    assert bpy.ops.nedo.step_once() == {"FINISHED"}
    base = np.array([v.co[:] for v in obj.data.vertices])
    assert base[:, 2].min() < 0
    np.testing.assert_allclose(coordinates(obj), base, atol=1e-6)
    bpy.ops.nedo.reset_sim()
    np.testing.assert_allclose(coordinates(obj), before, atol=1e-6)

    assert session.begin_frame_async(bpy.context)
    other_scene = bpy.data.scenes.new("Second scene")
    bpy.context.window.scene = other_scene
    other_scene.nedo_scene.backend = "NUMPY"
    assert session.has_active_scene(scene)
    assert not session.has_active_scene(other_scene)
    other = cloth("Second cloth")
    assert session.poll_frame_async(bpy.context)[0] == "IDLE"
    assert bpy.ops.nedo.step_once() == {"FINISHED"}
    assert set(session.entries) == {other.name}
    assert coordinates(other)[:, 2].min() < 0


if __name__ == "__main__":
    nedo_sim.register()
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        with tempfile.TemporaryDirectory() as directory:
            check_bakes(scene, directory)
            check_preview_and_scenes(scene)
        print("Bake replacement, cache paths, shape preview, and scene switching passed")
    finally:
        nedo_sim.unregister()
