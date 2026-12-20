"""Run the bake, preview, and scene regressions inside Blender."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nedo_sim
from nedo_sim.bridge import get_session
from nedo_sim.bridge.point_cache import read_pc2
from nedo_sim.operators import NEDO_OT_bake_timeline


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


def cancel_bake(mode, frames):
    session = get_session()
    bake = session.begin_bake(bpy.context, 1, 4, mode=mode)
    for frame in range(1, frames + 1):
        session.step_bake_frame(bpy.context, bake, frame)
    op = SimpleNamespace(_bake_ctx=bake, _cleanup_modal=lambda ctx: None, report=lambda *args: None)
    event = SimpleNamespace(type="ESC", value="PRESS")
    assert NEDO_OT_bake_timeline.modal(op, bpy.context, event) == {"CANCELLED"}
    assert not session.is_baking


def check_custom_keys():
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    obj.shape_key_add(name="Basis")
    for name in ("NeDO_Frown", "NeDO_F0001"):
        key = obj.shape_key_add(name=name)
        key.data[0].co.z = 0.25
        key.value = 1.0
        key.keyframe_insert("value", frame=1)
    session = get_session()
    assert not session._is_baked(obj)
    assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
    obj.nedo_obj.role = "CLOTH"
    assert session.initialize(bpy.context.scene, unbaked_only=True)
    assert obj.name in session.entries
    bake = session.begin_bake(bpy.context, 1, 1, mode="SHAPE_KEYS")
    assert obj.data.shape_keys.key_blocks["NeDO_F0001"].mute
    session.finish_bake(bpy.context, bake, keep_output=False)
    assert not obj.data.shape_keys.key_blocks["NeDO_F0001"].mute
    session.bake_to_shape_keys(bpy.context, 1, 3)
    assert session._is_baked(obj)
    assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
    keys = obj.data.shape_keys.key_blocks
    assert keys.keys() == ["Basis", "NeDO_Frown", "NeDO_F0001"]
    assert keys["NeDO_Frown"].data[0].co.z == 0.25
    assert sum(len(curves) for curves in session._shape_curves(obj)) == 2
    # Legacy bakes used ungrouped curves with complementary frame pulses.
    for frame in (3, 4):
        key = obj.shape_key_add(name=f"NeDO_F{frame:04d}")
        for sample in (3, 4):
            key.value = float(sample == frame)
            key.keyframe_insert("value", frame=sample)
    assert session.clear_baked_shape_keys(obj) == 2
    assert keys.keys() == ["Basis", "NeDO_Frown", "NeDO_F0001"]
    bpy.data.objects.remove(obj, do_unlink=True)


def check_action_ownership():
    session = get_session()
    obj = cloth("Action owner")
    session.bake_to_shape_keys(bpy.context, -2, -1)
    assert session._is_baked(obj), "Negative frames escaped detection"
    shared = obj.data.copy()
    session.bake_to_shape_keys(bpy.context, -2, -1)
    assert shared.shape_keys.animation_data.action != obj.data.shape_keys.animation_data.action
    assert len(list(session._baked_shape_keys(SimpleNamespace(data=shared)))) == 2
    bpy.data.meshes.remove(shared)
    animation = obj.data.shape_keys.animation_data
    action = animation.action
    slot = getattr(animation, "action_slot", None)
    animation.action = None
    strip = animation.nla_tracks.new().strips.new("Previous bake", 1, action)
    if slot:
        strip.action_slot = slot
    assert session._is_baked(obj), "NLA bake escaped detection"
    other = obj.data.copy()
    assert other.shape_keys.animation_data.nla_tracks[0].strips[0].action == action
    assert session.clear_baked_shape_keys(obj) == 2
    assert not session._is_baked(obj)
    assert len(list(session._baked_shape_keys(SimpleNamespace(data=other)))) == 2
    bpy.data.meshes.remove(other)
    bpy.data.objects.remove(obj, do_unlink=True)


def check_pin_replacement(scene, directory):
    session = get_session()
    scene.nedo_scene.cache_dir = directory
    target = cloth("Pin target")
    session.bake_to_point_cache(bpy.context, 1, 4)
    pinned = cloth("Pinned")
    group = pinned.vertex_groups.new(name="Pins")
    group.add([0], 1.0, "REPLACE")
    pinned.nedo_obj.pin_group = group.name
    pinned.nedo_obj.pin_target_object = target
    scene.frame_set(4)
    old = coordinates(target)
    assert old[:, 2].min() < 0
    bake = session.begin_bake(bpy.context, 4, 5, mode="POINT_CACHE")
    try:
        binding = session.entries[pinned.name].pin_binding
        assert binding.mode == "DIRECT_TARGET"
        np.testing.assert_allclose(binding.curr_target_verts_z[:, 2], 0, atol=1e-6)
        session.step_bake_frame(bpy.context, bake, 4)
        target.modifiers["NeDO_Cache"].show_viewport = True
        session.step_bake_frame(bpy.context, bake, 5)
        np.testing.assert_allclose(binding.curr_target_verts_z[:, 2], 0, atol=1e-6)
    finally:
        session.finish_bake(bpy.context, bake, keep_output=False)
    np.testing.assert_array_equal(coordinates(target), old)
    bpy.data.objects.remove(pinned, do_unlink=True)
    bpy.data.objects.remove(target, do_unlink=True)


def check_bakes(scene, directory):
    session = get_session()
    scene.nedo_scene.cache_dir = directory
    first = cloth("Panel A")
    second = cloth("Panel_A", 2)
    session.bake_to_point_cache(bpy.context, 1, 2)
    for obj, height in ((first, 0), (second, 2)):
        path = obj.modifiers["NeDO_Cache"].filepath
        assert np.all(read_pc2(path)[1][0, :, 2] == height)

    cache = Path(first.modifiers["NeDO_Cache"].filepath)
    saved = cache.read_bytes()
    for helper in (session.bake_to_point_cache, session.bake_to_shape_keys):
        assert helper(bpy.context, 2, 1) == (0, 0.0)
        assert cache.read_bytes() == saved
        assert "NeDO_Cache" in first.modifiers

    # A new linked duplicate must invalidate the entire replacement before publication.
    bake = session.begin_bake(bpy.context, 1, 1, mode="POINT_CACHE")
    session.step_bake_frame(bpy.context, bake, 1)
    duplicate = second.copy()
    scene.collection.objects.link(duplicate)
    assert session.finish_bake(bpy.context, bake)[0] == 0
    assert cache.read_bytes() == saved
    assert "NeDO_Cache" in second.modifiers
    bpy.data.objects.remove(duplicate, do_unlink=True)
    for mode in ("POINT_CACHE", "SHAPE_KEYS"):
        for frames in (0, 2, 4):
            cancel_bake(mode, frames)
            assert Path(first.modifiers["NeDO_Cache"].filepath) == cache
            assert cache.read_bytes() == saved
            assert not list(Path(directory).glob(".nedo-*"))
    session.bake_to_shape_keys(bpy.context, 1, 3)
    assert "NeDO_Cache" not in first.modifiers
    scene.frame_set(3)
    previous = coordinates(first)
    assert previous[:, 2].min() < 0
    previous_keys = list(first.data.shape_keys.key_blocks.keys())
    assert session.bake_to_shape_keys(bpy.context, 2, 1) == (0, 0.0)
    bake = session.begin_bake(bpy.context, 1, 1, mode="SHAPE_KEYS")
    session.step_bake_frame(bpy.context, bake, 1)
    second.shape_key_remove(second.data.shape_keys.key_blocks[bake.staged_keys[second.name][0][0]])
    assert session.finish_bake(bpy.context, bake)[0] == 0
    assert first.data.shape_keys.key_blocks.keys() == previous_keys
    np.testing.assert_array_equal(coordinates(first), previous)
    for mode in ("POINT_CACHE", "SHAPE_KEYS"):
        cancel_bake(mode, 2)
        assert first.data.shape_keys.key_blocks.keys() == previous_keys
        np.testing.assert_array_equal(coordinates(first), previous)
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
            check_action_ownership()
            check_pin_replacement(scene, directory)
            check_custom_keys()
            check_bakes(scene, directory)
            check_preview_and_scenes(scene)
        print("Bake replacement, cache paths, shape preview, and scene switching passed")
    finally:
        nedo_sim.unregister()
