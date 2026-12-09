"""Check timeline sync, the live-to-bake handoff, and an unmodified Play Live start."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress as qa

bpy = qa.bpy
session = qa.SESSION
out = qa.OUT / "workflow-edges"
out.mkdir(exist_ok=True)
results = []
qa.nedo_sim.register()


def record(backend, case, **data):
    results.append({"backend": backend, "case": case, **data})
    (out / "results.json").write_text(json.dumps({"environment": qa.META, "results": results}, indent=2))
    print("QA EDGE " + json.dumps(results[-1]), flush=True)


def rest_file(backend, name, sync=False):
    qa.setup("hard-pin", backend)
    scene = bpy.context.scene
    scene.nedo_scene.sync_timeline = sync
    path = out / f"{name}-{backend.lower()}.blend"
    qa.save(path)
    qa.reopen(path)
    return path


def tick_until(predicate, seconds=25):
    end = time.monotonic() + seconds
    while not predicate() and time.monotonic() < end:
        delay = qa._live_timer_callback()
        if delay is None:
            break
        time.sleep(min(delay, 0.005))


def min_z(sample):
    return float(sample["Cloth"][1][:, 2].min())


for backend in ("AUTO", "NUMPY"):
    label, active_native, issue = qa.get_active_backend_status(backend == "AUTO")
    if backend == "AUTO" and not active_native:
        raise RuntimeError(issue)

    source = rest_file(backend, "play-live")
    assert bpy.ops.nedo.play_live() == {"FINISHED"}
    tick_until(lambda: session.total_steps > 0)
    record(label, "fresh-play", first_frame=bpy.context.scene.frame_current,
           live_running=session.is_live_playing, steps=session.total_steps, min_z=min_z(qa.snapshot()))
    if not session.is_live_playing:
        assert bpy.ops.nedo.play_live() == {"FINISHED"}
    tick_until(lambda: session.total_steps >= 8)
    assert session.total_steps >= 8
    assert bpy.ops.nedo.play_live() == {"FINISHED"}
    live = qa.snapshot()
    live_path = out / f"live-saved-{backend.lower()}.blend"
    qa.save(live_path)
    qa.reopen(live_path)
    assert bpy.ops.nedo.reset_sim() == {"FINISHED"}
    post_reset = qa.snapshot()
    qa.reopen(source)
    record(label, "saved-live-mesh", first_frame=1, original_min_z=min_z(qa.snapshot()),
           live_min_z=min_z(live), reopened_reset_min_z=min_z(post_reset))

    for mode in ("POINT_CACHE", "SHAPE_KEYS"):
        qa.reopen(source)
        original = qa.snapshot()
        bpy.context.scene.nedo_scene.bake_mode = mode
        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
        baseline = {f: qa.sample_at(f) for f in range(1, 19)}
        qa.reopen(source)
        assert bpy.ops.nedo.play_live() == {"FINISHED"}
        tick_until(lambda: session.total_steps > 0)
        if not session.is_live_playing:
            assert bpy.ops.nedo.play_live() == {"FINISHED"}
        tick_until(lambda: session.total_steps >= 8)
        assert session.total_steps >= 8
        assert bpy.ops.nedo.play_live() == {"FINISHED"}
        bpy.context.scene.nedo_scene.bake_mode = mode
        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
        from_live = {f: qa.sample_at(f) for f in range(1, 19)}
        record(label, "bake-after-live", mode=mode, first_difference=qa.first_diff(baseline, from_live),
               baseline_frame_1_min_z=min_z(original), baked_frame_1_min_z=min_z(from_live[1]))

    # The property persists. Registering the add-on before loading checks the
    # usual in-session Open File workflow, including the survival of its handler.
    sync = rest_file(backend, "timeline-sync", sync=True)
    handler = qa.nedo_sim._on_frame_change_post
    registered_after_open = handler in bpy.app.handlers.frame_change_post
    first_after_open = qa.sample_at(2)
    steps_after_open = session.total_steps
    # Test normal forward/backward scrubbing as it behaves immediately after enabling the add-on.
    if not registered_after_open:
        bpy.app.handlers.frame_change_post.append(handler)
    qa.sample_at(1)
    assert bpy.context.scene.nedo_scene.sync_timeline
    forward = {f: qa.sample_at(f) for f in range(2, 11)}
    after_back = qa.sample_at(9)
    after_back_steps = session.total_steps
    record(label, "timeline-sync-open", first_frame=2, registered_after_open=registered_after_open,
           steps_after_open=steps_after_open, actual_min_z=min_z(first_after_open),
           expected_min_z=min_z(forward[2]))
    record(label, "timeline-sync-backward", first_frame=9, steps_after_scrub=after_back_steps,
           first_difference=qa.first_diff({9: forward[9]}, {9: after_back}),
           forward_min_z=min_z(forward[9]), scrubbed_min_z=min_z(after_back))
    bpy.context.scene.nedo_scene.sync_timeline = False
    session.reset(bpy.context.scene, restore_meshes=True)
    qa.sample_at(1)

    for mode in ("POINT_CACHE", "SHAPE_KEYS"):
        qa.reopen(sync)
        if handler not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(handler)
        props = bpy.context.scene.nedo_scene
        props.sync_timeline = False
        props.bake_mode = mode
        with_sync_path = out / f"sync-bake-{mode.lower()}-{backend.lower()}.blend"
        qa.save(with_sync_path)
        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
        expected = {f: qa.sample_at(f) for f in range(1, 19)}
        qa.reopen(sync)
        if handler not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(handler)
        props = bpy.context.scene.nedo_scene
        props.bake_mode = mode
        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
        # Stop live stepping during measurement so we compare the stored bake itself.
        props.sync_timeline = False
        actual = {f: qa.sample_at(f) for f in range(1, 19)}
        record(label, "bake-with-timeline-sync", mode=mode, first_difference=qa.first_diff(expected, actual))

print("QA EDGES COMPLETE", flush=True)
