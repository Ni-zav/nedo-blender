"""Measure the issue #6–11 workflows with their filed fixtures in a real viewport."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress as qa

bpy = qa.bpy
session = qa.SESSION
fixtures = Path(__file__).resolve().parent / "fixtures"
pinned = fixtures / "pinned-cloth.blend"
sync = fixtures / "pinned-cloth-timeline-sync.blend"
frames = range(1, 19)


def open_file(path, backend):
    assert bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False) == {"FINISHED"}
    yield 0.04
    bpy.context.scene.nedo_scene.backend = backend


def minimum_z(sample):
    return float(sample["Cloth"][1][:, 2].min())


def play_eight():
    assert bpy.ops.nedo.play_live() == {"FINISHED"}
    started_steps = session.total_steps
    deadline = time.monotonic() + 20
    while session.is_live_playing and session.total_steps == started_steps:
        assert time.monotonic() < deadline, "Play Live never completed a first step"
        yield 0.005
    first = {
        "running": session.is_live_playing,
        "steps": session.total_steps - started_steps,
        "min_z": minimum_z(qa.snapshot()),
    }
    if not session.is_live_playing:
        assert bpy.ops.nedo.play_live() == {"FINISHED"}
    while session.total_steps < started_steps + 8:
        assert session.is_live_playing and time.monotonic() < deadline, "Play Live stopped before eight steps"
        yield 0.005
    assert bpy.ops.nedo.play_live() == {"FINISHED"}
    return first, qa.snapshot()


def ensure_timeline_handler():
    handler = qa.nedo_sim._on_frame_change_post
    if handler in bpy.app.handlers.frame_change_post:
        return False
    bpy.app.handlers.frame_change_post.append(handler)
    return True


def bake(directory, mode, path, sync_enabled, *, keep_sync=False):
    directory.mkdir(exist_ok=True)
    scene = bpy.context.scene
    props = scene.nedo_scene
    props.bake_start, props.bake_end = 1, 18
    props.bake_mode = mode
    props.sync_timeline = sync_enabled
    props.cache_dir = str(directory)
    if path == "modal":
        yield from qa.bake()
    else:
        assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
    if not keep_sync:
        props.sync_timeline = False
    return {frame: qa.sample_at(frame) for frame in frames}


def test(backend):
    label, native, warning = qa.get_active_backend_status(backend == "AUTO")
    assert backend != "AUTO" or native, warning
    report = lambda issue, **fields: qa.emit({"issue": issue, "backend": label, **fields})
    directory = qa.OUT / backend.lower()
    directory.mkdir(exist_ok=True)

    yield from open_file(pinned, backend)
    rest = qa.snapshot()
    assert bpy.ops.nedo.step_once() == {"FINISHED"}
    assert session.last_backend == label
    step = qa.snapshot()
    report("step-once", first_frame=bpy.context.scene.frame_current,
           steps=session.total_steps, min_z=minimum_z(step), rest_delta=qa.difference(rest, step))

    yield from open_file(pinned, backend)
    first, preview = yield from play_eight()
    assert session.last_backend == label
    report(6, first_frame=bpy.context.scene.frame_current, first_click=first,
           paused_steps=session.total_steps, paused_min_z=minimum_z(preview))

    saved = directory / "live-saved.blend"
    qa.save(saved)
    yield from open_file(saved, backend)
    before_reset = qa.snapshot()
    assert bpy.ops.nedo.reset_sim() == {"FINISHED"}
    reset = qa.snapshot()
    report(8, first_frame=bpy.context.scene.frame_current, original_min_z=minimum_z(rest),
           paused_min_z=minimum_z(preview), reopened_min_z=minimum_z(before_reset),
           reset_min_z=minimum_z(reset), reset_difference=qa.difference(rest, reset))

    for path in ("sync", "modal"):
        for mode in ("POINT_CACHE", "SHAPE_KEYS"):
            suffix = f"{path}-{mode.lower()}"
            yield from open_file(pinned, backend)
            control = yield from bake(directory / f"rest-{suffix}", mode, path, False)
            yield from open_file(pinned, backend)
            _, pause = yield from play_eight()
            from_live = yield from bake(directory / f"paused-{suffix}", mode, path, False)
            report(7, path=path, mode=mode, preview_min_z=minimum_z(pause),
                   control_frame_1_min_z=minimum_z(control[1]),
                   baked_frame_1_min_z=minimum_z(from_live[1]),
                   first_difference=qa.first_diff(control, from_live))

    yield from open_file(sync, backend)
    assert bpy.context.scene.nedo_scene.sync_timeline
    registered = qa.nedo_sim._on_frame_change_post in bpy.app.handlers.frame_change_post
    frame_2 = qa.sample_at(2)
    report(9, first_frame=2, registered_after_open=registered,
           steps_after_open=session.total_steps, min_z=minimum_z(frame_2),
           rest_difference=qa.difference(rest, frame_2))

    yield from open_file(sync, backend)
    restored_for_repro = ensure_timeline_handler()
    forward = {frame: qa.sample_at(frame) for frame in range(2, 11)}
    steps_before = session.total_steps
    after_back = qa.sample_at(9)
    steps_after = session.total_steps
    report(10, first_frame=9, restored_handler_for_reproduction=restored_for_repro,
           steps_before_scrub=steps_before, steps_after_scrub=steps_after,
           first_difference=qa.first_diff({9: forward[9]}, {9: after_back}),
           forward_min_z=minimum_z(forward[9]), scrubbed_min_z=minimum_z(after_back))

    for path in ("sync", "modal"):
        for mode in ("POINT_CACHE", "SHAPE_KEYS"):
            suffix = f"{path}-{mode.lower()}"
            yield from open_file(sync, backend)
            ensure_timeline_handler()
            control = yield from bake(directory / f"sync-off-{suffix}", mode, path, False)
            yield from open_file(sync, backend)
            ensure_timeline_handler()
            actual = yield from bake(directory / f"sync-on-{suffix}", mode, path, True)
            report(11, path=path, mode=mode, first_difference=qa.first_diff(control, actual),
                   control_min_z=[minimum_z(control[f]) for f in (1, 2)],
                   actual_min_z=[minimum_z(actual[f]) for f in (1, 2)])


def check_lifecycle(backend):
    label, native, warning = qa.get_active_backend_status(backend == "AUTO")
    assert backend != "AUTO" or native, warning
    root = qa.OUT / backend.lower()
    root.mkdir(exist_ok=True)
    for issue, source, sync_enabled in ((7, pinned, False), (11, sync, True)):
        for path in ("sync", "modal"):
            for mode in ("POINT_CACHE", "SHAPE_KEYS"):
                trial = root / f"issue-{issue}-{path}-{mode.lower()}"
                trial.mkdir(exist_ok=True)
                yield from open_file(source, backend)
                rest = qa.sample_at(1)
                control = yield from bake(trial / "control-cache", mode, path, False)

                yield from open_file(source, backend)
                if issue == 7:
                    yield from play_eight()
                actual = yield from bake(trial / "baked-cache", mode, path, sync_enabled, keep_sync=True)
                assert session.last_backend == label
                assert bpy.context.scene.nedo_scene.sync_timeline == sync_enabled
                steps_before_scrub = session.total_steps
                scrubbed = {f: qa.sample_at(f) for f in (2, 1)}
                scrub_steps = session.total_steps - steps_before_scrub
                baked_file = trial / "baked.blend"
                qa.save(baked_file)

                yield from open_file(baked_file, backend)
                assert bpy.context.scene.nedo_scene.sync_timeline == sync_enabled
                steps_before_reopen_scrub = session.total_steps
                reopened = {f: qa.sample_at(f) for f in (2, 1)}
                reopen_steps = session.total_steps - steps_before_reopen_scrub
                assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
                cleared = qa.sample_at(1)
                cloth = bpy.context.scene.objects["Cloth"]
                lingering = [mod.name for mod in cloth.modifiers if mod.name.startswith("NeDO_")]
                keys = cloth.data.shape_keys
                if keys:
                    lingering.extend(key.name for key in keys.key_blocks if key.name.startswith("NeDO_F"))

                rebaked = yield from bake(trial / "rebaked-cache", mode, path, sync_enabled, keep_sync=True)
                assert session.last_backend == label
                assert bpy.context.scene.nedo_scene.sync_timeline == sync_enabled
                qa.emit({"issue": issue, "backend": label, "path": path, "mode": mode,
                         "sync_remained_enabled": sync_enabled,
                         "first_bake_mismatch": qa.first_diff(control, actual),
                         "first_backward_mismatch": qa.first_diff({f: control[f] for f in (1, 2)}, scrubbed),
                         "first_reopen_mismatch": qa.first_diff({f: control[f] for f in (1, 2)}, reopened),
                         "clear_mismatch": qa.difference(rest, cleared),
                         "clear_lingering": lingering,
                         "first_rebake_mismatch": qa.first_diff(control, rebaked),
                         "steps_added_by_baked_scrub": scrub_steps,
                         "steps_added_by_reopened_baked_scrub": reopen_steps,
                         "baked_min_z": [minimum_z(actual[f]) for f in (1, 2)],
                         "rebaked_min_z": [minimum_z(rebaked[f]) for f in (1, 2)]})


def run():
    (qa.OUT / "viewport.started").touch()
    assert not bpy.app.background
    assert bpy.app.version_string == "5.3.0" and bpy.app.build_hash == b"02f0899d78e3"
    assert qa.np.__version__ == "2.3.4" and qa.META["architecture"] == "AMD64"
    qa.nedo_sim.register()
    check = check_lifecycle if os.environ.get("NEDO_QA_PIN_LIFECYCLE") == "1" else test
    for backend in ("AUTO", "NUMPY"):
        yield from check(backend)
    (qa.OUT / "viewport.done").touch()


runner = run()


def advance():
    window = bpy.data.window_managers[0].windows[0]
    area = next(area for area in window.screen.areas if area.type == "VIEW_3D")
    region = next(region for region in area.regions if region.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        try:
            return next(runner)
        except StopIteration:
            bpy.ops.wm.quit_blender()
        except Exception:
            qa.traceback.print_exc()
            bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(advance, first_interval=0.1, persistent=True)
