"""Exercise NeDO through Blender's playback, baking, and file operators."""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NEDO_QA_SOURCE_ROOT", SCRIPT_DIR.parents[1]))
sys.path[:0] = [str(ROOT), str(SCRIPT_DIR)]
import nedo_sim
from nedo_sim.bridge import get_session
from nedo_sim.core.native_bridge import get_active_backend_status
from nedo_sim.operators import _live_timer_callback


OUT = Path(os.environ["NEDO_QA_OUT"]).resolve()
OUT.mkdir(exist_ok=True, parents=True)
META = {
    "source_sha": os.environ.get("NEDO_QA_SOURCE_SHA"),
    "architecture": platform.machine(),
    "os": os.environ.get("NEDO_QA_OS", platform.platform()),
    "cpu": os.environ.get("NEDO_QA_CPU", platform.machine()),
    "blender": bpy.app.version_string,
    "build_hash": bpy.app.build_hash.decode(),
    "addon": ".".join(map(str, nedo_sim.bl_info["version"])),
    "numpy": np.__version__,
    "background": bpy.app.background,
    "viewport_renderer": os.environ.get("NEDO_QA_VIEWPORT_RENDERER"),
}
CASES = {
    "03-tears": 13,
    "04-plane": 32,
    "04-cube": 32,
    "hard-pin": 18,
    "animated-attach": 18,
    "layered": 28,
    "quads": 28,
    "triangles": 13,
    "fast-collider": 9,
    "dense": 18,
}
FIXTURES = SCRIPT_DIR / "fixtures"
FILED_CASES = {
    "fast-collider": FIXTURES / "fast-plane-collider.blend",
    "quads": FIXTURES / "layered-cloth.blend",
    "triangles": FIXTURES / "layered-cloth-triangles.blend",
}
RESULTS = []
SESSION = get_session()
REPORT = OUT / ("background.json" if bpy.app.background else "viewport.json")


def emit(record):
    RESULTS.append(record)
    REPORT.write_text(json.dumps({"environment": META, "results": RESULTS}, indent=2))
    print("QA " + json.dumps(record), flush=True)


def link_mesh(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def selected(obj):
    for candidate in bpy.context.selected_objects:
        candidate.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def pin(obj, indices, target=None, mode="HARD"):
    group = obj.vertex_groups.new(name="Pins")
    group.add(indices, 1.0, "REPLACE")
    obj.nedo_obj.pin_group = group.name
    obj.nedo_obj.pin_mode = mode
    obj.nedo_obj.pin_target_object = target


def tear_setup():
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (3, 0, 0), (4, 0, 0), (3, 1, 0)]
    faces = [(0, 1, 2, 3), (4, 5, 6)]
    cloth = link_mesh("Cloth", verts, faces)
    target = link_mesh("Animated Pin Target", verts, faces)
    target.display_type = "WIRE"
    target.hide_render = True
    target.hide_set(True)
    cloth.nedo_obj.role = "CLOTH"
    pin(cloth, list(range(len(verts))), target)
    cloth.nedo_obj.enable_tearing = True
    cloth.nedo_obj.tear_threshold = 1.5
    target.shape_key_add(name="Basis")
    key = target.shape_key_add(name="Stretch First Polygon")
    key.data[1].co.x += 1
    key.value = 0
    key.keyframe_insert("value", frame=10)
    key.value = 1
    key.keyframe_insert("value", frame=11)
    selected(cloth)


def grid(name, n, size, z):
    coords = np.linspace(-size / 2, size / 2, n).tolist()
    verts = [(x, y, z) for y in coords for x in coords]
    faces = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            faces.append((a, a + 1, a + n + 1, a + n))
    obj = link_mesh(name, verts, faces)
    obj.nedo_obj.role = "CLOTH"
    return obj


def setup(case, backend):
    SESSION.is_live_playing = False
    SESSION.reset(bpy.context.scene, restore_meshes=False)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    s = scene.nedo_scene
    s.property_unset("cache_dir")
    s.backend = backend
    s.enable_self_collision = False
    s.enable_dat = True
    s.enable_joint_body_dat = False
    s.gravity = 9.81
    s.iterations = 6
    s.substeps = 4
    start = 10 if case == "03-tears" else 1
    end = CASES[case]
    s.bake_start = start
    s.bake_end = end
    scene.frame_start, scene.frame_end = start, end

    if case == "03-tears":
        s.iterations = s.substeps = 1
        tear_setup()
    elif case.startswith("04-"):
        if case.endswith("cube"):
            bpy.ops.mesh.primitive_cube_add(size=10, location=(0, 0, -5))
        else:
            bpy.ops.mesh.primitive_plane_add(size=10)
        bpy.context.object.name = "Collider"
        bpy.context.object.nedo_obj.role = "COLLIDER"
        bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 3))
        bpy.context.object.name = "Soft Body"
        bpy.context.object.nedo_obj.role = "SOFTBODY"
        bpy.context.object.nedo_obj.tet_resolution = 4
    elif case in ("hard-pin", "animated-attach"):
        cloth = grid("Cloth", 7, 1.2, 1)
        if case == "animated-attach":
            target = link_mesh("Animated Pin Target", [tuple(v.co) for v in cloth.data.vertices],
                               [tuple(p.vertices) for p in cloth.data.polygons])
            target.display_type = "WIRE"
            target.hide_set(True)
            target.keyframe_insert("location", frame=1)
            target.location.x = 0.2
            target.keyframe_insert("location", frame=10)
            target.keyframe_insert("location", frame=18)
            pin(cloth, list(range(7)), target, "ATTACH")
        else:
            pin(cloth, list(range(7)))
        selected(cloth)
    elif case == "layered":
        s.enable_self_collision = True
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.35,
                                            location=(0, 0, 0.35))
        bpy.context.object.name = "Sphere Collider"
        bpy.context.object.nedo_obj.role = "COLLIDER"
        bpy.ops.mesh.primitive_plane_add(size=3)
        bpy.context.object.name = "Floor Collider"
        bpy.context.object.nedo_obj.role = "COLLIDER"
        lower = grid("Lower Cotton", 13, 1.1, 0.85)
        upper = grid("Upper Silk", 13, 1.1, 0.89)
        upper.nedo_obj.cloth_preset = "SILK"
        selected(lower)
    elif case == "fast-collider":
        s.gravity = 0
        s.enable_joint_body_dat = True
        cloth = grid("Cloth", 4, 1.0, 0)
        bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -0.2))
        collider = bpy.context.object
        collider.name = "Sweeping Plane"
        collider.nedo_obj.role = "COLLIDER"
        collider.keyframe_insert("location", frame=3)
        collider.location.z = 0.2
        collider.keyframe_insert("location", frame=4)
        selected(cloth)
    elif case == "dense":
        s.substeps, s.iterations = 2, 3
        cloth = grid("Cloth", 65, 2, 0.65)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.32,
                                            location=(0, 0, 0.32))
        bpy.context.object.nedo_obj.role = "COLLIDER"
        selected(cloth)
    scene.frame_set(start)


def save(path):
    # Keep the Windows-repro files on the exact test environment and avoid .blend1 files.
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)


def reopen(path):
    SESSION.is_live_playing = False
    SESSION.reset(bpy.context.scene, restore_meshes=False)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


def snapshot():
    dg = bpy.context.evaluated_depsgraph_get()
    samples = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.nedo_obj.role not in {"CLOTH", "SOFTBODY"}:
            continue
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        transform = np.asarray(evaluated.matrix_world, dtype=np.float32)
        world = co @ transform[:3, :3].T + transform[:3, 3]
        samples[obj.name] = (len(mesh.polygons), world)
    return samples


def sample_at(frame):
    bpy.context.scene.frame_set(frame)
    return snapshot()


def difference(expected, actual, tolerance=0.0005, *, compare_faces=True):
    if set(expected) != set(actual):
        return {"expected_objects": sorted(expected), "actual_objects": sorted(actual)}
    for name, (faces, xyz) in expected.items():
        actual_faces, actual_xyz = actual[name]
        if (compare_faces and faces != actual_faces) or xyz.shape != actual_xyz.shape:
            return {"object": name, "expected_faces": faces, "actual_faces": actual_faces,
                    "expected_vertices": len(xyz), "actual_vertices": len(actual_xyz)}
        if not np.isfinite(actual_xyz).all():
            return {"object": name, "nonfinite": True}
        max_error = float(np.max(np.abs(xyz - actual_xyz), initial=0))
        if max_error > tolerance:
            return {"object": name, "max_vertex_delta_m": max_error,
                    "expected_min_z": float(xyz[:, 2].min(initial=np.inf)),
                    "actual_min_z": float(actual_xyz[:, 2].min(initial=np.inf))}
    return None


def live_samples(case, start, end, measure=None):
    rest = sample_at(start)
    states, details, ms, measurements = {}, {}, [], {}
    expected_frame = start
    old_begin = SESSION.begin_frame_async
    old_finalize = SESSION._finalize_frame

    def begin(context):
        nonlocal expected_frame
        if expected_frame >= end:
            return False
        expected_frame += 1
        context.scene.frame_set(expected_frame)
        return old_begin(context)

    def finalize(scene, active_names, started):
        elapsed = old_finalize(scene, active_names, started)
        ms.append(elapsed)
        states[expected_frame] = snapshot()
        if measure:
            measurements[expected_frame] = measure(states[expected_frame])
        if case.startswith("04-"):
            details[expected_frame] = float(SESSION.entries["Soft Body"].state.positions[:, 1].min())
        if case == "layered":
            entries = list(SESSION.entries.values())
            trees = [BVHTree.FromPolygons(entry.state.positions.tolist(), entry.model.faces.tolist(),
                                           all_triangles=True) for entry in entries]
            details[expected_frame] = len(trees[0].overlap(trees[1]))
        return elapsed

    SESSION.begin_frame_async = begin
    SESSION._finalize_frame = finalize
    first_start_stopped = False
    try:
        assert bpy.ops.nedo.play_live() == {"FINISHED"}
        # Play Live can activate the solver's display triangulation before any step.
        states[start] = snapshot()
        if measure:
            measurements[start] = measure(states[start])
        deadline = time.monotonic() + 420
        while end not in states and time.monotonic() < deadline:
            if not SESSION.is_live_playing:
                if first_start_stopped or len(states) > 1:
                    break
                first_start_stopped = True
                assert bpy.ops.nedo.play_live() == {"FINISHED"}
            if bpy.app.background:
                _live_timer_callback()
            yield 0.002
        if end not in states:
            raise RuntimeError(f"Play Live only reached frame {max(states)} of {end}")
        if SESSION.is_live_playing:
            assert bpy.ops.nedo.play_live() == {"FINISHED"}
        actual_backend = SESSION.last_backend
        # Live is stateful. Observe a backward scrub, then verify Reset restores rest.
        backward = start + 1
        after_scrub = sample_at(backward)
        rewind_delta = difference(states[backward], after_scrub)
        assert bpy.ops.nedo.reset_sim() == {"FINISHED"}
        reset_delta = difference(rest, sample_at(start))
        if reset_delta:
            raise AssertionError(f"Reset failed on frame {start}: {reset_delta}")
        return states, details, ms, actual_backend, rewind_delta, first_start_stopped, measurements
    finally:
        del SESSION.begin_frame_async
        del SESSION._finalize_frame


def bake(*, synchronous=False):
    if bpy.app.background or synchronous:
        assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
        return
    old_finish = SESSION.finish_bake
    status = []

    def finish(*args, **kwargs):
        result = old_finish(*args, **kwargs)
        status.append(result)
        return result

    SESSION.finish_bake = finish
    try:
        assert bpy.ops.nedo.bake_timeline("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
        deadline = time.monotonic() + 420
        while not status and time.monotonic() < deadline:
            yield 0.01
        scene = bpy.context.scene
        expected = scene.nedo_scene.bake_end - scene.nedo_scene.bake_start + 1
        if not status or status[0][0] != expected:
            raise RuntimeError(f"Modal bake failed or timed out: {status}; expected {expected} frames")
    finally:
        del SESSION.finish_bake


def first_diff(reference, actual, *, compare_initial_faces=True):
    start = min(reference)
    for frame in sorted(reference):
        delta = difference(reference[frame], actual[frame],
                           compare_faces=compare_initial_faces or frame != start)
        if delta:
            return {"frame": frame, **delta}
    return None


def live_checks(case, states, details, start, end):
    initial = states[start]
    last = states[end]
    if case == "03-tears":
        for frame, sample in states.items():
            expected = 2 if frame == start else 1
            if sample["Cloth"][0] != expected:
                return {"frame": frame, "expected_faces": expected, "actual_faces": sample["Cloth"][0]}
    elif case.startswith("04-"):
        for frame, cage_z in details.items():
            mesh_z = float(states[frame]["Soft Body"][1][:, 2].min())
            if min(cage_z, mesh_z) < -0.005:
                return {"frame": frame, "cage_min_z": cage_z, "mesh_min_z": mesh_z}
        if min(details.values()) > 0.01:
            return {"frame": end, "did_not_land": min(details.values())}
    elif case == "hard-pin":
        for frame, sample in states.items():
            delta = float(np.abs(sample["Cloth"][1][:7] - initial["Cloth"][1][:7]).max())
            if delta > 0.00001:
                return {"frame": frame, "pin_delta_m": delta}
        if not difference(initial, last):
            return {"frame": end, "cloth_did_not_move": True}
    elif case == "animated-attach":
        follow = float(np.mean(last["Cloth"][1][:7, 0] - initial["Cloth"][1][:7, 0]))
        if follow < 0.15:
            return {"frame": end, "pin_moved_m": follow, "target_travel_m": 0.2}
    elif case == "layered":
        for frame, overlaps in details.items():
            if overlaps:
                return {"frame": frame, "triangle_overlaps": overlaps}
    elif case == "fast-collider":
        for frame in range(4, end + 1):
            z = states[frame]["Cloth"][1][:, 2]
            if float(z.min()) < 0.19:
                return {"frame": frame, "cloth_min_z": float(z.min()), "cloth_max_z": float(z.max()),
                        "collider_z": 0.2, "sweep_per_frame_m": 0.4, "sweep_m_s": 9.6}
    elif case == "dense":
        if not difference(initial, last):
            return {"frame": end, "cloth_did_not_move": True}
    return None


def spatial_measurement(case):
    if case == "fast-collider":
        def measure(sample):
            z = sample["Cloth"][1][:, 2]
            collider = bpy.context.scene.objects["Sweeping Plane"]
            evaluated = collider.evaluated_get(bpy.context.evaluated_depsgraph_get())
            return {"cloth_min_z": float(z.min()), "cloth_max_z": float(z.max()),
                    "collider_z": float(evaluated.matrix_world.translation.z)}
        return measure
    if case in {"quads", "triangles"}:
        import intersections

        faces = {}
        expected_sides = 4 if case == "quads" else 3
        for name in intersections.names:
            mesh = bpy.context.scene.objects[name].data
            assert all(len(poly.vertices) == expected_sides for poly in mesh.polygons)
            mesh.calc_loop_triangles()
            faces[name] = [tuple(tri.vertices) for tri in mesh.loop_triangles]

        def measure(sample):
            return intersections.measure(faces)
        return measure
    return None


def spatial_report(case, measurements):
    if not measurements:
        return {}
    if case == "fast-collider":
        failures = ({"frame": frame, **row} for frame, row in sorted(measurements.items())
                    if row["collider_z"] >= 0 and row["cloth_min_z"] < row["collider_z"] - 0.01)
    else:
        failures = ({"frame": frame, **row} for frame, row in sorted(measurements.items())
                    if row["evaluated_crossings"])
    bad = next(failures, None)
    return {"first_spatial_failure": bad, "spatial_by_frame": measurements}


def test(case, backend):
    if case in FILED_CASES:
        reopen(FILED_CASES[case])
        if not bpy.app.background:
            yield 0.04
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, CASES[case]
        scene.nedo_scene.bake_start, scene.nedo_scene.bake_end = 1, CASES[case]
        scene.nedo_scene.backend = backend
        scene.nedo_scene.sync_timeline = False
        scene.nedo_scene.property_unset("cache_dir")
        scene.frame_set(1)
    else:
        setup(case, backend)
        scene = bpy.context.scene
    measure = spatial_measurement(case)
    modifier_names = {obj.name: {mod.name for mod in obj.modifiers}
                      for obj in scene.objects if obj.type == "MESH"}
    start, end = scene.frame_start, scene.frame_end
    folder = OUT / f"{case}-{backend.lower()}"
    folder.mkdir(exist_ok=True)
    source = folder / "repro.blend"
    bpy.context.scene.nedo_scene.bake_mode = "POINT_CACHE"
    save(source)
    wanted, native, warning = get_active_backend_status(backend == "AUTO")
    if backend == "AUTO" and not native:
        raise RuntimeError(f"Native C99 unavailable: {warning}")
    source_rest = sample_at(start)
    stepped = {}
    if measure and os.environ.get("NEDO_QA_STEP_ONCE") == "1":
        assert not bpy.context.scene.nedo_scene.sync_timeline
        stepped[start] = source_rest
        metrics = {start: measure(stepped[start])}
        for frame in range(start + 1, end + 1):
            bpy.context.scene.frame_set(frame)
            assert bpy.ops.nedo.step_once() == {"FINISHED"}
            assert SESSION.last_backend == wanted
            stepped[frame] = snapshot()
            metrics[frame] = measure(stepped[frame])
        assert SESSION.total_steps == end - start
        emit({"case": case, "backend": wanted, "path": "Step 1 Frame",
              "range": [start, end], "solver_steps": SESSION.total_steps,
              **spatial_report(case, metrics)})
        reopen(source)
        if not bpy.app.background:
            yield 0.04
    states, details, timings, label, live_rewind, first_start_stopped, measured_live = (
        yield from live_samples(case, start, end, measure)
    )
    if label != wanted:
        raise RuntimeError(f"Backend mismatch: expected {wanted}, got {label}")
    failed_live = live_checks(case, states, details, start, end)
    movement = {
        name: float(np.abs(sample[1] - states[start][name][1]).max(initial=0))
        for name, sample in states[end].items()
        if name in states[start] and sample[1].shape == states[start][name][1].shape
    }
    emit({"case": case, "backend": label, "path": "Play Live", "first_difference": failed_live,
          "range": [start, end], "objects": {name: len(sample[1]) for name, sample in states[start].items()},
          "median_live_ms": round(statistics.median(timings), 2), "max_live_ms": round(max(timings), 2),
          "detail_min": min(details.values()) if details else None,
          "detail_max": max(details.values()) if details else None,
          "first_play_stopped_before_step": first_start_stopped,
          "backward_scrub_preserved_live_state": live_rewind is not None,
          "max_start_to_end_motion_m": movement,
          **spatial_report(case, measured_live)})
    if stepped:
        emit({"case": case, "backend": label, "path": "Step 1 Frame / Play Live parity",
              "range": [start, end],
              "first_difference": first_diff(states, stepped, compare_initial_faces=False)})
    reopen(source)
    if not bpy.app.background:
        yield 0.02
    restarted = sample_at(start)
    emit({"case": case, "backend": label, "path": "Live source reopen",
          "first_difference": difference(source_rest, restarted)})
    for mode in os.environ.get("NEDO_QA_BAKE_MODES", "POINT_CACHE,SHAPE_KEYS").split(","):
        if measure and os.environ.get("NEDO_QA_SYNC_BAKE") == "1":
            sync_folder = folder / "synchronous"
            sync_folder.mkdir(exist_ok=True)
            reopen(source)
            if not bpy.app.background:
                yield 0.04
            sync_file = sync_folder / f"{mode.lower()}.blend"
            save(sync_file)
            bpy.context.scene.nedo_scene.bake_mode = mode
            yield from bake(synchronous=True)
            assert SESSION.last_backend == label
            synchronous = {}
            metrics = {}
            for frame in range(start, end + 1):
                synchronous[frame] = sample_at(frame)
                metrics[frame] = measure(synchronous[frame])
            save(sync_file)
            emit({"case": case, "backend": label, "path": f"{mode} synchronous",
                  "range": [start, end], "first_live_mismatch": first_diff(states, synchronous),
                  **spatial_report(case, metrics)})
        reopen(source)
        if not bpy.app.background:
            yield 0.02
        baked_file = folder / f"{mode.lower()}.blend"
        save(baked_file)
        bpy.context.scene.nedo_scene.bake_mode = mode
        yield from bake()
        assert SESSION.last_backend == label
        baked = {}
        measured_bake = {}
        for frame in range(start, end + 1):
            baked[frame] = sample_at(frame)
            if measure:
                measured_bake[frame] = measure(baked[frame])
        scrubbed = {}
        measured_scrub = {}
        for frame in range(end, start - 1, -1):
            scrubbed[frame] = sample_at(frame)
            if measure:
                measured_scrub[frame] = measure(scrubbed[frame])
        save(baked_file)
        reopen(baked_file)
        if not bpy.app.background:
            yield 0.02
        reopened = {}
        measured_reopen = {}
        for frame in range(end, start - 1, -1):
            reopened[frame] = sample_at(frame)
            if measure:
                measured_reopen[frame] = measure(reopened[frame])
        assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
        cleared = sample_at(start)
        lingering = []
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                continue
            lingering.extend(mod.name for mod in obj.modifiers if
                             mod.name not in modifier_names.get(obj.name, set()))
            if obj.data.shape_keys:
                lingering.extend(key.name for key in obj.data.shape_keys.key_blocks
                                 if key.name.startswith("NeDO_F"))
        yield from bake()
        assert SESSION.last_backend == label
        rebaked = {}
        measured_rebake = {}
        for frame in range(end, start - 1, -1):
            rebaked[frame] = sample_at(frame)
            if measure:
                measured_rebake[frame] = measure(rebaked[frame])
        record = {
            "case": case, "backend": label, "path": mode, "range": [start, end],
            "first_live_mismatch": first_diff(states, baked),
            "first_backward_mismatch": first_diff(baked, scrubbed),
            "first_reopen_mismatch": first_diff(baked, reopened),
            "clear_mismatch": difference(source_rest, cleared),
            "clear_lingering": lingering,
            "first_rebake_mismatch": first_diff(baked, rebaked),
            **spatial_report(case, measured_bake),
        }
        if measure:
            record["scrubbed_spatial_result"] = spatial_report(case, measured_scrub)
            record["reopened_spatial_result"] = spatial_report(case, measured_reopen)
            record["rebaked_spatial_result"] = spatial_report(case, measured_rebake)
        if case == "03-tears":
            record["baked_polygon_counts"] = {f: baked[f]["Cloth"][0] for f in sorted(baked)}
        emit(record)


def run():
    print("QA environment " + json.dumps(META), flush=True)
    (OUT / ("background.started" if bpy.app.background else "viewport.started")).touch()
    if os.environ.get("NEDO_QA_SOURCE_SHA"):
        assert bpy.app.version_string == "5.3.0" and bpy.app.build_hash == b"02f0899d78e3"
        assert np.__version__ == "2.3.4" and META["architecture"] == "AMD64"
    nedo_sim.register()
    for case in os.environ.get("NEDO_QA_CASES", ",".join(CASES)).split(","):
        for backend in os.environ.get("NEDO_QA_BACKENDS", "AUTO,NUMPY").split(","):
            try:
                yield from test(case, backend)
            except Exception as exc:
                emit({"case": case, "backend": backend, "error": str(exc), "trace": traceback.format_exc()})
                if SESSION.is_live_playing:
                    bpy.ops.nedo.play_live()
    print("QA COMPLETE", flush=True)
    if any("error" in result for result in RESULTS):
        raise RuntimeError("A Blender QA case aborted. See the artifact JSON and logs.")
    (OUT / ("background.done" if bpy.app.background else "viewport.done")).touch()


if __name__ == "__main__":
    if bpy.app.background:
        for delay in run():
            time.sleep(delay)
    else:
        runner = run()

        def advance():
            wm = bpy.data.window_managers[0]
            window = wm.windows[0] if wm.windows else None
            if window is None:
                return 0.02
            view = next((area for area in window.screen.areas if area.type == "VIEW_3D"), None)
            region = next((region for region in view.regions if region.type == "WINDOW"), None) if view else None
            with bpy.context.temp_override(window=window, area=view, region=region):
                try:
                    return next(runner)
                except StopIteration:
                    bpy.ops.wm.quit_blender()
                except Exception:
                    traceback.print_exc()
                    bpy.ops.wm.quit_blender()
                return None

        bpy.app.timers.register(advance, first_interval=0.1, persistent=True)
