"""Run in Blender with the original GitHub issue fixtures.

Extract them with `git archive 867abf2 qa/windows/fixtures | tar -x -C /tmp/nedo-qa`.
Run `blender -b --factory-startup --python-exit-code 1 --python tests/blender_collision_fixtures.py -- /tmp/nedo-qa/qa/windows/fixtures`.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nedo_sim
from nedo_sim.bridge import get_session
from nedo_sim.bridge.blender_mesh import set_collision_triangulation, sync_torn_faces_to_object
from nedo_sim.core.native_bridge import get_active_backend_status


FIXTURES = {
    "fast-plane-collider": 9,
    "layered-cloth": 28,
    "layered-cloth-triangles": 13,
}
LAYERS = ("Lower Cotton", "Upper Silk")


def polygon_indices(mesh):
    return [tuple(p.vertices) for p in mesh.polygons]


def triangle_indices(mesh):
    mesh.calc_loop_triangles()
    return [tuple(t.vertices) for t in mesh.loop_triangles]


def triangle_keys(faces):
    return sorted(tuple(sorted(face)) for face in faces)


def test_quad_diagonal_choices():
    # A rectangle and a concave quad select different rest diagonals.
    vertices = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (2, 0, 0), (3, 0, 0), (3, 1, 0), (2.8, 0.25, 0),
    ]
    mesh = bpy.data.meshes.new("Quad diagonals")
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    mesh.update()
    obj = bpy.data.objects.new("Quad diagonals", mesh)
    bpy.context.scene.collection.objects.link(obj)
    rest = triangle_keys(triangle_indices(mesh))
    assert rest == [(0, 1, 2), (0, 2, 3), (4, 5, 7), (5, 6, 7)]

    set_collision_triangulation(obj)
    mesh.vertices[3].co.z = 0.75
    mesh.vertices[7].co = (2, 1, -0.75)
    mesh.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    assert triangle_keys(triangle_indices(obj.evaluated_get(depsgraph).data)) == rest
    sync_torn_faces_to_object(obj, np.array([True, True, False, True]), np.array([0, 0, 1, 1]))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    assert triangle_keys(triangle_indices(obj.evaluated_get(depsgraph).data)) == rest[:2]
    assert len(mesh.polygons) == 2


def spans_plane(triangle, plane):
    origin, b, c = plane
    normal = (b - origin).cross(c - origin).normalized()
    sides = [(point - origin).dot(normal) for point in triangle]
    return min(sides) < -1e-6 and max(sides) > 1e-6


def count_crossings(points, faces):
    a, b = [BVHTree.FromPolygons(p, t, all_triangles=True) for p, t in zip(points, faces)]
    triangles_a, triangles_b = [[[p[i] for i in tri] for tri in t] for p, t in zip(points, faces)]
    return sum(
        spans_plane(triangles_a[i], triangles_b[j]) and spans_plane(triangles_b[j], triangles_a[i])
        for i, j in a.overlap(b)
    )


def measure(scene, frames, base_faces, expected_triangles):
    measurements = {}
    min_gap = float("inf")
    for frame in frames:
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        points, faces = [], []
        for name, original in base_faces.items():
            obj = scene.objects[name]
            assert polygon_indices(obj.data) == original, (name, frame, "base mesh changed")
            evaluated = obj.evaluated_get(depsgraph)
            points.append([evaluated.matrix_world @ v.co for v in evaluated.data.vertices])
            faces.append(triangle_indices(evaluated.data))
        if "Cloth" in base_faces:
            plane_z = scene.objects["Sweeping Plane"].evaluated_get(depsgraph).matrix_world.translation.z
            gap = min(point.z - plane_z for point in points[0])
            assert gap >= 0.0, (frame, gap)
            min_gap = min(min_gap, gap)
        else:
            crossings = count_crossings(points, faces)
            assert crossings == 0, (frame, crossings)
            assert all(triangle_keys(f) == expected for f, expected in zip(faces, expected_triangles)), frame
        measurements[frame] = np.array(points, dtype=np.float32)
    return measurements, min_gap


def run_fixture(source, output, backend, mode, end):
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    scene = bpy.context.scene
    settings = scene.nedo_scene
    settings.backend = backend
    settings.bake_mode = mode
    settings.cache_dir = str(output)
    assert (settings.bake_start, settings.bake_end) == (1, end)
    names = ("Cloth",) if source.stem == "fast-plane-collider" else LAYERS
    base_faces = {name: polygon_indices(scene.objects[name].data) for name in names}
    expected_triangles = [triangle_keys(triangle_indices(scene.objects[name].data)) for name in names]

    label, native, warning = get_active_backend_status(backend == "AUTO")
    assert backend != "AUTO" or native, warning
    assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
    assert get_session().last_backend == label
    baked, gap = measure(scene, range(1, end + 1), base_faces, expected_triangles)
    reverse_frames = range(end, 0, -1)
    scrubbed, _ = measure(scene, reverse_frames, base_faces, expected_triangles)

    saved = str(output / "baked.blend")
    assert bpy.ops.wm.save_as_mainfile(filepath=saved) == {"FINISHED"}
    bpy.ops.wm.open_mainfile(filepath=saved, load_ui=False)
    scene = bpy.context.scene
    reopened, _ = measure(scene, reverse_frames, base_faces, expected_triangles)
    assert bpy.ops.nedo.clear_bake() == {"FINISHED"}
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for name, original in base_faces.items():
        obj = scene.objects[name]
        assert polygon_indices(obj.evaluated_get(depsgraph).data) == original
        assert obj.data.attributes.get("nedo_collision_diagonal") is None

    assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
    rebaked, _ = measure(scene, reverse_frames, base_faces, expected_triangles)
    for other in (scrubbed, reopened, rebaked):
        for frame in baked:
            np.testing.assert_allclose(other[frame], baked[frame], rtol=0, atol=5e-7)
    result = f"min side clearance {gap:.8g} m" if names == ("Cloth",) else "zero evaluated crossings"
    print(f"[Fixture] {source.name} | {label} | {mode} | frames 1–{end} | {result}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--mode", choices=("POINT_CACHE", "SHAPE_KEYS"))
    parser.add_argument("--fixture", choices=FIXTURES)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    print(f"Blender {bpy.app.version_string} {bpy.app.build_hash.decode()} | NumPy {np.__version__}", flush=True)
    nedo_sim.register()
    test_quad_diagonal_choices()
    with tempfile.TemporaryDirectory() as folder:
        for fixture, end in FIXTURES.items():
            if args.fixture is not None and args.fixture != fixture:
                continue
            source = args.fixture_dir.resolve() / f"{fixture}.blend"
            for backend in ("AUTO", "NUMPY"):
                for mode in (args.mode,) if args.mode else ("POINT_CACHE", "SHAPE_KEYS"):
                    output = Path(folder) / f"{fixture}-{backend}-{mode}"
                    output.mkdir()
                    run_fixture(source, output, backend, mode, end)


if __name__ == "__main__":
    main()
