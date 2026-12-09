"""Measure intersections in Blender-evaluated mesh triangles on Windows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stress as qa

bpy = qa.bpy
qa.nedo_sim.register()
report = {"environment": qa.META, "results": []}
names = ("Lower Cotton", "Upper Silk")


def collision_pairs(triangles):
    def spans_plane(tri, plane):
        origin = plane[0]
        normal = (plane[1] - origin).cross(plane[2] - origin).normalized()
        signed = [(point - origin).dot(normal) for point in tri]
        return min(signed) < -1e-6 and max(signed) > 1e-6

    if len(triangles) != 2:
        raise ValueError("The fixture must contain two cloth layers")
    a, b = triangles
    hits = a[0].overlap(b[0])
    return sum(spans_plane(a[1][i], b[1][j]) and spans_plane(b[1][j], a[1][i]) for i, j in hits)


def build_trees(source_faces):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    display, rest = [], []
    for name in names:
        obj = bpy.data.objects[name].evaluated_get(depsgraph)
        mesh = obj.data
        mesh.calc_loop_triangles()
        points = [obj.matrix_world @ v.co for v in mesh.vertices]
        for result, faces in (
            (display, [tuple(t.vertices) for t in mesh.loop_triangles]),
            (rest, source_faces[name]),
        ):
            tree = qa.BVHTree.FromPolygons(points, faces, all_triangles=True)
            result.append((tree, [[points[index] for index in face] for face in faces]))
    return display, rest


for topology in ("QUADS", "TRIANGLES"):
    for backend in ("AUTO", "NUMPY"):
        qa.setup("layered", backend)
        scene = bpy.context.scene
        scene.nedo_scene.bake_mode = "SHAPE_KEYS"
        scene.nedo_scene.bake_end = 13
        scene.frame_end = 13
        faces = {}
        for name in names:
            obj = scene.objects[name]
            mesh = obj.data
            mesh.calc_loop_triangles()
            faces[name] = [tuple(t.vertices) for t in mesh.loop_triangles]
            if topology == "TRIANGLES":
                vertices = [tuple(v.co) for v in mesh.vertices]
                mesh.clear_geometry()
                mesh.from_pydata(vertices, [], faces[name])
                mesh.update()
        qa.save(qa.OUT / f"layered-{topology.lower()}-{backend.lower()}.blend")
        label, native, warning = qa.get_active_backend_status(backend == "AUTO")
        if backend == "AUTO" and not native:
            raise RuntimeError(warning)
        assert bpy.ops.nedo.bake_timeline() == {"FINISHED"}
        active_labels = [qa.get_session().last_backend]
        assert label in active_labels, active_labels
        rows = []
        for frame in range(1, 14):
            scene.frame_set(frame)
            display, rest = build_trees(faces)
            row = {"frame": frame, "evaluated_crossings": collision_pairs(display),
                   "rest_triangulation_crossings": collision_pairs(rest)}
            rows.append(row)
        report["results"].append({"backend": label, "topology": topology, "frames": rows})
        (qa.OUT / "layered-geometry.json").write_text(json.dumps(report, indent=2) + "\n")
        print("QA LAYER " + json.dumps(report["results"][-1]), flush=True)
