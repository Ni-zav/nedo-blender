"""Run in Blender: a thick slab rises under a free cloth and changes shape as it moves.

`blender -b --factory-startup --python-exit-code 1 --python tests/blender_deforming_collider.py`

Add `-- --site DIR` when the native accelerator wheel is installed outside Blender (for example a
project virtual environment's site-packages), and `--backend NUMPY` for the NumPy backend. The cloth must stay on top of the slab at 0.1 and 0.2 m
per frame, with Joint Body DAT off and on. The slab is 8 cm thick, so at 0.2 m per frame and four
substeps it travels more than its own half thickness in one substep.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

THICKNESS = 0.08
START, MOVE, END = 12, 8, 36


def build_scene(speed):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, END

    grid = bmesh.new()
    bmesh.ops.create_grid(grid, x_segments=24, y_segments=24, size=0.25)
    mesh = bpy.data.meshes.new("Cloth")
    grid.to_mesh(mesh)
    grid.free()
    cloth = bpy.data.objects.new("Cloth", mesh)
    scene.collection.objects.link(cloth)
    cloth.location.z = THICKNESS / 2 + 0.006

    box = bmesh.new()
    bmesh.ops.create_cube(box, size=1.0)
    bmesh.ops.subdivide_edges(box, edges=box.edges[:], cuts=7, use_grid_fill=True)
    for vertex in box.verts:
        vertex.co.x *= 1.2
        vertex.co.y *= 1.2
        vertex.co.z *= THICKNESS
    bmesh.ops.triangulate(box, faces=box.faces[:])
    mesh = bpy.data.meshes.new("Slab")
    box.to_mesh(mesh)
    box.free()
    slab = bpy.data.objects.new("Slab", mesh)
    scene.collection.objects.link(slab)

    # The rim sags 2 cm while the slab rises, so its triangles do not share one displacement.
    slab.shape_key_add(name="Basis")
    sag = slab.shape_key_add(name="Sag")
    for index, vertex in enumerate(mesh.vertices):
        drop = 0.02 * math.cos(vertex.co.x * 2.6) * math.cos(vertex.co.y * 2.6) - 0.02
        sag.data[index].co = vertex.co + Vector((0.0, 0.0, drop))
    height = 0.0
    for frame in range(1, END + 1):
        if START <= frame < START + MOVE:
            height += speed
        slab.location.z = height
        slab.keyframe_insert("location", index=2, frame=frame)
        sag.value = min(max((frame - START + 1) / MOVE, 0.0), 1.0)
        sag.keyframe_insert("value", frame=frame)

    cloth.nedo_obj.role = "CLOTH"
    slab.nedo_obj.role = "COLLIDER"
    return scene, cloth, slab


def run(speed, joint_body_dat, backend):
    from nedo_sim.bridge import get_session

    scene, cloth, slab = build_scene(speed)
    settings = scene.nedo_scene
    settings.backend = backend
    settings.substeps = 4
    settings.iterations = 8
    settings.enable_self_collision = True
    settings.enable_dat = True
    settings.enable_joint_body_dat = joint_body_dat
    settings.bake_mode = "POINT_CACHE"
    settings.bake_start, settings.bake_end = 1, END
    with tempfile.TemporaryDirectory() as folder:
        settings.cache_dir = folder
        assert bpy.ops.nedo.bake_timeline("EXEC_DEFAULT") == {"FINISHED"}
        under, lowest = 0, float("inf")
        for frame in range(1, END + 1):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = cloth.evaluated_get(depsgraph)
            points = np.array([evaluated.matrix_world @ v.co for v in evaluated.data.vertices])
            assert np.all(np.isfinite(points)), (speed, joint_body_dat, frame)
            gap = points[:, 2] - slab.evaluated_get(depsgraph).matrix_world.translation.z
            under = max(under, int(np.count_nonzero(gap < 0.0)))
            lowest = min(lowest, float(gap.min()))
    step = 100.0 * speed / settings.substeps / (THICKNESS / 2)
    print(
        f"[Deforming collider] {speed:.1f} m/frame ({step:.0f} % of the half thickness per substep) | "
        f"Joint Body DAT {joint_body_dat} | {get_session().last_backend} | "
        f"cloth vertices under the slab: {under} of {len(points)} | lowest {lowest * 1000:.1f} mm above its mid-plane",
        flush=True,
    )
    return under


def test_contact_transport():
    """A carried contact turns with its triangle, and a surface that arrives during the substep is found."""
    from nedo_sim.bridge.blender_mesh import ColliderManager

    def query(start, end, point, cull_radius):
        manager = ColliderManager()
        tris = np.arange(len(start), dtype=np.int32).reshape(-1, 3)
        frame = ("Triangle", np.array(start, dtype=np.float32), np.array(end, dtype=np.float32), tris, tris.tolist(), False, None)
        manager._frame_data = [frame]
        points, disp, normals = manager.query(np.array([point], dtype=np.float32), [object()], cull_radius=cull_radius)
        return points[0, 0], disp[0, 0], normals[0, 0]

    # The triangle turns 90 degrees in its own plane; the contact is above its lower edge, tilted outward.
    start = [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    end = [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)]
    point, disp, normal = query(start, end, (-0.02, -0.01, 0.02), 0.05)
    np.testing.assert_allclose(point, (0.0, -0.02, 0.0), atol=1e-6)
    np.testing.assert_allclose(disp, (0.02, -0.02, 0.0), atol=1e-6)
    expected = np.array((0.01, 0.0, 0.02)) / np.linalg.norm((0.01, 0.0, 0.02))
    np.testing.assert_allclose(normal, expected, atol=1e-5)

    # The triangle starts 6 cm below the vertex, outside the 5 cm lookup, and ends 2 cm above it.
    start = [(-1.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, -1.0)]
    end = [(x, 0.08, z) for x, _, z in start]
    point, disp, normal = query(start, end, (0.0, 0.06, 0.0), 0.05)
    np.testing.assert_allclose(point, (0.0, 0.08, 0.0), atol=1e-6)
    np.testing.assert_allclose(disp, (0.0, 0.08, 0.0), atol=1e-6)
    np.testing.assert_allclose(normal, (0.0, 1.0, 0.0), atol=1e-6)

    # The triangle shears: its long edge turns from a diagonal to upright, and the contact is above that edge.
    start = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)]
    end = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.1, 0.0)]
    point, disp, normal = query(start, end, (0.055, 0.055, 0.02), 0.05)
    np.testing.assert_allclose(point, (0.1, 0.05, 0.0), atol=1e-6)
    expected = np.array((0.005, 0.0, 0.02)) / np.linalg.norm((0.005, 0.0, 0.02))
    np.testing.assert_allclose(normal, expected, atol=1e-4)
    assert float(np.dot(np.array((0.099, 0.095, -0.0001)) - point, normal)) < 0.0

    # A sliver is too thin to place a contact on, so its hit is looked up at the end of the substep:
    # it moves with a sliver that translates, and lies on the triangle a sliver opens into.
    start = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1e-9, 0.0)]
    end = [(x, y + 0.01, z) for x, y, z in start]
    point, disp, normal = query(start, end, (0.925, 5e-11, 0.001), 0.05)
    np.testing.assert_allclose(point, (0.925, 0.01, 0.0), atol=1e-6)
    np.testing.assert_allclose(disp, (0.0, 0.01, 0.0), atol=1e-5)
    end = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.1, 0.0)]
    point, disp, normal = query(start, end, (0.5, 0.05, 0.001), 0.06)
    np.testing.assert_allclose(point, (0.5, 0.05, 0.0), atol=1e-6)
    np.testing.assert_allclose(normal, (0.0, 0.0, 1.0), atol=1e-4)

    # A thin triangle that is still resolvable keeps the contact on its own point when only its apex moves.
    start = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 1e-3, 0.0)]
    end = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, 0.101, 0.0)]
    point, disp, normal = query(start, end, (0.5, 1e-3, 0.001), 0.05)
    np.testing.assert_allclose(point, (0.5, 0.101, 0.0), atol=1e-4)

    # A face that slides past 8 cm behind the vertex never comes within the 5 cm lookup: no contact.
    start = [(-1.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, -1.0)]
    end = [(x + 0.1, y, z) for x, y, z in start]
    point, disp, normal = query(start, end, (0.0, -0.08, 0.0), 0.05)
    assert float(point[1]) < -1e5, point
    np.testing.assert_array_equal(disp, (0.0, 0.0, 0.0))
    # The same face also rises 8 cm: the carried point slides out of range, but the surface arrives.
    end = [(x + 0.1, y + 0.08, z) for x, y, z in start]
    point, disp, normal = query(start, end, (0.0, 0.06, 0.0), 0.05)
    np.testing.assert_allclose(point, (0.1, 0.08, 0.0), atol=1e-6)
    np.testing.assert_allclose(normal, (0.0, 1.0, 0.0), atol=1e-6)

    # Two faces of one collider: the nearer one leaves downward while the other rises through the vertex.
    # The departing face's contact gives way to the face that arrives.
    face = [(-1.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, -1.0)]
    at = lambda height: [(x, height, z) for x, _, z in face]
    point, disp, normal = query(at(-0.06) + at(-0.20), at(-0.20) + at(0.02), (0.0, 0.0, 0.0), 0.05)
    np.testing.assert_allclose(point, (0.0, 0.02, 0.0), atol=1e-6)
    np.testing.assert_allclose(normal, (0.0, 1.0, 0.0), atol=1e-6)

    # A vertex 2 cm above a face and 4 cm beyond its edge has a contact beside the triangle, which is not
    # carried. The face slides 20 cm in its own plane, under the vertex: the contact is the end pose's.
    face = [(0.0, 0.0, -1.0), (-2.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    slid = [(x + 0.2, y, z) for x, y, z in face]
    point, disp, normal = query(face, slid, (0.04, 0.02, 0.0), 0.05)
    np.testing.assert_allclose(point, (0.04, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(normal, (0.0, 1.0, 0.0), atol=1e-4)
    # A small face that slides the same way goes under and past the vertex and ends out of range: no contact.
    face = [(0.0, 0.0, -0.05), (-0.1, 0.0, 0.0), (0.0, 0.0, 0.05)]
    slid = [(x + 0.2, y, z) for x, y, z in face]
    point, disp, normal = query(face, slid, (0.04, 0.02, 0.0), 0.05)
    assert float(point[1]) < -1e5, point
    print("[Deforming collider] carried contacts follow turning, shearing and sliver triangles; "
          "arriving surfaces are found, passing ones are not", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path)
    parser.add_argument("--speeds", default="0.1,0.2")
    parser.add_argument("--backend", choices=("AUTO", "NUMPY"), default="AUTO")
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(arguments)
    if args.site is not None:
        sys.path.insert(0, str(args.site.resolve()))

    import nedo_sim

    print(f"Blender {bpy.app.version_string} {bpy.app.build_hash.decode()} | NumPy {np.__version__}", flush=True)
    nedo_sim.register()
    test_contact_transport()
    failures = [
        (speed, joint_body_dat)
        for speed in (float(value) for value in args.speeds.split(","))
        for joint_body_dat in (False, True)
        if run(speed, joint_body_dat, args.backend) > 0
    ]
    assert not failures, failures


if __name__ == "__main__":
    main()
