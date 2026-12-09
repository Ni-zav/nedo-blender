"""Count evaluated and rest-triangulated crossings using the original issue measurement."""
import bpy
from mathutils.bvhtree import BVHTree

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
            tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
            result.append((tree, [[points[index] for index in face] for face in faces]))
    return display, rest



def measure(source_faces):
    display, rest = build_trees(source_faces)
    return {"evaluated_crossings": collision_pairs(display),
            "rest_triangulation_crossings": collision_pairs(rest)}
