"""Blender Mesh <-> NeDO Y-up array conversion, BVH colliders, and Soft-Body tetrahedralizer."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core.geometry import ClothModel, TetModel, build_cloth_model, build_tet_model
from ..core.native_bridge import NativeColliderBvh, get_native_backend


NO_TEAR_FRAME = np.iinfo(np.int32).max
_BAKED_TEAR_ATTR = "nedo_tear_frame"
_BAKED_TEAR_MODIFIER = "NeDO_BakedTearMask"
_PREVIEW_REST_ATTR = ".nedo_preview_rest"
_PREVIEW_POSE_HASH = ".nedo_preview_pose_hash"
_COLLISION_DIAGONAL_ATTR = "nedo_collision_diagonal"
_COLLISION_TRIANGULATION = "NeDO_CollisionTriangulation"
_BAKED_COLLISION_TRIANGULATION = "NeDO_BakedCollisionTriangulation"


def blender_to_nedo(pts_z_up: np.ndarray) -> np.ndarray:
    """Convert Blender Z-up (x, y, z) world coordinates to NeDO Y-up (x, z, -y)."""
    out = np.empty_like(pts_z_up, dtype=np.float32)
    out[..., 0] = pts_z_up[..., 0]
    out[..., 1] = pts_z_up[..., 2]
    out[..., 2] = -pts_z_up[..., 1]
    return out


def nedo_to_blender(pts_y_up: np.ndarray) -> np.ndarray:
    """Convert NeDO Y-up (x, y, z) coordinates back to Blender Z-up (x, -z, y)."""
    out = np.empty_like(pts_y_up, dtype=np.float32)
    out[..., 0] = pts_y_up[..., 0]
    out[..., 1] = -pts_y_up[..., 2]
    out[..., 2] = pts_y_up[..., 1]
    return out


def _get_world_verts_z_up(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    n = len(mesh.vertices)
    local = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local)
    local = local.reshape(n, 3)
    mat = np.array(obj.matrix_world, dtype=np.float32)
    return (local @ mat[:3, :3].T) + mat[:3, 3]


def _get_world_verts_from_mesh(mesh: bpy.types.Mesh, matrix_world) -> np.ndarray:
    n = len(mesh.vertices)
    local = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local)
    local = local.reshape(n, 3)
    mat = np.array(matrix_world, dtype=np.float32)
    return (local @ mat[:3, :3].T) + mat[:3, 3]


def _get_pin_mask(obj: bpy.types.Object, vg_name: str, num_verts: int) -> np.ndarray:
    pinned = np.zeros(num_verts, dtype=bool)
    if not vg_name or vg_name not in obj.vertex_groups:
        return pinned
    vg_idx = obj.vertex_groups[vg_name].index
    mesh = obj.data
    for v in mesh.vertices:
        for g in v.groups:
            if g.group == vg_idx and g.weight >= 0.5:
                pinned[v.index] = True
                break
    return pinned


def _get_vertex_group_weights(
    obj: bpy.types.Object, vg_name: str, num_verts: int, min_scale: float = 0.1
) -> np.ndarray | None:
    """Read Vertex Group weights [0..1] mapped to [min_scale..1.0], or None if unset."""
    if not vg_name or vg_name not in obj.vertex_groups:
        return None
    vg_idx = obj.vertex_groups[vg_name].index
    weights = np.zeros(num_verts, dtype=np.float32)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == vg_idx:
                weights[v.index] = float(g.weight)
                break
    lo = float(np.clip(min_scale, 0.01, 1.0))
    return (lo + (1.0 - lo) * np.clip(weights, 0.0, 1.0)).astype(np.float32)


def extract_tri_to_poly(obj: bpy.types.Object) -> np.ndarray:
    """Return mapping (n_tris,) from Blender loop_triangles index to polygon index."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    tri_poly = np.empty(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", tri_poly)
    return tri_poly


def extract_cloth_from_object(
    obj: bpy.types.Object,
    pin_group: str = "",
    filter_rings: int = 2,
    preserve_rest_angles: bool = False,
    density_group: str = "",
    stiffness_group: str = "",
    bending_group: str = "",
    weight_min_scale: float = 0.1,
    use_morton: bool = False,
    freeze_pins: bool = True,
) -> tuple[ClothModel, np.ndarray]:
    """Extract a NeDO ClothModel (Y-up) and original local rest coords (Z-up) from a Blender Mesh."""
    mesh = obj.data
    mesh.calc_loop_triangles()

    n_verts = len(mesh.vertices)
    local_rest = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local_rest)
    local_rest = local_rest.reshape(n_verts, 3)

    world_z = _get_world_verts_z_up(obj)
    rest_y = blender_to_nedo(world_z)

    n_tris = len(mesh.loop_triangles)
    tri_verts = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_verts)
    faces = tri_verts.reshape(n_tris, 3)

    # Detect loose edges (Blender Cloth Sewing convention!) -> NeDO stitch constraints
    used_edges = set()
    for a, b, c in faces.tolist():
        used_edges.add((a, b) if a < b else (b, a))
        used_edges.add((b, c) if b < c else (c, b))
        used_edges.add((c, a) if c < a else (a, c))

    stitch_rows = []
    for e in mesh.edges:
        u, v = e.vertices[0], e.vertices[1]
        key = (u, v) if u < v else (v, u)
        if key not in used_edges:
            # Point-to-point stitch: i=u, j=v, k=v, ratio=0 -> pulls x[u] toward x[v]
            stitch_rows.append((u, v, v))

    stitches = None
    if stitch_rows:
        s_idx = np.array(stitch_rows, dtype=np.int32)
        s_rat = np.zeros(len(stitch_rows), dtype=np.float32)
        stitches = (s_idx, s_rat)

    pinned = _get_pin_mask(obj, pin_group, n_verts) if freeze_pins else np.zeros(n_verts, dtype=bool)
    density_scale = _get_vertex_group_weights(obj, density_group, n_verts, weight_min_scale)
    stiff_v = _get_vertex_group_weights(obj, stiffness_group, n_verts, weight_min_scale)
    bend_v = _get_vertex_group_weights(obj, bending_group, n_verts, weight_min_scale)
    face_stiff = (
        ((stiff_v[faces[:, 0]] + stiff_v[faces[:, 1]] + stiff_v[faces[:, 2]]) / 3.0).astype(np.float32)
        if stiff_v is not None and len(faces) > 0
        else None
    )

    model = build_cloth_model(
        rest_y,
        faces,
        pinned=pinned,
        stitches=stitches,
        filter_rings=filter_rings,
        preserve_rest_angles=preserve_rest_angles,
        vertex_density_scale=density_scale,
        face_tri_ke_scale=face_stiff,
        face_tri_ka_scale=face_stiff,
        vertex_bending_scale=bend_v,
        use_morton=use_morton,
    )
    return model, local_rest


def extract_merged_cloth_from_objects(
    objs: list[bpy.types.Object],
    filter_rings: int = 2,
) -> tuple[ClothModel, list[tuple[str, int, int, np.ndarray]]]:
    """Merge multiple CLOTH objects into a single unified ClothModel for penetration-free multi-layer sim.

    Returns (merged_model, slices) where each slice is (obj_name, v_start, v_end, local_rest).
    """
    rest_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    pin_parts: list[np.ndarray] = []
    stitch_idx_parts: list[np.ndarray] = []
    stitch_rat_parts: list[np.ndarray] = []
    slices: list[tuple[str, int, int, np.ndarray]] = []

    v_offset = 0
    for obj in objs:
        mesh = obj.data
        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        local_rest = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", local_rest)
        local_rest = local_rest.reshape(n_verts, 3)

        world_z = _get_world_verts_z_up(obj)
        rest_y = blender_to_nedo(world_z)

        n_tris = len(mesh.loop_triangles)
        tri_verts = np.empty(n_tris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri_verts)
        faces = tri_verts.reshape(n_tris, 3)

        used_edges = set()
        for a, b, c in faces.tolist():
            used_edges.add((a, b) if a < b else (b, a))
            used_edges.add((b, c) if b < c else (c, b))
            used_edges.add((c, a) if c < a else (a, c))
        for e in mesh.edges:
            u, v = e.vertices[0], e.vertices[1]
            key = (u, v) if u < v else (v, u)
            if key not in used_edges:
                stitch_idx_parts.append(np.array([[u + v_offset, v + v_offset, v + v_offset]], dtype=np.int32))
                stitch_rat_parts.append(np.zeros(1, dtype=np.float32))

        pinned = _get_pin_mask(obj, obj.nedo_obj.pin_group, n_verts)
        rest_parts.append(rest_y)
        face_parts.append(faces + v_offset)
        pin_parts.append(pinned)
        slices.append((obj.name, v_offset, v_offset + n_verts, local_rest))
        v_offset += n_verts

    all_rest = np.concatenate(rest_parts, axis=0)
    all_faces = np.concatenate(face_parts, axis=0)
    all_pinned = np.concatenate(pin_parts, axis=0)
    stitches = None
    if stitch_idx_parts:
        stitches = (np.concatenate(stitch_idx_parts, axis=0), np.concatenate(stitch_rat_parts, axis=0))

    model = build_cloth_model(
        all_rest,
        all_faces,
        pinned=all_pinned,
        stitches=stitches,
        filter_rings=filter_rings,
    )
    return model, slices


def _surface_weights_to_tets(
    orig_y: np.ndarray,
    tet_rest: np.ndarray,
    tets_arr: np.ndarray,
    skin_tets: np.ndarray,
    skin_weights: np.ndarray,
    orig_scales: np.ndarray | None,
) -> np.ndarray | None:
    if orig_scales is None:
        return None
    n_nodes = len(tet_rest)
    acc = np.zeros(n_nodes, dtype=np.float64)
    wsum = np.zeros(n_nodes, dtype=np.float64)
    w_abs = np.abs(skin_weights)
    for c in range(4):
        np.add.at(acc, skin_tets[:, c], orig_scales * w_abs[:, c])
        np.add.at(wsum, skin_tets[:, c], w_abs[:, c])
    has = wsum > 1e-8
    node_scale = np.ones(n_nodes, dtype=np.float32)
    node_scale[has] = (acc[has] / wsum[has]).astype(np.float32)
    missing = np.nonzero(~has)[0]
    if len(missing) > 0 and len(orig_y) > 0:
        d2 = np.sum((tet_rest[missing, None, :] - orig_y[None, :, :]) ** 2, axis=-1)
        node_scale[missing] = orig_scales[np.argmin(d2, axis=1)]
    return node_scale[tets_arr].mean(axis=1).astype(np.float32)


def extract_softbody_from_object(
    obj: bpy.types.Object,
    pin_group: str = "",
    resolution: int = 6,
    filter_rings: int = 2,
    density_group: str = "",
    stiffness_group: str = "",
    weight_min_scale: float = 0.1,
    freeze_pins: bool = True,
) -> tuple[TetModel, np.ndarray]:
    """Generate a volumetric tetrahedral cage around a Blender Mesh + barycentric skinning weights.

    Any mesh (cube, sphere, Suzanne, prop) is converted into a 5-tet-per-voxel cage that
    deforms smoothly under NeDO's 3D Stable Neo-Hookean elasticity, and skins back to the
    original Blender mesh vertices without altering its topology.
    """
    mesh = obj.data
    n_orig = len(mesh.vertices)
    local_rest = np.empty(n_orig * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local_rest)
    local_rest = local_rest.reshape(n_orig, 3)

    world_z = _get_world_verts_z_up(obj)
    orig_y = blender_to_nedo(world_z)

    lo = orig_y.min(axis=0)
    hi = orig_y.max(axis=0)
    span = np.maximum(hi - lo, 1e-3)
    pad = span * 0.04
    lo = lo - pad
    hi = hi + pad
    span = hi - lo

    res = max(2, min(int(resolution), 14))
    max_span = float(span.max())
    nx = max(2, int(round(res * span[0] / max_span)))
    ny = max(2, int(round(res * span[1] / max_span)))
    nz = max(2, int(round(res * span[2] / max_span)))

    xs = np.linspace(lo[0], hi[0], nx + 1, dtype=np.float32)
    ys = np.linspace(lo[1], hi[1], ny + 1, dtype=np.float32)
    zs = np.linspace(lo[2], hi[2], nz + 1, dtype=np.float32)

    # Determine occupied cells (any cell containing a surface vertex or inside the mesh)
    # Build BVH in Y-up space for fast occupancy query
    mesh.calc_loop_triangles()
    tri_idx = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_idx)
    tri_idx = tri_idx.reshape(-1, 3)
    bvh = BVHTree.FromPolygons([Vector(p) for p in orig_y], tri_idx.tolist())
    diag_half = 0.75 * float(np.linalg.norm([
        (hi[0] - lo[0]) / nx, (hi[1] - lo[1]) / ny, (hi[2] - lo[2]) / nz
    ]))

    occupied = np.zeros((nx, ny, nz), dtype=bool)
    # Mark cells containing original vertices
    gx = np.clip(((orig_y[:, 0] - lo[0]) / span[0] * nx).astype(np.int32), 0, nx - 1)
    gy = np.clip(((orig_y[:, 1] - lo[1]) / span[1] * ny).astype(np.int32), 0, ny - 1)
    gz = np.clip(((orig_y[:, 2] - lo[2]) / span[2] * nz).astype(np.int32), 0, nz - 1)
    occupied[gx, gy, gz] = True

    # Also mark interior cells via BVH proximity / ray parity
    ray_dir = Vector((0.37139, 0.55709, 0.74278))
    for ix in range(nx):
        cx = 0.5 * (xs[ix] + xs[ix + 1])
        for iy in range(ny):
            cy = 0.5 * (ys[iy] + ys[iy + 1])
            for iz in range(nz):
                if occupied[ix, iy, iz]:
                    continue
                cz = 0.5 * (zs[iz] + zs[iz + 1])
                pt = Vector((cx, cy, cz))
                loc, _nrm, _idx, dist = bvh.find_nearest(pt)
                if loc is not None and dist <= diag_half:
                    occupied[ix, iy, iz] = True
                else:
                    # Odd-even raycast inside test
                    hits = 0
                    origin = pt
                    for _ in range(16):
                        h_loc, _hn, _hi, _hd = bvh.ray_cast(origin, ray_dir)
                        if h_loc is None:
                            break
                        hits += 1
                        origin = h_loc + ray_dir * 1e-4
                    if hits % 2 == 1:
                        occupied[ix, iy, iz] = True

    # Compact active grid nodes and emit 5-tet decomposition per occupied voxel
    node_map: dict[tuple[int, int, int], int] = {}
    tet_verts_list: list[tuple[float, float, float]] = []
    tets_list: list[tuple[int, int, int, int]] = []
    cell_tets: dict[tuple[int, int, int], list[int]] = {}

    def get_node(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = node_map.get(key)
        if idx is None:
            idx = len(tet_verts_list)
            node_map[key] = idx
            tet_verts_list.append((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return idx

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if not occupied[ix, iy, iz]:
                    continue
                c000 = get_node(ix, iy, iz)
                c100 = get_node(ix + 1, iy, iz)
                c010 = get_node(ix, iy + 1, iz)
                c110 = get_node(ix + 1, iy + 1, iz)
                c001 = get_node(ix, iy, iz + 1)
                c101 = get_node(ix + 1, iy, iz + 1)
                c011 = get_node(ix, iy + 1, iz + 1)
                c111 = get_node(ix + 1, iy + 1, iz + 1)

                # Alternating parity 5-tet decomposition ensures conforming shared faces!
                if (ix + iy + iz) % 2 == 0:
                    five = [
                        (c000, c100, c110, c101),
                        (c000, c110, c010, c011),
                        (c000, c101, c001, c011),
                        (c110, c101, c111, c011),
                        (c000, c110, c101, c011),
                    ]
                else:
                    five = [
                        (c100, c110, c010, c111),
                        (c000, c100, c010, c001),
                        (c100, c101, c001, c111),
                        (c010, c001, c011, c111),
                        (c100, c010, c001, c111),
                    ]
                base_t = len(tets_list)
                tets_list.extend(five)
                cell_tets[(ix, iy, iz)] = list(range(base_t, base_t + 5))

    tet_rest = np.array(tet_verts_list, dtype=np.float32)
    tets_arr = np.array(tets_list, dtype=np.int32)

    # Compute barycentric skinning weights from each original surface vertex to its enclosing tet
    skin_tets = np.empty((n_orig, 4), dtype=np.int32)
    skin_weights = np.empty((n_orig, 4), dtype=np.float32)

    for v_i in range(n_orig):
        p = orig_y[v_i]
        candidates = cell_tets.get((int(gx[v_i]), int(gy[v_i]), int(gz[v_i])), [])
        best_t = candidates[0] if candidates else 0
        best_w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        best_min = -1e9
        for t_id in candidates:
            t_idx = tets_arr[t_id]
            p0, p1, p2, p3 = tet_rest[t_idx].astype(np.float64)
            m = np.column_stack([p1 - p0, p2 - p0, p3 - p0])
            try:
                uvw = np.linalg.solve(m, p.astype(np.float64) - p0)
                w = np.array([1.0 - uvw[0] - uvw[1] - uvw[2], uvw[0], uvw[1], uvw[2]])
                mn = float(w.min())
                if mn > best_min:
                    best_min = mn
                    best_t = t_id
                    best_w = w
            except np.linalg.LinAlgError:
                continue
        skin_tets[v_i] = tets_arr[best_t]
        skin_weights[v_i] = best_w.astype(np.float32)

    # Transfer pin vertex group to nearest tet cage vertices
    orig_pinned = _get_pin_mask(obj, pin_group, n_orig)
    tet_pinned = np.zeros(len(tet_rest), dtype=bool)
    if freeze_pins and np.any(orig_pinned):
        pinned_tet_nodes = skin_tets[orig_pinned].ravel()
        tet_pinned[pinned_tet_nodes] = True

    dens_orig = _get_vertex_group_weights(obj, density_group, n_orig, weight_min_scale)
    stiff_orig = _get_vertex_group_weights(obj, stiffness_group, n_orig, weight_min_scale)
    tet_dens_scale = _surface_weights_to_tets(orig_y, tet_rest, tets_arr, skin_tets, skin_weights, dens_orig)
    tet_stiff_scale = _surface_weights_to_tets(orig_y, tet_rest, tets_arr, skin_tets, skin_weights, stiff_orig)

    model = build_tet_model(
        tet_rest,
        tets_arr,
        pinned=tet_pinned,
        filter_rings=filter_rings,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        tet_density_scale=tet_dens_scale,
        tet_stiffness_scale=tet_stiff_scale,
    )
    return model, local_rest


def extract_cloth_pin_indices(
    obj: bpy.types.Object, model: ClothModel, pin_group: str
) -> np.ndarray:
    """Return ClothModel vertex indices mapped to vertices in pin_group (Morton-safe)."""
    if not pin_group:
        return np.empty(0, dtype=np.int32)
    mask = _get_pin_mask(obj, pin_group, len(obj.data.vertices))
    if not np.any(mask):
        return np.empty(0, dtype=np.int32)
    orig_ids = np.nonzero(mask)[0].astype(np.int32)
    if model.vertex_inv_perm is not None:
        return np.sort(model.vertex_inv_perm[orig_ids]).astype(np.int32)
    return orig_ids


def extract_softbody_pin_node_indices(
    obj: bpy.types.Object, model: TetModel, pin_group: str
) -> np.ndarray:
    """Return unique tet cage node indices mapped to vertices in pin_group."""
    if not pin_group or model.skin_tets is None:
        return np.empty(0, dtype=np.int32)
    mask = _get_pin_mask(obj, pin_group, len(model.skin_tets))
    if not np.any(mask):
        return np.empty(0, dtype=np.int32)
    return np.unique(model.skin_tets[mask].ravel()).astype(np.int32)


def positions_to_local_z_up(
    obj: bpy.types.Object,
    positions_y_up: np.ndarray,
    model: ClothModel | TetModel,
) -> np.ndarray:
    """Convert simulated NeDO Y-up positions to object-local Blender Z-up coordinates."""
    if isinstance(model, TetModel) and model.skin_tets is not None and model.skin_weights is not None:
        surf_y = np.sum(positions_y_up[model.skin_tets] * model.skin_weights[..., None], axis=1)
    elif isinstance(model, ClothModel) and model.vertex_inv_perm is not None:
        surf_y = positions_y_up[model.vertex_inv_perm]
    else:
        surf_y = positions_y_up

    world_z = nedo_to_blender(surf_y)
    mat_inv = np.array(obj.matrix_world.inverted_safe(), dtype=np.float32)
    return np.ascontiguousarray((world_z @ mat_inv[:3, :3].T) + mat_inv[:3, 3], dtype=np.float32)


_PREVIEW_POSITIONS = ".nedo_preview_positions"
_PREVIEW_MODIFIER = "NeDO_ShapePreview"


def _show_preview_positions(obj, positions):
    """Override evaluated shape keys at the same stack position as a point cache."""
    mesh = obj.data
    attr = mesh.attributes.get(_PREVIEW_POSITIONS)
    if attr is None:
        attr = mesh.attributes.new(_PREVIEW_POSITIONS, "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", positions.ravel())
    if obj.modifiers.get(_PREVIEW_MODIFIER) is not None:
        return
    group = bpy.data.node_groups.get(_PREVIEW_MODIFIER)
    if group is None:
        group = bpy.data.node_groups.new(_PREVIEW_MODIFIER, "GeometryNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            group.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        source = group.nodes.new("NodeGroupInput")
        output = group.nodes.new("NodeGroupOutput")
        attribute = group.nodes.new("GeometryNodeInputNamedAttribute")
        attribute.data_type = "FLOAT_VECTOR"
        attribute.inputs["Name"].default_value = _PREVIEW_POSITIONS
        position = group.nodes.new("GeometryNodeSetPosition")
        group.links.new(source.outputs["Geometry"], position.inputs["Geometry"])
        group.links.new(attribute.outputs["Attribute"], position.inputs["Position"])
        group.links.new(position.outputs["Geometry"], output.inputs["Geometry"])
    modifier = obj.modifiers.new(_PREVIEW_MODIFIER, "NODES")
    modifier.node_group = group
    obj.modifiers.move(obj.modifiers.find(modifier.name), 0)


def apply_positions_to_object(
    obj: bpy.types.Object,
    positions_y_up: np.ndarray,
    model: ClothModel | TetModel,
    *,
    preview_rest: np.ndarray | None = None,
) -> None:
    """Write simulated NeDO Y-up positions back to Blender object's mesh (fast bulk foreach_set)."""
    local_z = positions_to_local_z_up(obj, positions_y_up, model)
    mesh = obj.data
    if len(local_z) == len(mesh.vertices):
        if preview_rest is not None and len(preview_rest) == len(local_z):
            if mesh.attributes.get(_PREVIEW_REST_ATTR) is None:
                attr = mesh.attributes.new(_PREVIEW_REST_ATTR, "FLOAT_VECTOR", "POINT")
                attr.data.foreach_set("vector", preview_rest.ravel())
            mesh[_PREVIEW_POSE_HASH] = hashlib.blake2b(local_z, digest_size=16).hexdigest()
        if mesh.shape_keys is not None and preview_rest is not None:
            _show_preview_positions(obj, local_z)
        mesh.vertices.foreach_set("co", local_z.ravel())
        mesh.update()


def restore_preview_rest(obj: bpy.types.Object) -> bool:
    """Clear the saved preview, restoring its rest coordinates if the mesh is unedited."""
    mesh = obj.data
    modifier = obj.modifiers.get(_PREVIEW_MODIFIER)
    if modifier is not None:
        obj.modifiers.remove(modifier)
    positions = mesh.attributes.get(_PREVIEW_POSITIONS)
    if positions is not None:
        mesh.attributes.remove(positions)
    attr = mesh.attributes.get(_PREVIEW_REST_ATTR)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_VECTOR":
        return False
    coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    preview_hash = mesh.get(_PREVIEW_POSE_HASH)
    if preview_hash is not None:
        mesh.vertices.foreach_get("co", coords)
        del mesh[_PREVIEW_POSE_HASH]
    if preview_hash is None or hashlib.blake2b(coords, digest_size=16).hexdigest() == preview_hash:
        attr.data.foreach_get("vector", coords)
        mesh.vertices.foreach_set("co", coords)
    mesh.attributes.remove(attr)
    mesh.update()
    return True


def _tri_barycentric(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, p - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return np.array([u, v, w], dtype=np.float32)


def _tri_frame(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    e1 = b - a
    n1 = float(np.linalg.norm(e1))
    t1 = e1 / n1 if n1 > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    nrm = np.cross(e1, c - a)
    nn = float(np.linalg.norm(nrm))
    n_hat = nrm / nn if nn > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    t2 = np.cross(n_hat, t1)
    return np.stack([t1, t2, n_hat], axis=1).astype(np.float32)  # columns: basis vectors


@dataclass
class PinBinding:
    """Evaluates animated pin/attachment targets (rigid transform, same-topo target, or Armature surface bind)."""
    pin_indices: np.ndarray                  # (P,) int32 in model index space
    mode: str                                # "RIGID" | "DIRECT_TARGET" | "SURFACE_TARGET"
    target_obj_name: str = ""
    init_world_inv: np.ndarray | None = None
    orig_vert_ids: np.ndarray | None = None  # for Cloth RIGID / DIRECT_TARGET
    bind_tris: np.ndarray | None = None      # (P, 3) int32 vertex ids on target_obj
    bind_bary: np.ndarray | None = None      # (P, 3) float32
    bind_local_off: np.ndarray | None = None # (P, 3) float32 offset in triangle frame
    prev_target_verts_z: np.ndarray | None = None
    curr_target_verts_z: np.ndarray | None = None

    @classmethod
    def build(
        cls,
        obj: bpy.types.Object,
        model: ClothModel | TetModel,
        pin_indices: np.ndarray,
        depsgraph: bpy.types.Depsgraph | None = None,
    ) -> "PinBinding":
        init_inv = np.array(obj.matrix_world.inverted_safe(), dtype=np.float32)
        orig_ids = (
            model.vertex_perm[pin_indices]
            if isinstance(model, ClothModel) and model.vertex_perm is not None
            else pin_indices
        )
        t_obj = getattr(obj.nedo_obj, "pin_target_object", None)
        if len(pin_indices) == 0 or t_obj is None or t_obj.type != "MESH":
            return cls(pin_indices=pin_indices, mode="RIGID", init_world_inv=init_inv, orig_vert_ids=orig_ids)

        eval_t = t_obj.evaluated_get(depsgraph) if depsgraph is not None else t_obj
        eval_mesh = eval_t.to_mesh()
        try:
            eval_mesh.calc_loop_triangles()
            t_verts_z = _get_world_verts_from_mesh(eval_mesh, eval_t.matrix_world)
            n_t = len(t_verts_z)
            n_tris = len(eval_mesh.loop_triangles)
            tris = np.empty(n_tris * 3, dtype=np.int32)
            eval_mesh.loop_triangles.foreach_get("vertices", tris)
            tris = tris.reshape(n_tris, 3)
        finally:
            eval_t.to_mesh_clear()

        # Same-topology fast path for Cloth
        if not isinstance(model, TetModel) and n_t == len(obj.data.vertices):
            return cls(
                pin_indices=pin_indices,
                mode="DIRECT_TARGET",
                target_obj_name=t_obj.name,
                orig_vert_ids=orig_ids,
                prev_target_verts_z=t_verts_z.copy(),
                curr_target_verts_z=t_verts_z.copy(),
            )

        if len(tris) == 0:
            return cls(pin_indices=pin_indices, mode="RIGID", init_world_inv=init_inv, orig_vert_ids=orig_ids)

        # General Armature / Deformer surface-binding path via BVHTree
        bvh = BVHTree.FromPolygons([Vector(p) for p in t_verts_z], tris.tolist())
        pin_world_z = nedo_to_blender(model.rest[pin_indices])
        p_count = len(pin_indices)
        bind_tris = np.empty((p_count, 3), dtype=np.int32)
        bind_bary = np.empty((p_count, 3), dtype=np.float32)
        bind_off = np.empty((p_count, 3), dtype=np.float32)

        for i in range(p_count):
            pz = pin_world_z[i]
            loc, _nrm, f_idx, _dist = bvh.find_nearest(Vector(pz))
            if loc is None or f_idx is None:
                f_idx = 0
                loc_np = t_verts_z[tris[0, 0]]
            else:
                loc_np = np.array([loc.x, loc.y, loc.z], dtype=np.float32)
            tri = tris[f_idx]
            a, b, c = t_verts_z[tri[0]], t_verts_z[tri[1]], t_verts_z[tri[2]]
            bary = _tri_barycentric(loc_np, a, b, c)
            frame = _tri_frame(a, b, c)
            bind_tris[i] = tri
            bind_bary[i] = bary
            bind_off[i] = frame.T @ (pz - loc_np)

        return cls(
            pin_indices=pin_indices,
            mode="SURFACE_TARGET",
            target_obj_name=t_obj.name,
            init_world_inv=init_inv,
            orig_vert_ids=orig_ids,
            bind_tris=bind_tris,
            bind_bary=bind_bary,
            bind_local_off=bind_off,
            prev_target_verts_z=t_verts_z.copy(),
            curr_target_verts_z=t_verts_z.copy(),
        )

    def begin_frame(self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph | None) -> None:
        if self.mode == "RIGID" or not self.target_obj_name:
            return
        t_obj = scene.objects.get(self.target_obj_name)
        if t_obj is None or t_obj.type != "MESH":
            return
        eval_t = t_obj.evaluated_get(depsgraph) if depsgraph is not None else t_obj
        eval_mesh = eval_t.to_mesh()
        try:
            verts_z = _get_world_verts_from_mesh(eval_mesh, eval_t.matrix_world)
        finally:
            eval_t.to_mesh_clear()
        if self.curr_target_verts_z is not None and self.curr_target_verts_z.shape == verts_z.shape:
            self.prev_target_verts_z = self.curr_target_verts_z
            self.curr_target_verts_z = verts_z
        else:
            self.prev_target_verts_z = verts_z.copy()
            self.curr_target_verts_z = verts_z

    def evaluate(
        self,
        obj: bpy.types.Object,
        local_rest: np.ndarray,
        model: ClothModel | TetModel,
        substep_alpha: float = 1.0,
    ) -> np.ndarray | None:
        if len(self.pin_indices) == 0:
            return None
        if self.mode == "DIRECT_TARGET" and self.curr_target_verts_z is not None:
            pv = self.prev_target_verts_z if self.prev_target_verts_z is not None else self.curr_target_verts_z
            tv = pv + np.float32(substep_alpha) * (self.curr_target_verts_z - pv)
            return blender_to_nedo(tv[self.orig_vert_ids])
        if (
            self.mode == "SURFACE_TARGET"
            and self.curr_target_verts_z is not None
            and self.bind_tris is not None
            and self.bind_bary is not None
            and self.bind_local_off is not None
        ):
            pv = self.prev_target_verts_z if self.prev_target_verts_z is not None else self.curr_target_verts_z
            tv = pv + np.float32(substep_alpha) * (self.curr_target_verts_z - pv)
            a = tv[self.bind_tris[:, 0]]
            b = tv[self.bind_tris[:, 1]]
            c = tv[self.bind_tris[:, 2]]
            base = (
                self.bind_bary[:, 0:1] * a
                + self.bind_bary[:, 1:2] * b
                + self.bind_bary[:, 2:3] * c
            )
            out_z = np.empty_like(base)
            for i in range(len(base)):
                frame = _tri_frame(a[i], b[i], c[i])
                out_z[i] = base[i] + frame @ self.bind_local_off[i]
            return blender_to_nedo(out_z)

        return evaluate_pin_targets(
            obj, local_rest, model, self.pin_indices, init_matrix_world_inv=self.init_world_inv
        )


def evaluate_pin_targets(
    obj: bpy.types.Object,
    local_rest: np.ndarray,
    model: ClothModel | TetModel,
    pin_indices: np.ndarray,
    init_matrix_world_inv: np.ndarray | None = None,
) -> np.ndarray | None:
    """Evaluate current world-space Y-up targets for pinned vertices (follows object transform)."""
    if len(pin_indices) == 0:
        return None
    mat = np.array(obj.matrix_world, dtype=np.float32)
    if isinstance(model, TetModel):
        if init_matrix_world_inv is None:
            return model.rest[pin_indices].copy()
        world_init_z = nedo_to_blender(model.rest[pin_indices])
        local_z = (world_init_z @ init_matrix_world_inv[:3, :3].T) + init_matrix_world_inv[:3, 3]
        world_z = (local_z @ mat[:3, :3].T) + mat[:3, 3]
        return blender_to_nedo(world_z)
    orig_ids = model.vertex_perm[pin_indices] if model.vertex_perm is not None else pin_indices
    world_z = (local_rest[orig_ids] @ mat[:3, :3].T) + mat[:3, 3]
    return blender_to_nedo(world_z)


def torn_polygon_mask(
    num_polygons: int,
    active_faces: np.ndarray,
    tri_to_poly: np.ndarray,
    face_perm: np.ndarray | None = None,
) -> np.ndarray | None:
    """Map inactive solver triangles to Blender polygons in base mesh order."""
    if num_polygons == 0 or len(tri_to_poly) != len(active_faces):
        return None
    if face_perm is not None:
        tri_to_poly = tri_to_poly[face_perm]
    torn = np.zeros(num_polygons, dtype=bool)
    torn[tri_to_poly[~active_faces]] = True
    return torn


def _face_attribute(mesh: bpy.types.Mesh, name: str, data_type: str):
    attr = mesh.attributes.get(name)
    if attr is None or attr.domain != "FACE" or attr.data_type != data_type:
        if attr is not None:
            mesh.attributes.remove(attr)
        attr = mesh.attributes.new(name=name, type=data_type, domain="FACE")
    return attr


def _collision_triangulation_group():
    name = f"{_COLLISION_TRIANGULATION}_Tree"
    group = bpy.data.node_groups.get(name)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    geometry = group.nodes.new("NodeGroupInput").outputs["Geometry"]
    output = group.nodes.new("NodeGroupOutput")
    attribute = group.nodes.new("GeometryNodeInputNamedAttribute")
    attribute.data_type = "INT"
    attribute.inputs["Name"].default_value = _COLLISION_DIAGONAL_ATTR
    diagonal = next(s for s in attribute.outputs if s.enabled and s.name == "Attribute")
    for value, method, label in ((1, "FIXED", "Fixed"), (2, "FIXED_ALTERNATE", "Fixed Alternate")):
        compare = group.nodes.new("FunctionNodeCompare")
        compare.data_type = "INT"
        compare.operation = "EQUAL"
        compare_a, compare_b = (s for s in compare.inputs if s.enabled)
        group.links.new(diagonal, compare_a)
        compare_b.default_value = value

        triangulate = group.nodes.new("GeometryNodeTriangulate")
        if "Quad Method" in triangulate.inputs:
            triangulate.inputs["Quad Method"].default_value = label
        else:
            triangulate.quad_method = method
        group.links.new(geometry, triangulate.inputs["Mesh"])
        group.links.new(compare.outputs["Result"], triangulate.inputs["Selection"])
        geometry = triangulate.outputs["Mesh"]
    group.links.new(geometry, output.inputs["Geometry"])
    return group


def collision_diagonals(mesh: bpy.types.Mesh) -> np.ndarray | None:
    """Record the rest diagonal of each quad in mesh polygon order."""
    quads = {p.index: tuple(p.vertices) for p in mesh.polygons if p.loop_total == 4}
    if not quads:
        return None
    mesh.calc_loop_triangles()
    diagonals = np.zeros(len(mesh.polygons), dtype=np.int32)
    for triangle in mesh.loop_triangles:
        quad = quads.get(triangle.polygon_index)
        if quad is not None:
            fixed = quad[0] in triangle.vertices and quad[2] in triangle.vertices
            diagonals[triangle.polygon_index] = 1 if fixed else 2
    return diagonals


def set_collision_triangulation(obj: bpy.types.Object, diagonals: np.ndarray | None = None) -> None:
    """Use the rest mesh's quad diagonals in evaluated geometry during simulation."""
    mesh = obj.data
    if diagonals is None:
        diagonals = collision_diagonals(mesh)
    if diagonals is None:
        remove_collision_triangulation(obj)
        remove_collision_triangulation(obj, baked=True)
        return

    if mesh.users > 1:
        obj.data = mesh.copy()
        mesh = obj.data
    _face_attribute(mesh, _COLLISION_DIAGONAL_ATTR, "INT").data.foreach_set("value", diagonals)
    modifier = obj.modifiers.get(_COLLISION_TRIANGULATION)
    if modifier is None:
        modifier = obj.modifiers.get(_BAKED_COLLISION_TRIANGULATION)
        if modifier is None:
            modifier = obj.modifiers.new(name=_COLLISION_TRIANGULATION, type="NODES")
            modifier.node_group = _collision_triangulation_group()
        else:
            modifier.name = _COLLISION_TRIANGULATION
    index = obj.modifiers.find(modifier.name)
    target = max(obj.modifiers.find("NeDO_Cache"), obj.modifiers.find(_BAKED_TEAR_MODIFIER)) + 1
    if index < target:
        target -= 1
    if index != target:
        obj.modifiers.move(index, target)
    mesh.update()


def mark_baked_collision_triangulation(obj: bpy.types.Object) -> None:
    modifier = obj.modifiers.get(_COLLISION_TRIANGULATION)
    if modifier is not None:
        modifier.name = _BAKED_COLLISION_TRIANGULATION


def remove_collision_triangulation(obj: bpy.types.Object, *, baked: bool = False) -> bool:
    name = _BAKED_COLLISION_TRIANGULATION if baked else _COLLISION_TRIANGULATION
    modifier = obj.modifiers.get(name)
    if modifier is None:
        return False
    obj.modifiers.remove(modifier)
    attribute = obj.data.attributes.get(_COLLISION_DIAGONAL_ATTR)
    if attribute is not None:
        obj.data.attributes.remove(attribute)
    return True


def _tear_mask_modifier(obj: bpy.types.Object, name: str, attr_name: str, *, baked: bool):
    mod = obj.modifiers.get(name)
    if mod is None or mod.type != "NODES":
        mod = obj.modifiers.new(name=name, type="NODES")
    if mod.node_group is None:
        group_name = f"{name}_Tree"
        ng = bpy.data.node_groups.get(group_name)
        if ng is None:
            ng = bpy.data.node_groups.new(group_name, "GeometryNodeTree")
            ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
            gin = ng.nodes.new("NodeGroupInput")
            gout = ng.nodes.new("NodeGroupOutput")
            del_n = ng.nodes.new("GeometryNodeDeleteGeometry")
            del_n.domain = "FACE"
            del_n.mode = "ALL"
            attr_n = ng.nodes.new("GeometryNodeInputNamedAttribute")
            attr_n.data_type = "INT" if baked else "BOOLEAN"
            attr_n.inputs["Name"].default_value = attr_name
            ng.links.new(gin.outputs["Geometry"], del_n.inputs["Geometry"])
            selection = next(o for o in attr_n.outputs if o.enabled and o.name == "Attribute")
            if baked:
                time_n = ng.nodes.new("GeometryNodeInputSceneTime")
                compare = ng.nodes.new("FunctionNodeCompare")
                compare.data_type = "FLOAT"
                compare.operation = "GREATER_EQUAL"
                ng.links.new(time_n.outputs["Frame"], compare.inputs["A"])
                ng.links.new(selection, compare.inputs["B"])
                present = ng.nodes.new("FunctionNodeBooleanMath")
                present.operation = "AND"
                ng.links.new(attr_n.outputs["Exists"], present.inputs[0])
                ng.links.new(compare.outputs["Result"], present.inputs[1])
                selection = present.outputs[0]
            ng.links.new(selection, del_n.inputs["Selection"])
            ng.links.new(del_n.outputs["Geometry"], gout.inputs["Geometry"])
        mod.node_group = ng
    return mod


def sync_torn_faces_to_object(
    obj: bpy.types.Object,
    active_faces: np.ndarray,
    tri_to_poly: np.ndarray,
    face_perm: np.ndarray | None = None,
) -> None:
    """Hide torn cloth polygons in the live viewport."""
    mesh = obj.data
    torn = torn_polygon_mask(len(mesh.polygons), active_faces, tri_to_poly, face_perm)
    if torn is None:
        return
    _face_attribute(mesh, "nedo_torn", "BOOLEAN").data.foreach_set("value", torn)
    modifier = _tear_mask_modifier(obj, "NeDO_TearMask", "nedo_torn", baked=False)
    triangulation = obj.modifiers.find(_COLLISION_TRIANGULATION)
    index = obj.modifiers.find(modifier.name)
    if 0 <= triangulation < index:
        obj.modifiers.move(index, triangulation)
    mesh.update()


def attach_baked_tear_mask(obj: bpy.types.Object, tear_frames: np.ndarray) -> None:
    """Delete each torn polygon at and after its first torn frame."""
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    _face_attribute(mesh, _BAKED_TEAR_ATTR, "INT").data.foreach_set("value", tear_frames)
    mod = _tear_mask_modifier(obj, _BAKED_TEAR_MODIFIER, _BAKED_TEAR_ATTR, baked=True)
    # Evaluate the face mask on the base topology, after any vertex cache.
    index = obj.modifiers.find(mod.name)
    target = obj.modifiers.find("NeDO_Cache") + 1
    if index != target:
        obj.modifiers.move(index, target)
    mesh.update()


def remove_baked_tear_mask(obj: bpy.types.Object) -> bool:
    mod = obj.modifiers.get(_BAKED_TEAR_MODIFIER)
    if mod is None:
        return False
    obj.modifiers.remove(mod)
    attr = obj.data.attributes.get(_BAKED_TEAR_ATTR)
    if attr is not None:
        obj.data.attributes.remove(attr)
    return True


def clear_torn_faces_on_object(obj: bpy.types.Object) -> None:
    """Reset nedo_torn attribute and remove NeDO_TearMask modifier."""
    mod = obj.modifiers.get("NeDO_TearMask")
    if mod is not None:
        obj.modifiers.remove(mod)
    attr = obj.data.attributes.get("nedo_torn")
    if attr is not None and attr.domain == "FACE" and attr.data_type == "BOOLEAN":
        attr.data.foreach_set("value", [False] * len(obj.data.polygons))


def _tri_barycentric_batch(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric weights of (N, 3) points in their (N, 3, 3) triangles, and which rows are reliable.

    The weights are measured along the longest edge and across the height above it. Squaring the edges,
    as the usual formula does, loses a thin triangle's height. A triangle thinner than the hit position
    can resolve (height below 1e-5 of its longest edge) is reported as unreliable.
    """
    ends = np.array([(0, 1), (1, 2), (2, 0)])
    lengths = np.linalg.norm(triangles[:, ends[:, 1]] - triangles[:, ends[:, 0]], axis=2)
    longest = np.argmax(lengths, axis=1)
    first, second = ends[longest].T
    third = 3 - first - second
    rows = np.arange(len(triangles))
    origin = triangles[rows, first]
    base = triangles[rows, second] - origin
    base_sq = np.maximum(np.einsum("ij,ij->i", base, base), 1e-300)
    apex = triangles[rows, third] - origin
    offset = points - origin
    # Parts of the apex and of the point that are perpendicular to the base.
    apex_up = apex - (np.einsum("ij,ij->i", apex, base) / base_sq)[:, None] * base
    offset_up = offset - (np.einsum("ij,ij->i", offset, base) / base_sq)[:, None] * base
    height_sq = np.einsum("ij,ij->i", apex_up, apex_up)
    reliable = height_sq >= 1e-10 * base_sq
    w_third = np.where(reliable, np.einsum("ij,ij->i", offset_up, apex_up) / np.maximum(height_sq, 1e-300), 0.0)
    w_second = np.einsum("ij,ij->i", offset - w_third[:, None] * apex, base) / base_sq
    weights = np.zeros((len(triangles), 3))
    weights[rows, third] = w_third
    weights[rows, second] = w_second
    weights[rows, first] = 1.0 - w_second - w_third
    return weights, reliable


def _tri_edge_frames(triangles: np.ndarray) -> np.ndarray:
    """Columns are the two edges from the first corner and the unit face normal of (N, 3, 3) triangles."""
    e0 = triangles[:, 1] - triangles[:, 0]
    e1 = triangles[:, 2] - triangles[:, 0]
    normal = np.cross(e0, e1)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    return np.stack([e0, e1, normal], axis=2)


def _carry_normals(normals: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Carry contact normals from (N, 3, 3) start triangles to their end triangles.

    A normal is carried as a plane normal of the triangle's own deformation, so it turns with a rigid
    rotation and stays perpendicular to the edge it was perpendicular to when the triangle shears.
    """
    frame0 = _tri_edge_frames(start)
    frame1 = _tri_edge_frames(end)
    local = np.einsum("nji,nj->ni", frame0, normals)
    carried = normals.copy()
    solvable = np.abs(np.linalg.det(frame1)) > 1e-30
    if np.any(solvable):
        carried[solvable] = np.linalg.solve(np.swapaxes(frame1[solvable], 1, 2), local[solvable][..., None])[..., 0]
    # A triangle that ends as a sliver has no frame to carry into: use its face normal, on the same side.
    side = np.where(local[~solvable, 2:3] < 0.0, -1.0, 1.0)
    carried[~solvable] = side * frame1[~solvable, :, 2]
    length = np.linalg.norm(carried, axis=1, keepdims=True)
    return np.where(length > 1e-12, carried / np.maximum(length, 1e-300), normals)


class ColliderManager:
    """Manages refittable native C99 or Blender BVHTree colliders with substep interpolation."""

    def __init__(self, *, use_native: bool = True) -> None:
        self._use_native = bool(use_native)
        self._prev_verts: dict[str, np.ndarray] = {}
        self._static_cache: dict[str, tuple[np.ndarray, np.ndarray, BVHTree, np.ndarray, np.ndarray]] = {}
        self._native_bvh_cache: dict[str, tuple[np.ndarray, int, NativeColliderBvh, np.ndarray | None]] = {}
        self._tris_list_cache: dict[str, tuple[np.ndarray, list[list[int]]]] = {}
        self._frame_data: list[
            tuple[str, np.ndarray, np.ndarray, np.ndarray, list[list[int]] | None, bool, BVHTree | NativeColliderBvh | None]
        ] = []

    def reset(self) -> None:
        self._prev_verts.clear()
        self._static_cache.clear()
        self._native_bvh_cache.clear()
        self._tris_list_cache.clear()
        self._frame_data.clear()

    def begin_frame(
        self,
        collider_objects: list[bpy.types.Object],
        depsgraph: bpy.types.Depsgraph | None = None,
    ) -> None:
        """Extract all collider meshes once per frame and detect static vs moving colliders."""
        self._frame_data.clear()
        active_names = {obj.name for obj in collider_objects}
        for name in self._prev_verts.keys() - active_names:
            del self._prev_verts[name]
            self._static_cache.pop(name, None)
            self._native_bvh_cache.pop(name, None)
            self._tris_list_cache.pop(name, None)

        native = get_native_backend() if self._use_native else None
        use_native_bvh = native is not None and native.supports_collider_bvh

        for col_obj in collider_objects:
            eval_obj = col_obj.evaluated_get(depsgraph) if depsgraph is not None else col_obj
            eval_mesh = eval_obj.to_mesh()
            try:
                eval_mesh.calc_loop_triangles()
                verts_z = _get_world_verts_from_mesh(eval_mesh, eval_obj.matrix_world)
                verts_y = blender_to_nedo(verts_z)
                n_tris = len(eval_mesh.loop_triangles)
                tris = np.empty(n_tris * 3, dtype=np.int32)
                eval_mesh.loop_triangles.foreach_get("vertices", tris)
                tris = tris.reshape(n_tris, 3)
            finally:
                eval_obj.to_mesh_clear()

            prev_y = self._prev_verts.get(col_obj.name)
            if prev_y is None or prev_y.shape != verts_y.shape:
                prev_y = verts_y.copy()
                is_static = True
            else:
                is_static = bool(np.max(np.abs(verts_y - prev_y)) < 1e-6) if len(verts_y) else True
            self._prev_verts[col_obj.name] = verts_y.copy()

            if use_native_bvh:
                self._static_cache.pop(col_obj.name, None)
                cached_bvh: BVHTree | NativeColliderBvh | None = None
                if len(tris) > 0:
                    nc = self._native_bvh_cache.get(col_obj.name)
                    if (
                        nc is not None
                        and nc[0].shape == tris.shape
                        and nc[1] == len(verts_y)
                        and np.array_equal(nc[0], tris)
                    ):
                        cached_bvh = nc[2]
                        last_static = nc[3]
                        if is_static:
                            if last_static is None or bool(np.max(np.abs(last_static - verts_y)) >= 1e-6):
                                cached_bvh.refit(verts_y)
                                self._native_bvh_cache[col_obj.name] = (
                                    nc[0], nc[1], cached_bvh, verts_y.copy()
                                )
                        elif last_static is not None:
                            self._native_bvh_cache[col_obj.name] = (nc[0], nc[1], cached_bvh, None)
                    else:
                        cached_bvh = native.create_collider_bvh(verts_y, tris)
                        self._native_bvh_cache[col_obj.name] = (
                            tris.copy(),
                            len(verts_y),
                            cached_bvh,
                            verts_y.copy() if is_static else None,
                        )
                else:
                    self._native_bvh_cache.pop(col_obj.name, None)
                self._frame_data.append((col_obj.name, prev_y, verts_y, tris, None, is_static, cached_bvh))
                continue

            self._native_bvh_cache.pop(col_obj.name, None)
            cached_tris = self._tris_list_cache.get(col_obj.name)
            if (
                cached_tris is not None
                and cached_tris[0].shape == tris.shape
                and np.array_equal(cached_tris[0], tris)
            ):
                tris_list = cached_tris[1]
            else:
                tris_list = tris.tolist()
                self._tris_list_cache[col_obj.name] = (tris.copy(), tris_list)

            cached_bvh = None
            if is_static and len(tris) > 0:
                cached = self._static_cache.get(col_obj.name)
                if (
                    cached is not None
                    and cached[0].shape == verts_y.shape
                    and np.array_equal(cached[1], tris)
                    and bool(np.max(np.abs(cached[0] - verts_y)) < 1e-6)
                ):
                    cached_bvh = cached[2]
                else:
                    cached_bvh = BVHTree.FromPolygons(verts_y.tolist(), tris_list)
                    self._static_cache[col_obj.name] = (
                        verts_y.copy(), tris.copy(), cached_bvh,
                        verts_y.min(axis=0), verts_y.max(axis=0),
                    )
            else:
                self._static_cache.pop(col_obj.name, None)

            self._frame_data.append((col_obj.name, prev_y, verts_y, tris, tris_list, is_static, cached_bvh))

    def query(
        self,
        sim_verts_y: np.ndarray,
        collider_objects: list[bpy.types.Object],
        depsgraph: bpy.types.Depsgraph | None = None,
        cull_radius: float = 0.08,
        substep_alpha: float = 1.0,
        inv_substeps: float = 1.0,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Query closest points, substep displacements, and outward normals across all colliders."""
        if not collider_objects:
            return None, None, None
        if len(self._frame_data) != len(collider_objects):
            self.begin_frame(collider_objects, depsgraph)

        n = len(sim_verts_y)
        k = len(self._frame_data)
        out_pts = np.empty((n, k, 3), dtype=np.float32)
        out_disp = np.zeros((n, k, 3), dtype=np.float32)
        out_nrm = np.empty((n, k, 3), dtype=np.float32)

        far_offset = np.array([0.0, 1e6, 0.0], dtype=np.float32)
        up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for c_idx, (_name, prev_y, curr_y, tris, tris_list, is_static, cached_bvh) in enumerate(self._frame_data):
            if len(tris) == 0:
                out_pts[:, c_idx, :] = sim_verts_y - far_offset
                out_nrm[:, c_idx, :] = up_vec
                continue

            if isinstance(cached_bvh, NativeColliderBvh):
                if is_static:
                    verts_y = curr_y
                    reach = cull_radius
                else:
                    delta = curr_y - prev_y
                    end_y = prev_y + np.float32(substep_alpha) * delta
                    verts_y = prev_y + np.float32(max(substep_alpha - inv_substeps, 0.0)) * delta
                    cached_bvh.refit(verts_y)
                    reach = cull_radius + float(np.linalg.norm(end_y - verts_y, axis=1).max())

                q_pts, q_nrm, q_faces, q_dist = cached_bvh.query(sim_verts_y, reach)
                out_pts[:, c_idx, :] = q_pts
                out_nrm[:, c_idx, :] = q_nrm

                if not is_static:
                    ids = np.flatnonzero(q_faces >= 0)
                    if len(ids) > 0:
                        hit_faces_arr = q_faces[ids]
                        hit_dist_arr = q_dist[ids]
                        corners = tris[hit_faces_arr]
                        start = verts_y[corners].astype(np.float64)
                        end = end_y[corners].astype(np.float64)
                        weights, reliable = _tri_barycentric_batch(out_pts[ids, c_idx].astype(np.float64), start)
                        carried = np.einsum("ij,ijk->ik", weights, end)
                        normal = _carry_normals(out_nrm[ids, c_idx].astype(np.float64), start, end)
                        offset = sim_verts_y[ids].astype(np.float64) - carried
                        face = _tri_edge_frames(end)[:, :, 2]
                        face_gap = np.einsum("ij,ij->i", offset, face)
                        flatten = (face_gap >= 0.0) & (np.einsum("ij,ij->i", offset, normal) < face_gap)
                        normal[flatten] = face[flatten]
                        gap = np.einsum("ij,ij->i", offset, normal)
                        out_nrm[ids, c_idx] = normal
                        out_disp[ids, c_idx] = carried - out_pts[ids, c_idx]
                        out_pts[ids, c_idx] = carried

                        apart = np.linalg.norm(offset, axis=1)
                        departed = (apart > cull_radius) & ((gap > 0.0) | (hit_dist_arr > cull_radius))
                        recheck = np.flatnonzero(departed | ~reliable)
                        if len(recheck) > 0:
                            cached_bvh.refit(end_y)
                            step = delta * np.float32(inv_substeps)
                            re_vids = ids[recheck]
                            r_pts, r_nrm, r_faces, _r_dist = cached_bvh.query(sim_verts_y[re_vids], cull_radius)
                            missed = r_faces < 0
                            if np.any(missed):
                                m_vids = re_vids[missed]
                                out_pts[m_vids, c_idx] = sim_verts_y[m_vids] - far_offset
                                out_disp[m_vids, c_idx] = 0.0
                                out_nrm[m_vids, c_idx] = up_vec
                            take = (~missed) & ((~reliable[recheck]) | (r_faces != hit_faces_arr[recheck]))
                            if np.any(take):
                                t_vids = re_vids[take]
                                t_faces = r_faces[take]
                                out_pts[t_vids, c_idx] = r_pts[take]
                                out_nrm[t_vids, c_idx] = r_nrm[take]
                                out_disp[t_vids, c_idx] = step[tris[t_faces]].mean(axis=1)
                continue

            out_pts[:, c_idx, :] = sim_verts_y - far_offset
            out_nrm[:, c_idx, :] = up_vec

            if is_static:
                verts_y = curr_y
                bvh = cached_bvh
                reach = cull_radius
            else:
                # Find contacts where this substep starts, while the cloth is still on its side of the
                # surface. Each contact is then carried to the end of the substep with its triangle.
                delta = curr_y - prev_y
                end_y = prev_y + np.float32(substep_alpha) * delta
                verts_y = prev_y + np.float32(max(substep_alpha - inv_substeps, 0.0)) * delta
                if tris_list is None:
                    tris_list = tris.tolist()
                bvh = BVHTree.FromPolygons(verts_y.tolist(), tris_list)
                # A surface that starts out of range can still arrive within it by the end of the substep.
                reach = cull_radius + float(np.linalg.norm(end_y - verts_y, axis=1).max())

            lo = verts_y.min(axis=0) - reach
            hi = verts_y.max(axis=0) + reach
            normal_eps = 1e-6 * max(1.0, float(np.abs(lo).max()), float(np.abs(hi).max()))
            in_box = (
                (sim_verts_y[:, 0] >= lo[0]) & (sim_verts_y[:, 0] <= hi[0]) &
                (sim_verts_y[:, 1] >= lo[1]) & (sim_verts_y[:, 1] <= hi[1]) &
                (sim_verts_y[:, 2] >= lo[2]) & (sim_verts_y[:, 2] <= hi[2])
            )
            active_ids = np.nonzero(in_box)[0]
            if len(active_ids) == 0 or bvh is None:
                continue

            hit_ids: list[int] = []
            hit_faces: list[int] = []
            hit_dist: list[float] = []
            for v_id in active_ids.tolist():
                pt = Vector(sim_verts_y[v_id])
                loc, face_nrm, f_idx, _dist = bvh.find_nearest(pt, reach)
                if loc is None:
                    continue
                hit_ids.append(v_id)
                hit_faces.append(f_idx)
                hit_dist.append(_dist)
                rel = pt - loc
                # Near the surface, BVH nearest-point roundoff can be tangential.
                if rel.length > normal_eps and rel.dot(face_nrm) >= 0.0:
                    nrm = rel.normalized()
                else:
                    nrm = face_nrm.normalized()

                out_pts[v_id, c_idx] = (loc.x, loc.y, loc.z)
                out_nrm[v_id, c_idx] = (nrm.x, nrm.y, nrm.z)

            if not is_static and hit_ids:
                # The contact's substep displacement is the motion of its own point on the triangle.
                ids = np.asarray(hit_ids)
                corners = tris[np.asarray(hit_faces)]
                start = verts_y[corners].astype(np.float64)
                end = end_y[corners].astype(np.float64)
                weights, reliable = _tri_barycentric_batch(out_pts[ids, c_idx].astype(np.float64), start)
                carried = np.einsum("ij,ijk->ik", weights, end)
                normal = _carry_normals(out_nrm[ids, c_idx].astype(np.float64), start, end)
                # A carried plane may not report the vertex deeper than its own triangle does: where the
                # vertex ends on the outer side of the face, the face's plane is the contact.
                offset = sim_verts_y[ids].astype(np.float64) - carried
                face = _tri_edge_frames(end)[:, :, 2]
                face_gap = np.einsum("ij,ij->i", offset, face)
                flatten = (face_gap >= 0.0) & (np.einsum("ij,ij->i", offset, normal) < face_gap)
                normal[flatten] = face[flatten]
                gap = np.einsum("ij,ij->i", offset, normal)
                out_nrm[ids, c_idx] = normal
                out_disp[ids, c_idx] = carried - out_pts[ids, c_idx]
                out_pts[ids, c_idx] = carried

                # Look a hit up again at the end of the substep when it cannot be carried (a triangle too
                # thin to place the contact) or when its carried point ends out of range without having
                # swept through the vertex: the contact left, or it never came within range. Another
                # triangle found there takes over; the same triangle keeps its carried contact.
                apart = np.linalg.norm(offset, axis=1)
                departed = (apart > cull_radius) & ((gap > 0.0) | (np.asarray(hit_dist) > cull_radius))
                recheck = np.flatnonzero(departed | ~reliable)
                if len(recheck):
                    end_bvh = BVHTree.FromPolygons(end_y.tolist(), tris_list)
                    step = delta * np.float32(inv_substeps)
                for row in recheck.tolist():
                    v_id = hit_ids[row]
                    pt = Vector(sim_verts_y[v_id])
                    loc, face_nrm, f_idx, _dist = end_bvh.find_nearest(pt, cull_radius)
                    if loc is None:
                        out_pts[v_id, c_idx] = sim_verts_y[v_id] - far_offset
                        out_disp[v_id, c_idx] = 0.0
                        out_nrm[v_id, c_idx] = up_vec
                    elif not reliable[row] or f_idx != hit_faces[row]:
                        rel = pt - loc
                        nrm = rel.normalized() if rel.length > normal_eps and rel.dot(face_nrm) >= 0.0 else face_nrm.normalized()
                        out_pts[v_id, c_idx] = (loc.x, loc.y, loc.z)
                        out_nrm[v_id, c_idx] = (nrm.x, nrm.y, nrm.z)
                        out_disp[v_id, c_idx] = step[tris[f_idx]].mean(axis=0)

        return out_pts, out_disp, out_nrm

    def combined_mesh_substep(
        self, prev_alpha: float, curr_alpha: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (prev_verts_y, curr_verts_y, tris) concatenated across all active colliders."""
        if not self._frame_data:
            return None
        prev_parts: list[np.ndarray] = []
        curr_parts: list[np.ndarray] = []
        tri_parts: list[np.ndarray] = []
        v_off = 0
        for _name, prev_y, curr_y, tris, _tris_list, is_static, _bvh in self._frame_data:
            if len(tris) == 0 or len(curr_y) == 0:
                continue
            if is_static:
                pv = curr_y
                cv = curr_y
            else:
                delta = curr_y - prev_y
                pv = prev_y + np.float32(prev_alpha) * delta
                cv = prev_y + np.float32(curr_alpha) * delta
            prev_parts.append(pv)
            curr_parts.append(cv)
            tri_parts.append(tris + v_off)
            v_off += len(curr_y)
        if not tri_parts:
            return None
        return (
            np.ascontiguousarray(np.concatenate(prev_parts, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(curr_parts, axis=0), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(tri_parts, axis=0), dtype=np.int32),
        )
