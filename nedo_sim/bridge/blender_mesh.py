"""Blender Mesh <-> NeDO Y-up array conversion, BVH colliders, and Soft-Body tetrahedralizer."""
from __future__ import annotations

import numpy as np

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core.geometry import ClothModel, TetModel, build_cloth_model, build_tet_model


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


def extract_cloth_from_object(
    obj: bpy.types.Object,
    pin_group: str = "",
    filter_rings: int = 2,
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

    pinned = _get_pin_mask(obj, pin_group, n_verts)
    model = build_cloth_model(
        rest_y,
        faces,
        pinned=pinned,
        stitches=stitches,
        filter_rings=filter_rings,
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


def extract_softbody_from_object(
    obj: bpy.types.Object,
    pin_group: str = "",
    resolution: int = 6,
    filter_rings: int = 2,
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
    if np.any(orig_pinned):
        pinned_tet_nodes = skin_tets[orig_pinned].ravel()
        tet_pinned[pinned_tet_nodes] = True

    model = build_tet_model(
        tet_rest,
        tets_arr,
        pinned=tet_pinned,
        filter_rings=filter_rings,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
    )
    return model, local_rest


def apply_positions_to_object(
    obj: bpy.types.Object,
    positions_y_up: np.ndarray,
    model: ClothModel | TetModel,
) -> None:
    """Write simulated NeDO Y-up positions back to Blender object's mesh (fast bulk foreach_set)."""
    if isinstance(model, TetModel) and model.skin_tets is not None and model.skin_weights is not None:
        surf_y = np.sum(positions_y_up[model.skin_tets] * model.skin_weights[..., None], axis=1)
    else:
        surf_y = positions_y_up

    world_z = nedo_to_blender(surf_y)
    mat_inv = np.array(obj.matrix_world.inverted_safe(), dtype=np.float32)
    local_z = (world_z @ mat_inv[:3, :3].T) + mat_inv[:3, 3]

    mesh = obj.data
    if len(local_z) == len(mesh.vertices):
        mesh.vertices.foreach_set("co", np.ascontiguousarray(local_z, dtype=np.float32).ravel())
        mesh.update()


def evaluate_pin_targets(
    obj: bpy.types.Object,
    local_rest: np.ndarray,
    model: ClothModel | TetModel,
    pin_indices: np.ndarray,
) -> np.ndarray | None:
    """Evaluate current world-space Y-up targets for pinned vertices (follows object transform)."""
    if len(pin_indices) == 0:
        return None
    if isinstance(model, TetModel):
        # Tet cage pinned nodes move with object transform delta relative to initial rest
        return model.rest[pin_indices].copy()
    mat = np.array(obj.matrix_world, dtype=np.float32)
    world_z = (local_rest[pin_indices] @ mat[:3, :3].T) + mat[:3, 3]
    return blender_to_nedo(world_z)


class ColliderManager:
    """Manages Blender C++ BVHTree colliders with static caching and substep linear interpolation."""

    def __init__(self) -> None:
        self._prev_verts: dict[str, np.ndarray] = {}
        self._static_cache: dict[str, tuple[np.ndarray, np.ndarray, BVHTree, np.ndarray, np.ndarray]] = {}
        self._frame_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, bool, BVHTree | None]] = []

    def reset(self) -> None:
        self._prev_verts.clear()
        self._static_cache.clear()
        self._frame_data.clear()

    def begin_frame(
        self,
        collider_objects: list[bpy.types.Object],
        depsgraph: bpy.types.Depsgraph | None = None,
    ) -> None:
        """Extract all collider meshes once per frame and detect static vs moving colliders."""
        self._frame_data.clear()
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

            cached_bvh = None
            if is_static and len(tris) > 0:
                cached = self._static_cache.get(col_obj.name)
                if (
                    cached is not None
                    and cached[0].shape == verts_y.shape
                    and cached[1].shape == tris.shape
                    and bool(np.max(np.abs(cached[0] - verts_y)) < 1e-6)
                ):
                    cached_bvh = cached[2]
                else:
                    cached_bvh = BVHTree.FromPolygons([Vector(p) for p in verts_y], tris.tolist())
                    self._static_cache[col_obj.name] = (
                        verts_y.copy(), tris.copy(), cached_bvh,
                        verts_y.min(axis=0), verts_y.max(axis=0),
                    )
            else:
                self._static_cache.pop(col_obj.name, None)

            self._frame_data.append((col_obj.name, prev_y, verts_y, tris, is_static, cached_bvh))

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

        for c_idx, (_name, prev_y, curr_y, tris, is_static, cached_bvh) in enumerate(self._frame_data):
            out_pts[:, c_idx, :] = sim_verts_y - far_offset
            out_nrm[:, c_idx, :] = up_vec

            if len(tris) == 0:
                continue

            if is_static:
                verts_y = curr_y
                disp_y = None
                bvh = cached_bvh
            else:
                # Linearly interpolate animated collider across substeps for smooth contact & friction
                verts_y = prev_y + np.float32(substep_alpha) * (curr_y - prev_y)
                disp_y = (curr_y - prev_y) * np.float32(inv_substeps)
                bvh = BVHTree.FromPolygons([Vector(p) for p in verts_y], tris.tolist())

            lo = verts_y.min(axis=0) - cull_radius
            hi = verts_y.max(axis=0) + cull_radius
            in_box = (
                (sim_verts_y[:, 0] >= lo[0]) & (sim_verts_y[:, 0] <= hi[0]) &
                (sim_verts_y[:, 1] >= lo[1]) & (sim_verts_y[:, 1] <= hi[1]) &
                (sim_verts_y[:, 2] >= lo[2]) & (sim_verts_y[:, 2] <= hi[2])
            )
            active_ids = np.nonzero(in_box)[0]
            if len(active_ids) == 0 or bvh is None:
                continue

            for v_id in active_ids.tolist():
                pt = Vector(sim_verts_y[v_id])
                loc, face_nrm, f_idx, _dist = bvh.find_nearest(pt, cull_radius)
                if loc is None:
                    continue
                rel = pt - loc
                if rel.length > 1e-6:
                    nrm = rel.normalized() if rel.dot(face_nrm) >= 0.0 else face_nrm.normalized()
                else:
                    nrm = face_nrm.normalized()

                out_pts[v_id, c_idx] = (loc.x, loc.y, loc.z)
                out_nrm[v_id, c_idx] = (nrm.x, nrm.y, nrm.z)
                if disp_y is not None:
                    t_verts = tris[f_idx]
                    out_disp[v_id, c_idx] = (
                        disp_y[t_verts[0]] + disp_y[t_verts[1]] + disp_y[t_verts[2]]
                    ) * np.float32(1.0 / 3.0)

        return out_pts, out_disp, out_nrm
