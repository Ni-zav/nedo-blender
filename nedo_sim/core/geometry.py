"""Rest geometry, topology, hinges, tetrahedra, and contact filter rings (zero external deps)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class ClothModel:
    rest: np.ndarray              # (N, 3) float32 (Y-up)
    faces: np.ndarray             # (F, 3) int32
    edges: np.ndarray             # (E, 2) int32
    bending_indices: np.ndarray   # (H, 4) int32  [opp0, opp1, shared0, shared1]
    hinge_length: np.ndarray      # (H,) float32
    dm_inverse: np.ndarray        # (F, 2, 2) float32
    face_area: np.ndarray         # (F,) float32
    vertex_area: np.ndarray       # (N,) float32
    rest_edge_length: np.ndarray  # (E,) float32
    pinned: np.ndarray            # (N,) bool
    vt_filter: np.ndarray         # sorted int64 keys v * F + f
    ee_filter: np.ndarray         # sorted int64 keys e0 * E + e1
    stitch_indices: np.ndarray    # (S, 3) int32  [v_i, v_j, v_k]
    stitch_ratios: np.ndarray     # (S,) float32
    rest_bending_angle: np.ndarray | None = None      # (H,) float32
    vertex_density_scale: np.ndarray | None = None    # (N,) float32
    face_tri_ke_scale: np.ndarray | None = None       # (F,) float32
    face_tri_ka_scale: np.ndarray | None = None       # (F,) float32
    hinge_edge_ke_scale: np.ndarray | None = None     # (H,) float32
    vertex_perm: np.ndarray | None = None             # (N,) int32 new -> orig
    vertex_inv_perm: np.ndarray | None = None         # (N,) int32 orig -> new
    face_perm: np.ndarray | None = None               # (F,) int32 new -> orig
    is_volumetric: bool = False


@dataclass
class TetModel:
    rest: np.ndarray              # (N, 3) float32 (Y-up)
    tets: np.ndarray              # (T, 4) int32
    faces: np.ndarray             # (F_surf, 3) int32 outward surface triangles
    edges: np.ndarray             # (E_surf, 2) int32 surface edges
    graph_edges: np.ndarray       # (E_tet, 2) int32 all tet edges for GNN
    tet_dm_inverse: np.ndarray    # (T, 3, 3) float32
    tet_volume: np.ndarray        # (T,) float32
    vertex_volume: np.ndarray     # (N,) float32
    rest_edge_length: np.ndarray  # (E_surf,) float32
    pinned: np.ndarray            # (N,) bool
    vt_filter: np.ndarray         # sorted int64 keys
    ee_filter: np.ndarray         # sorted int64 keys
    # Optional barycentric skinning from tet cage to original high-res Blender surface mesh
    skin_tets: np.ndarray | None = None     # (N_orig, 4) int32 vertex ids
    skin_weights: np.ndarray | None = None  # (N_orig, 4) float32 barycentric weights
    tet_density_scale: np.ndarray | None = None       # (T,) float32
    tet_stiffness_scale: np.ndarray | None = None     # (T,) float32
    is_volumetric: bool = True


def mesh_topology(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique edges and dihedral hinge pairs from (F, 3) triangles."""
    adjacent: dict[tuple[int, int], list[int]] = defaultdict(list)
    faces_list = faces.tolist()
    for f_id, (a, b, c) in enumerate(faces_list):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            adjacent[key].append(f_id)

    edges = np.array(sorted(adjacent.keys()), dtype=np.int32).reshape(-1, 2)
    face_pairs = []
    shared_edges = []
    for edge, f_list in adjacent.items():
        if len(f_list) == 2:
            face_pairs.append(f_list)
            shared_edges.append(edge)
        elif len(f_list) > 2:
            # Non-manifold edge: pair first two faces gracefully instead of crashing in Blender
            face_pairs.append(f_list[:2])
            shared_edges.append(edge)

    fp_arr = np.array(face_pairs, dtype=np.int32).reshape(-1, 2)
    se_arr = np.array(shared_edges, dtype=np.int32).reshape(-1, 2)
    return edges, fp_arr, se_arr


def _unique_edges(cells: np.ndarray) -> np.ndarray:
    n = cells.shape[1]
    pairs = np.concatenate([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)], axis=0)
    pairs = np.sort(pairs, axis=1)
    # Fast unique rows via 64-bit packing
    packed = pairs[:, 0].astype(np.int64) * (int(cells.max()) + 2) + pairs[:, 1].astype(np.int64)
    _, idx = np.unique(packed, return_index=True)
    return np.ascontiguousarray(pairs[idx], dtype=np.int32)


def build_contact_filter_keys(
    faces: np.ndarray,
    edges: np.ndarray,
    num_vertices: int,
    rings: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy k-ring topological exclusion keys for VT and EE self-collision."""
    if rings <= 0 or len(faces) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Build vertex adjacency list
    adj: list[set[int]] = [{i} for i in range(num_vertices)]
    for u, v in edges.tolist():
        adj[u].add(v)
        adj[v].add(u)

    # Expand k-ring neighborhood (rings=1 -> 0-ring self only; rings=2 -> 1-ring neighbors)
    near: list[set[int]] = [set(s) if rings >= 2 else {i} for i, s in enumerate(adj)]
    for _ in range(max(rings - 2, 0)):
        next_near: list[set[int]] = []
        for s in near:
            expanded = set(s)
            for u in s:
                expanded.update(adj[u])
            next_near.append(expanded)
        near = next_near

    # Vertex-to-face and vertex-to-edge incidence
    v_faces: list[list[int]] = [[] for _ in range(num_vertices)]
    for f_id, (a, b, c) in enumerate(faces.tolist()):
        v_faces[a].append(f_id)
        v_faces[b].append(f_id)
        v_faces[c].append(f_id)

    v_edges: list[list[int]] = [[] for _ in range(num_vertices)]
    for e_id, (u, v) in enumerate(edges.tolist()):
        v_edges[u].append(e_id)
        v_edges[v].append(e_id)

    num_faces = len(faces)
    num_edges = len(edges)

    vt_keys: list[int] = []
    for v in range(num_vertices):
        excluded_f: set[int] = set()
        for nb in near[v]:
            excluded_f.update(v_faces[nb])
        base = v * num_faces
        for f_id in excluded_f:
            vt_keys.append(base + f_id)

    ee_keys: list[int] = []
    for e_id, (u, v) in enumerate(edges.tolist()):
        excluded_e: set[int] = set()
        for nb in near[u]:
            excluded_e.update(v_edges[nb])
        for nb in near[v]:
            excluded_e.update(v_edges[nb])
        excluded_e.discard(e_id)
        base = e_id * num_edges
        for other in excluded_e:
            ee_keys.append(base + other)

    vt_arr = np.sort(np.array(vt_keys, dtype=np.int64))
    ee_arr = np.sort(np.array(ee_keys, dtype=np.int64))
    return vt_arr, ee_arr


def build_stitch_contact_filter_keys(
    faces: np.ndarray,
    edges: np.ndarray,
    num_vertices: int,
    rings: int,
    stitch_indices: np.ndarray,
    stitch_ratios: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stitch-aware k-ring contact exclusions (welds seam vertices for DAT & self-collision)."""
    if rings <= 0 or len(faces) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(stitch_indices) == 0:
        return build_contact_filter_keys(faces, edges, num_vertices, rings)

    # Disjoint-set union over endpoint stitches (ratio == 0 or ratio == 1)
    parent = list(range(num_vertices))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    s_list = stitch_indices.tolist()
    r_list = stitch_ratios.tolist()
    for (vi, vj, vk), r in zip(s_list, r_list):
        if r == 0.0:
            union(vi, vj)
        elif r == 1.0:
            union(vi, vk)

    groups = [find(i) for i in range(num_vertices)]
    inserted: dict[tuple[int, int], set[int]] = defaultdict(set)
    for (vi, vj, vk), r in zip(s_list, r_list):
        if 0.0 < r < 1.0:
            gj, gk = groups[vj], groups[vk]
            key = (gj, gk) if gj < gk else (gk, gj)
            inserted[key].add(groups[vi])

    adj: list[set[int]] = [{i} for i in range(num_vertices)]
    edge_verts: list[set[int]] = []
    for u, v in edges.tolist():
        gu, gv = groups[u], groups[v]
        key = (gu, gv) if gu < gv else (gv, gu)
        verts = {gu, gv}
        if key in inserted:
            verts.update(inserted[key])
        edge_verts.append(verts)
        for a in verts:
            adj[a].update(verts)

    face_verts: list[set[int]] = []
    for a, b, c in faces.tolist():
        ga, gb, gc = groups[a], groups[b], groups[c]
        verts = {ga, gb, gc}
        for p, q in ((ga, gb), (gb, gc), (gc, ga)):
            key = (p, q) if p < q else (q, p)
            if key in inserted:
                verts.update(inserted[key])
        face_verts.append(verts)

    # Expand k-ring neighborhood over grouped vertices
    near: list[set[int]] = [set(s) if rings >= 2 else {i} for i, s in enumerate(adj)]
    for _ in range(max(rings - 2, 0)):
        next_near: list[set[int]] = []
        for s in near:
            expanded = set(s)
            for u in s:
                expanded.update(adj[u])
            next_near.append(expanded)
        near = next_near

    g_faces: list[list[int]] = [[] for _ in range(num_vertices)]
    for f_id, verts in enumerate(face_verts):
        for g in verts:
            g_faces[g].append(f_id)

    g_edges: list[list[int]] = [[] for _ in range(num_vertices)]
    for e_id, verts in enumerate(edge_verts):
        for g in verts:
            g_edges[g].append(e_id)

    num_faces = len(faces)
    num_edges = len(edges)

    vt_keys: list[int] = []
    for v in range(num_vertices):
        excluded_f: set[int] = set()
        for nb in near[groups[v]]:
            excluded_f.update(g_faces[nb])
        base = v * num_faces
        for f_id in excluded_f:
            vt_keys.append(base + f_id)

    ee_keys: list[int] = []
    for e_id, verts in enumerate(edge_verts):
        excluded_e: set[int] = set()
        for g in verts:
            for nb in near[g]:
                excluded_e.update(g_edges[nb])
        excluded_e.discard(e_id)
        base = e_id * num_edges
        for other in excluded_e:
            ee_keys.append(base + other)

    return (
        np.sort(np.array(vt_keys, dtype=np.int64)),
        np.sort(np.array(ee_keys, dtype=np.int64)),
    )


def compute_dihedral_angles(positions: np.ndarray, bending_indices: np.ndarray) -> np.ndarray:
    """Compute signed dihedral angles (rad) matching cloth_bending_energy_numpy."""
    if len(bending_indices) == 0:
        return np.empty(0, dtype=np.float32)
    x = positions.astype(np.float64, copy=False)
    x0 = x[bending_indices[:, 0]]
    x1 = x[bending_indices[:, 1]]
    x2 = x[bending_indices[:, 2]]
    x3 = x[bending_indices[:, 3]]
    first = np.cross(x2 - x0, x3 - x0)
    second = np.cross(x3 - x1, x2 - x1)
    edge = x3 - x2
    al = np.linalg.norm(first, axis=-1)
    bl = np.linalg.norm(second, axis=-1)
    el = np.linalg.norm(edge, axis=-1)
    valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
    n1 = first / np.where(valid, al, 1.0)[:, None]
    n2 = second / np.where(valid, bl, 1.0)[:, None]
    tang = edge / np.where(valid, el, 1.0)[:, None]
    ang = np.arctan2(np.sum(tang * np.cross(n1, n2), axis=-1), np.sum(n1 * n2, axis=-1))
    return np.where(valid, ang, 0.0).astype(np.float32)


def _spread_bits_10(n: np.ndarray) -> np.ndarray:
    n = (n | (n << 16)) & np.int64(0x030000FF)
    n = (n | (n << 8)) & np.int64(0x0300F00F)
    n = (n | (n << 4)) & np.int64(0x030C30C3)
    n = (n | (n << 2)) & np.int64(0x09249249)
    return n


def morton_mesh_permutation(
    rest: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D Z-order (Morton) vertex & face permutation for spatial cache locality.

    Returns (perm, inv_perm, face_order) as int32 arrays where:
      new_rest = rest[perm]
      new_faces = inv_perm[faces][face_order]
    """
    n = len(rest)
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, np.empty(len(faces), dtype=np.int32)
    lo = rest.min(axis=0).astype(np.float64)
    span = np.maximum(rest.max(axis=0).astype(np.float64) - lo, 1e-6)
    q = np.clip(((rest.astype(np.float64) - lo) / span * 1023.0), 0.0, 1023.0).astype(np.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = np.argsort(code, kind="stable").astype(np.int32)
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)
    if len(faces) > 0:
        face_order = np.argsort(inv_perm[faces].min(axis=1), kind="stable").astype(np.int32)
    else:
        face_order = np.empty(0, dtype=np.int32)
    return perm, inv_perm, face_order


def build_cloth_model(
    rest: np.ndarray,
    faces: np.ndarray,
    pinned: np.ndarray | None = None,
    stitches: tuple[np.ndarray, np.ndarray] | None = None,
    filter_rings: int = 2,
    preserve_rest_angles: bool = False,
    vertex_density_scale: np.ndarray | None = None,
    face_tri_ke_scale: np.ndarray | None = None,
    face_tri_ka_scale: np.ndarray | None = None,
    hinge_edge_ke_scale: np.ndarray | None = None,
    vertex_bending_scale: np.ndarray | None = None,
    use_morton: bool = False,
) -> ClothModel:
    """Precompute cloth rest geometry, Dm^-1, bending hinges, and contact filters."""
    rest = np.ascontiguousarray(rest, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    num_verts = len(rest)

    perm: np.ndarray | None = None
    inv_perm: np.ndarray | None = None
    face_order: np.ndarray | None = None
    if use_morton and num_verts > 0 and len(faces) > 0:
        perm, inv_perm, face_order = morton_mesh_permutation(rest, faces)
        rest = np.ascontiguousarray(rest[perm], dtype=np.float32)
        faces = np.ascontiguousarray(inv_perm[faces][face_order], dtype=np.int32)
        if pinned is not None:
            pinned = np.asarray(pinned, dtype=bool)[perm]
        if stitches is not None and len(stitches[0]) > 0:
            stitches = (inv_perm[np.asarray(stitches[0], dtype=np.int32)], stitches[1])
        if vertex_density_scale is not None:
            vertex_density_scale = np.asarray(vertex_density_scale, dtype=np.float32)[perm]
        if vertex_bending_scale is not None:
            vertex_bending_scale = np.asarray(vertex_bending_scale, dtype=np.float32)[perm]
        if face_tri_ke_scale is not None:
            face_tri_ke_scale = np.asarray(face_tri_ke_scale, dtype=np.float32)[face_order]
        if face_tri_ka_scale is not None:
            face_tri_ka_scale = np.asarray(face_tri_ka_scale, dtype=np.float32)[face_order]

    tris = rest[faces]  # (F, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = np.cross(e1, e2)
    cross_norm = np.linalg.norm(cross, axis=-1)
    area = np.maximum(0.5 * cross_norm, 1e-10).astype(np.float32)

    # Local 2D orthonormal frame per triangle
    e1_norm = np.maximum(np.linalg.norm(e1, axis=-1, keepdims=True), 1e-10)
    b0 = e1 / e1_norm
    n_hat = cross / np.maximum(cross_norm[:, None], 1e-10)
    b1 = np.cross(n_hat, b0)
    b1_norm = np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-10)
    b1 = b1 / b1_norm

    # Dm = [[b0.e1, b0.e2], [b1.e1, b1.e2]]
    dm = np.empty((len(faces), 2, 2), dtype=np.float64)
    dm[:, 0, 0] = np.sum(b0 * e1, axis=-1)
    dm[:, 0, 1] = np.sum(b0 * e2, axis=-1)
    dm[:, 1, 0] = np.sum(b1 * e1, axis=-1)
    dm[:, 1, 1] = np.sum(b1 * e2, axis=-1)
    det = dm[:, 0, 0] * dm[:, 1, 1] - dm[:, 0, 1] * dm[:, 1, 0]
    safe_det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    dm_inv = np.empty_like(dm)
    dm_inv[:, 0, 0] = dm[:, 1, 1] / safe_det
    dm_inv[:, 0, 1] = -dm[:, 0, 1] / safe_det
    dm_inv[:, 1, 0] = -dm[:, 1, 0] / safe_det
    dm_inv[:, 1, 1] = dm[:, 0, 0] / safe_det
    dm_inv = np.ascontiguousarray(dm_inv, dtype=np.float32)

    vertex_area = np.zeros(num_verts, dtype=np.float32)
    third_area = area / 3.0
    np.add.at(vertex_area, faces[:, 0], third_area)
    np.add.at(vertex_area, faces[:, 1], third_area)
    np.add.at(vertex_area, faces[:, 2], third_area)
    vertex_area = np.maximum(vertex_area, 1e-8)

    edges, face_pairs, shared_edges = mesh_topology(faces)
    if len(face_pairs) > 0:
        hinge_faces = faces[face_pairs]  # (H, 2, 3)
        opp0 = np.empty(len(face_pairs), dtype=np.int32)
        opp1 = np.empty(len(face_pairs), dtype=np.int32)
        for h in range(len(face_pairs)):
            s0, s1 = int(shared_edges[h, 0]), int(shared_edges[h, 1])
            f0 = hinge_faces[h, 0]
            f1 = hinge_faces[h, 1]
            opp0[h] = next((int(v) for v in f0 if v != s0 and v != s1), int(f0[0]))
            opp1[h] = next((int(v) for v in f1 if v != s0 and v != s1), int(f1[0]))
        bending_indices = np.ascontiguousarray(
            np.column_stack([opp0, opp1, shared_edges[:, 0], shared_edges[:, 1]]),
            dtype=np.int32,
        )
        hinge_length = np.linalg.norm(
            rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]], axis=-1
        ).astype(np.float32)
    else:
        bending_indices = np.empty((0, 4), dtype=np.int32)
        hinge_length = np.empty(0, dtype=np.float32)

    rest_edge_length = np.maximum(
        np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1), 1e-8
    ).astype(np.float32)

    if pinned is None:
        pinned_arr = np.zeros(num_verts, dtype=bool)
    else:
        pinned_arr = np.ascontiguousarray(pinned, dtype=bool)

    if stitches is not None and len(stitches[0]) > 0:
        stitch_indices = np.ascontiguousarray(stitches[0], dtype=np.int32).reshape(-1, 3)
        stitch_ratios = np.ascontiguousarray(stitches[1], dtype=np.float32).reshape(-1)
        vt_filter, ee_filter = build_stitch_contact_filter_keys(
            faces, edges, num_verts, filter_rings, stitch_indices, stitch_ratios
        )
    else:
        stitch_indices = np.empty((0, 3), dtype=np.int32)
        stitch_ratios = np.empty(0, dtype=np.float32)
        vt_filter, ee_filter = build_contact_filter_keys(faces, edges, num_verts, filter_rings)

    if preserve_rest_angles and len(bending_indices) > 0:
        rest_bending_angle = compute_dihedral_angles(rest, bending_indices)
    else:
        rest_bending_angle = None

    def _opt_f32(arr: np.ndarray | None, expected_len: int) -> np.ndarray | None:
        if arr is None:
            return None
        out = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        return out if len(out) == expected_len else None

    if hinge_edge_ke_scale is None and vertex_bending_scale is not None and len(bending_indices) > 0:
        vbs = np.asarray(vertex_bending_scale, dtype=np.float32).reshape(-1)
        if len(vbs) == num_verts:
            hinge_edge_ke_scale = (0.5 * (vbs[bending_indices[:, 2]] + vbs[bending_indices[:, 3]])).astype(np.float32)

    return ClothModel(
        rest=rest,
        faces=faces,
        edges=edges,
        bending_indices=bending_indices,
        hinge_length=hinge_length,
        dm_inverse=dm_inv,
        face_area=area,
        vertex_area=vertex_area,
        rest_edge_length=rest_edge_length,
        pinned=pinned_arr,
        vt_filter=vt_filter,
        ee_filter=ee_filter,
        stitch_indices=stitch_indices,
        stitch_ratios=stitch_ratios,
        rest_bending_angle=rest_bending_angle,
        vertex_density_scale=_opt_f32(vertex_density_scale, num_verts),
        face_tri_ke_scale=_opt_f32(face_tri_ke_scale, len(faces)),
        face_tri_ka_scale=_opt_f32(face_tri_ka_scale, len(faces)),
        hinge_edge_ke_scale=_opt_f32(hinge_edge_ke_scale, len(bending_indices)),
        vertex_perm=perm,
        vertex_inv_perm=inv_perm,
        face_perm=face_order,
    )


def build_tet_model(
    rest: np.ndarray,
    tets: np.ndarray,
    pinned: np.ndarray | None = None,
    filter_rings: int = 2,
    skin_tets: np.ndarray | None = None,
    skin_weights: np.ndarray | None = None,
    tet_density_scale: np.ndarray | None = None,
    tet_stiffness_scale: np.ndarray | None = None,
) -> TetModel:
    """Precompute volumetric tetrahedral rest geometry, Dm^-1, and boundary surface."""
    rest = np.ascontiguousarray(rest, dtype=np.float32)
    tets = np.ascontiguousarray(tets, dtype=np.int32).reshape(-1, 4)
    num_verts = len(rest)

    # Ensure positive orientation for every tetrahedron
    corners = rest[tets].astype(np.float64)  # (T, 4, 3)
    dm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))  # (T, 3, 3) cols are e1, e2, e3
    dets = np.linalg.det(dm)
    flipped = dets < 0.0
    if np.any(flipped):
        tets = tets.copy()
        tets[flipped, 1], tets[flipped, 2] = tets[flipped, 2].copy(), tets[flipped, 1].copy()
        corners = rest[tets].astype(np.float64)
        dm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
        dets = np.linalg.det(dm)

    # Filter degenerate tets if any
    valid = dets > 1e-12
    if not np.all(valid):
        tets = np.ascontiguousarray(tets[valid], dtype=np.int32)
        dm = dm[valid]
        dets = dets[valid]
        if tet_density_scale is not None:
            tet_density_scale = np.asarray(tet_density_scale, dtype=np.float32)[valid]
        if tet_stiffness_scale is not None:
            tet_stiffness_scale = np.asarray(tet_stiffness_scale, dtype=np.float32)[valid]

    volume = np.ascontiguousarray(dets / 6.0, dtype=np.float32)
    dm_inv = np.ascontiguousarray(np.linalg.inv(dm), dtype=np.float32)

    td_scale = (
        np.ascontiguousarray(tet_density_scale, dtype=np.float32).reshape(-1)
        if tet_density_scale is not None and len(tet_density_scale) == len(tets)
        else None
    )
    ts_scale = (
        np.ascontiguousarray(tet_stiffness_scale, dtype=np.float32).reshape(-1)
        if tet_stiffness_scale is not None and len(tet_stiffness_scale) == len(tets)
        else None
    )

    vertex_volume = np.zeros(num_verts, dtype=np.float32)
    q_vol = (volume * td_scale if td_scale is not None else volume) * 0.25
    for c in range(4):
        np.add.at(vertex_volume, tets[:, c], q_vol)
    vertex_volume = np.maximum(vertex_volume, 1e-9)

    # Outward boundary faces (belong to exactly 1 tetrahedron)
    all_faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    sorted_f = np.sort(all_faces, axis=1)
    stride = int(num_verts) + 2
    keys = (
        sorted_f[:, 0].astype(np.int64) * (stride * stride)
        + sorted_f[:, 1].astype(np.int64) * stride
        + sorted_f[:, 2].astype(np.int64)
    )
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    boundary = counts[inv] == 1
    faces = np.ascontiguousarray(all_faces[boundary], dtype=np.int32)
    edges = _unique_edges(faces) if len(faces) else np.empty((0, 2), dtype=np.int32)
    graph_edges = _unique_edges(tets)

    rest_edge_length = (
        np.maximum(np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=-1), 1e-8).astype(np.float32)
        if len(edges)
        else np.empty(0, dtype=np.float32)
    )

    pinned_arr = (
        np.zeros(num_verts, dtype=bool)
        if pinned is None
        else np.ascontiguousarray(pinned, dtype=bool)
    )

    vt_filter, ee_filter = build_contact_filter_keys(faces, edges, num_verts, filter_rings)

    return TetModel(
        rest=rest,
        tets=tets,
        faces=faces,
        edges=edges,
        graph_edges=graph_edges,
        tet_dm_inverse=dm_inv,
        tet_volume=volume,
        vertex_volume=vertex_volume,
        rest_edge_length=rest_edge_length,
        pinned=pinned_arr,
        vt_filter=vt_filter,
        ee_filter=ee_filter,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        tet_density_scale=td_scale,
        tet_stiffness_scale=ts_scale,
    )
