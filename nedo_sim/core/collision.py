"""Self-collision (Spatial Hash + VT/EE contact + DAT penetration-free truncation) & Body colliders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import ClothModel, TetModel, mesh_topology


@dataclass
class ContactPairs:
    vertex_ids: np.ndarray  # (M_vt,) int32
    face_ids: np.ndarray    # (M_vt,) int32
    edge_a: np.ndarray      # (M_ee,) int32
    edge_b: np.ndarray      # (M_ee,) int32
    bucket_ends: np.ndarray | None = None  # optional (32,) int32 [16 VT, 16 EE]
    bucket_radius: float = 0.0


def _subset_bucket_ends(mask: np.ndarray, bends_16: np.ndarray) -> np.ndarray:
    """Remap cumulative 16-bucket end indices across a boolean mask without disturbing bucket order."""
    if len(mask) == 0:
        return np.zeros(16, dtype=np.int32)
    csum = np.cumsum(mask, dtype=np.int32)
    ends = np.clip(bends_16, 0, len(mask))
    return np.where(ends > 0, csum[np.maximum(ends - 1, 0)], 0).astype(np.int32)


def _filter_contact_pairs(
    pairs: ContactPairs,
    vt_mask: np.ndarray,
    ee_mask: np.ndarray | None = None,
) -> ContactPairs:
    v_ids = pairs.vertex_ids[vt_mask] if len(pairs.vertex_ids) else pairs.vertex_ids
    f_ids = pairs.face_ids[vt_mask] if len(pairs.face_ids) else pairs.face_ids
    if ee_mask is None:
        ea, eb = pairs.edge_a, pairs.edge_b
    else:
        ea = pairs.edge_a[ee_mask] if len(pairs.edge_a) else pairs.edge_a
        eb = pairs.edge_b[ee_mask] if len(pairs.edge_b) else pairs.edge_b
    bends = None
    brad = 0.0
    if pairs.bucket_ends is not None and pairs.bucket_radius > 0.0:
        vt_b = (
            _subset_bucket_ends(vt_mask, pairs.bucket_ends[:16])
            if len(pairs.vertex_ids)
            else np.zeros(16, dtype=np.int32)
        )
        if ee_mask is None:
            ee_b = pairs.bucket_ends[16:32].copy()
        else:
            ee_b = (
                _subset_bucket_ends(ee_mask, pairs.bucket_ends[16:32])
                if len(pairs.edge_a)
                else np.zeros(16, dtype=np.int32)
            )
        bends = np.concatenate([vt_b, ee_b]).astype(np.int32)
        brad = pairs.bucket_radius
    return ContactPairs(v_ids, f_ids, ea, eb, bucket_ends=bends, bucket_radius=brad)


@dataclass
class ContactSnapshot:
    reference: np.ndarray   # (N, 3) float32
    contacts: ContactPairs


def triangle_closest_point_batch(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized closest point on triangles (M, 3) to points p (M, 3). Returns (closest, bary)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    # Barycentric coordinates via Voronoi regions (Ericson, Real-Time Collision Detection)
    m = len(p)
    u = np.zeros(m, dtype=np.float32)
    v = np.zeros(m, dtype=np.float32)
    w = np.zeros(m, dtype=np.float32)

    # Region A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    u[m_a] = 1.0

    # Region B
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    v[m_b] = 1.0

    # Region AB
    vc = d1 * d4 - d3 * d2
    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1[m_ab] / np.maximum(d1[m_ab] - d3[m_ab], 1e-12)
    u[m_ab] = 1.0 - t_ab
    v[m_ab] = t_ab

    # Region C
    done = m_a | m_b | m_ab
    m_c = (~done) & (d6 >= 0.0) & (d5 <= d6)
    w[m_c] = 1.0

    # Region AC
    vb = d5 * d2 - d1 * d6
    done = done | m_c
    m_ac = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2[m_ac] / np.maximum(d2[m_ac] - d6[m_ac], 1e-12)
    u[m_ac] = 1.0 - t_ac
    w[m_ac] = t_ac

    # Region BC
    va = d3 * d6 - d5 * d4
    done = done | m_ac
    m_bc = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4[m_bc] - d3[m_bc]) / np.maximum((d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]), 1e-12)
    v[m_bc] = 1.0 - t_bc
    w[m_bc] = t_bc

    # Interior ABC
    done = done | m_bc
    m_in = ~done
    denom = np.maximum(va[m_in] + vb[m_in] + vc[m_in], 1e-12)
    v[m_in] = vb[m_in] / denom
    w[m_in] = vc[m_in] / denom
    u[m_in] = 1.0 - v[m_in] - w[m_in]

    bary = np.stack([u, v, w], axis=-1)
    closest = u[:, None] * a + v[:, None] * b + w[:, None] * c
    return closest, bary


def closest_point_edge_edge_batch(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized closest parameters (s, t) in [0, 1] between segments (a0,a1) and (b0,b1)."""
    a0_d = np.asarray(a0, dtype=np.float64)
    a1_d = np.asarray(a1, dtype=np.float64)
    b0_d = np.asarray(b0, dtype=np.float64)
    b1_d = np.asarray(b1, dtype=np.float64)
    d1 = a1_d - a0_d
    d2 = b1_d - b0_d
    r = a0_d - b0_d
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)

    deg_a = a <= 1e-24
    deg_e = e <= 1e-24
    ae = a * e
    denom = ae - b * b
    non_par = (denom > float(eps) * ae) & (denom > 1e-30) & (~deg_a) & (~deg_e)
    safe_denom = np.where(non_par, denom, 1.0)
    s = np.where(non_par, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)

    safe_e = np.where(deg_e, 1.0, e)
    safe_a = np.where(deg_a, 1.0, a)
    t = np.where(deg_e, 0.0, (b * s + f) / safe_e)

    t_low = (~deg_e) & (t < 0.0)
    t_high = (~deg_e) & (t > 1.0)
    t = np.clip(t, 0.0, 1.0)
    s = np.where(t_low, np.clip(-c / safe_a, 0.0, 1.0), s)
    s = np.where(t_high, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    s = np.where(deg_a, 0.0, np.where(deg_e, np.clip(-c / safe_a, 0.0, 1.0), s))
    t = np.where(deg_a & (~deg_e), np.clip(f / safe_e, 0.0, 1.0), t)
    t = np.where(deg_a & deg_e, 0.0, t)
    return s.astype(np.float32), t.astype(np.float32)


def detect_self_contacts_numpy(
    positions: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    vt_filter: np.ndarray,
    ee_filter: np.ndarray,
    query_radius: float,
    max_pairs: int = 32768,
) -> ContactPairs:
    """Fast spatial-hash broad-phase VT and EE candidate pair detection (pure NumPy)."""
    if len(faces) == 0 or query_radius <= 0.0:
        empty = np.empty(0, dtype=np.int32)
        return ContactPairs(empty, empty, empty, empty)

    cell_size = max(float(query_radius) * 1.5, 1e-4)
    inv_cell = 1.0 / cell_size

    # Hash vertices into grid cells
    v_cell = np.floor(positions * inv_cell).astype(np.int64)
    cell_verts: dict[tuple[int, int, int], list[int]] = {}
    for v_id, (cx, cy, cz) in enumerate(v_cell.tolist()):
        cell_verts.setdefault((cx, cy, cz), []).append(v_id)

    # VT candidates: query triangle expanded AABB against vertex hash
    tri_pts = positions[faces]
    tri_lo = np.floor((tri_pts.min(axis=1) - query_radius) * inv_cell).astype(np.int64)
    tri_hi = np.floor((tri_pts.max(axis=1) + query_radius) * inv_cell).astype(np.int64)

    vt_v: list[int] = []
    vt_f: list[int] = []
    num_faces = len(faces)
    has_vt_filter = len(vt_filter) > 0

    for f_id in range(num_faces):
        lx, ly, lz = tri_lo[f_id].tolist()
        hx, hy, hz = tri_hi[f_id].tolist()
        if (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1) > 64:
            # Oversized triangle fallback: vectorized AABB check against all vertices
            t_min = tri_pts[f_id].min(axis=0)
            t_max = tri_pts[f_id].max(axis=0)
            gap = np.maximum(np.maximum(t_min - positions, positions - t_max), 0.0)
            hits = np.nonzero(np.sum(gap * gap, axis=-1) <= query_radius * query_radius)[0]
            for v_id in hits.tolist():
                vt_v.append(v_id)
                vt_f.append(f_id)
            continue
        for cx in range(lx, hx + 1):
            for cy in range(ly, hy + 1):
                for cz in range(lz, hz + 1):
                    bucket = cell_verts.get((cx, cy, cz))
                    if bucket:
                        for v_id in bucket:
                            vt_v.append(v_id)
                            vt_f.append(f_id)

    if vt_v:
        v_arr = np.array(vt_v, dtype=np.int32)
        f_arr = np.array(vt_f, dtype=np.int32)
        if has_vt_filter:
            keys = v_arr.astype(np.int64) * num_faces + f_arr.astype(np.int64)
            idx = np.searchsorted(vt_filter, keys)
            idx_safe = np.minimum(idx, len(vt_filter) - 1)
            keep = vt_filter[idx_safe] != keys
            v_arr = v_arr[keep]
            f_arr = f_arr[keep]
    else:
        v_arr = np.empty(0, dtype=np.int32)
        f_arr = np.empty(0, dtype=np.int32)

    # EE candidates: hash edges into cells
    e_pts = positions[edges]
    edge_min = e_pts.min(axis=1)
    edge_max = e_pts.max(axis=1)
    e_lo = np.floor((edge_min - query_radius * 0.5) * inv_cell).astype(np.int64)
    e_hi = np.floor((edge_max + query_radius * 0.5) * inv_cell).astype(np.int64)

    cell_edges: dict[tuple[int, int, int], list[int]] = {}
    ee_a_list: list[int] = []
    ee_b_list: list[int] = []
    seen_ee: set[int] = set()
    num_edges = len(edges)

    # Caps preserve the 27-cell cutoff without overflowing a huge AABB's volume.
    oversized = np.prod(np.minimum(e_hi - e_lo + 1, 28), axis=1) > 27
    edge_ids = np.arange(num_edges)

    for e_id in range(num_edges):
        if oversized[e_id]:
            # Oversized edges never enter the hash. Query every regular edge
            # and subsequent oversized edges so the result is independent of order.
            gap = np.maximum(np.maximum(edge_min[e_id] - edge_max, edge_min - edge_max[e_id]), 0.0)
            in_range = np.sum(gap * gap, axis=-1) <= query_radius * query_radius
            hits = edge_ids[in_range & (~oversized | (edge_ids > e_id))]
            ee_a_list.extend(np.minimum(e_id, hits).tolist())
            ee_b_list.extend(np.maximum(e_id, hits).tolist())
            continue
        lx, ly, lz = e_lo[e_id].tolist()
        hx, hy, hz = e_hi[e_id].tolist()
        for cx in range(lx, hx + 1):
            for cy in range(ly, hy + 1):
                for cz in range(lz, hz + 1):
                    key_c = (cx, cy, cz)
                    bucket = cell_edges.get(key_c)
                    if bucket is not None:
                        for other in bucket:
                            pair_key = other * num_edges + e_id
                            if pair_key not in seen_ee:
                                seen_ee.add(pair_key)
                                ee_a_list.append(other)
                                ee_b_list.append(e_id)
                        bucket.append(e_id)
                    else:
                        cell_edges[key_c] = [e_id]

    if ee_a_list:
        ea_arr = np.array(ee_a_list, dtype=np.int32)
        eb_arr = np.array(ee_b_list, dtype=np.int32)
        if len(ee_filter) > 0:
            keys = ea_arr.astype(np.int64) * num_edges + eb_arr.astype(np.int64)
            idx = np.searchsorted(ee_filter, keys)
            idx_safe = np.minimum(idx, len(ee_filter) - 1)
            keep = ee_filter[idx_safe] != keys
            ea_arr = ea_arr[keep]
            eb_arr = eb_arr[keep]
    else:
        ea_arr = np.empty(0, dtype=np.int32)
        eb_arr = np.empty(0, dtype=np.int32)

    return ContactPairs(v_arr, f_arr, ea_arr, eb_arr)


def cloth_contact_gradient_numpy(
    x: np.ndarray,
    current: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    pairs: ContactPairs,
    radius: float,
    stiffness: float,
    friction: float,
    friction_eps: float,
    dt: float,
    edge_eps: float,
    grad: np.ndarray,
) -> None:
    """Vectorized VT + EE self-collision contact & friction gradient (accumulates into grad)."""
    if stiffness <= 0.0 or radius <= 0.0:
        return
    eps = float(friction_eps * dt)
    r_f = np.float32(radius)
    k_over_r = np.float32(stiffness / max(radius, 1e-8))

    # Vertex-Triangle pairs
    if len(pairs.vertex_ids) > 0:
        v = pairs.vertex_ids
        f = faces[pairs.face_ids]
        p = x[v]
        a, b, c = x[f[:, 0]], x[f[:, 1]], x[f[:, 2]]
        # Quick AABB cull
        lo = np.minimum(a, np.minimum(b, c))
        hi = np.maximum(a, np.maximum(b, c))
        gap_v = np.maximum(np.maximum(lo - p, p - hi), np.float32(0.0))
        keep = np.sum(gap_v * gap_v, axis=-1) < r_f * r_f
        if np.any(keep):
            v_k = v[keep]
            f_k = f[keep]
            closest, bary = triangle_closest_point_batch(a[keep], b[keep], c[keep], p[keep])
            sep = p[keep] - closest
            dist = np.linalg.norm(sep, axis=-1)
            act = (dist > 1e-9) & (dist < r_f)
            if np.any(act):
                v_a = v_k[act]
                f_a = f_k[act]
                d_a = dist[act]
                normal = sep[act] / d_a[:, None]
                pen = r_f - d_a
                load = k_over_r * pen * pen
                force = -load[:, None] * normal

                bary_a = bary[act]
                w0 = np.ones((len(v_a), 1), dtype=np.float32)
                w1, w2, w3 = -bary_a[:, 0:1], -bary_a[:, 1:2], -bary_a[:, 2:3]

                if friction > 0.0:
                    rel = (
                        (x[v_a] - current[v_a])
                        + w1 * (x[f_a[:, 0]] - current[f_a[:, 0]])
                        + w2 * (x[f_a[:, 1]] - current[f_a[:, 1]])
                        + w3 * (x[f_a[:, 2]] - current[f_a[:, 2]])
                    )
                    tang = rel - np.sum(rel * normal, axis=-1, keepdims=True) * normal
                    td = np.linalg.norm(tang, axis=-1)
                    ratio = np.minimum(td / max(eps, 1e-12), np.float32(1.0))
                    fl = np.float32(friction) * load
                    deriv = np.where(td < eps, fl * ratio * (np.float32(2.0) - ratio), fl)
                    inv_td = np.where(td > 1e-12, np.float32(1.0) / np.maximum(td, np.float32(1e-12)), np.float32(0.0))
                    fg = (deriv * inv_td)[:, None] * tang
                    fg -= np.sum(fg * normal, axis=-1, keepdims=True) * normal
                    force = force + fg

                np.add.at(grad, v_a, force)
                np.add.at(grad, f_a[:, 0], w1 * force)
                np.add.at(grad, f_a[:, 1], w2 * force)
                np.add.at(grad, f_a[:, 2], w3 * force)

    # Edge-Edge pairs
    if len(pairs.edge_a) > 0:
        e0 = edges[pairs.edge_a]
        e1 = edges[pairs.edge_b]
        a0, a1 = x[e0[:, 0]], x[e0[:, 1]]
        b0, b1 = x[e1[:, 0]], x[e1[:, 1]]
        lo0, hi0 = np.minimum(a0, a1), np.maximum(a0, a1)
        lo1, hi1 = np.minimum(b0, b1), np.maximum(b0, b1)
        gap_v = np.maximum(np.maximum(lo0 - hi1, lo1 - hi0), np.float32(0.0))
        keep = np.sum(gap_v * gap_v, axis=-1) < r_f * r_f
        if np.any(keep):
            e0_k, e1_k = e0[keep], e1[keep]
            a0_k, a1_k, b0_k, b1_k = a0[keep], a1[keep], b0[keep], b1[keep]
            s, t = closest_point_edge_edge_batch(a0_k, a1_k, b0_k, b1_k, edge_eps)
            sep = (a0_k + s[:, None] * (a1_k - a0_k)) - (b0_k + t[:, None] * (b1_k - b0_k))
            dist = np.linalg.norm(sep, axis=-1)
            act = (dist > 1e-9) & (dist < r_f)
            if np.any(act):
                e0_a, e1_a = e0_k[act], e1_k[act]
                d_a = dist[act]
                normal = sep[act] / d_a[:, None]
                pen = r_f - d_a
                load = k_over_r * pen * pen
                force = -load[:, None] * normal

                sa, ta = s[act, None], t[act, None]
                w0, w1, w2, w3 = 1.0 - sa, sa, ta - 1.0, -ta

                if friction > 0.0:
                    rel = (
                        w0 * (x[e0_a[:, 0]] - current[e0_a[:, 0]])
                        + w1 * (x[e0_a[:, 1]] - current[e0_a[:, 1]])
                        + w2 * (x[e1_a[:, 0]] - current[e1_a[:, 0]])
                        + w3 * (x[e1_a[:, 1]] - current[e1_a[:, 1]])
                    )
                    tang = rel - np.sum(rel * normal, axis=-1, keepdims=True) * normal
                    td = np.linalg.norm(tang, axis=-1)
                    ratio = np.minimum(td / max(eps, 1e-12), np.float32(1.0))
                    fl = np.float32(friction) * load
                    deriv = np.where(td < eps, fl * ratio * (np.float32(2.0) - ratio), fl)
                    inv_td = np.where(td > 1e-12, np.float32(1.0) / np.maximum(td, np.float32(1e-12)), np.float32(0.0))
                    fg = (deriv * inv_td)[:, None] * tang
                    fg -= np.sum(fg * normal, axis=-1, keepdims=True) * normal
                    force = force + fg

                np.add.at(grad, e0_a[:, 0], w0 * force)
                np.add.at(grad, e0_a[:, 1], w1 * force)
                np.add.at(grad, e1_a[:, 0], w2 * force)
                np.add.at(grad, e1_a[:, 1], w3 * force)


_DAT_SMALL_LEN_EPS = 1.0e-9
_DAT_SEPARATION_EPS = 1.0e-6
_DAT_FP32_EPS = 1.1920929e-7
_DAT_ULP_FACTOR = 4.0
_DAT_MARGIN_SCALE = 1.0 / 0.94


def _dat_separation_eps(scale: np.ndarray) -> np.ndarray:
    return np.maximum(np.float32(_DAT_SEPARATION_EPS), np.float32(_DAT_ULP_FACTOR * _DAT_FP32_EPS) * scale).astype(np.float32)


def _dat_expand_box_batch(lo: np.ndarray, hi: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(np.float32(1.0), np.maximum(np.max(np.abs(lo), axis=-1), np.max(np.abs(hi), axis=-1)))
    extent = np.max(hi - lo, axis=-1)
    sep_eps = _dat_separation_eps(scale)
    pad = (motion + np.float32(24.0) * sep_eps + np.float32(0.01) * extent) * np.float32(_DAT_MARGIN_SCALE) + np.float32(1.0e-5) * scale
    return (lo - pad[:, None]).astype(np.float32), (hi + pad[:, None]).astype(np.float32)


def _dat_aabbs_separated_batch(lo0: np.ndarray, hi0: np.ndarray, lo1: np.ndarray, hi1: np.ndarray) -> np.ndarray:
    return np.any((hi0 < lo1) | (hi1 < lo0), axis=-1)


def _dat_certify_separator_batch(
    raw_n: np.ndarray, pos_verts: np.ndarray, neg_verts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = len(raw_n)
    length = np.linalg.norm(raw_n, axis=-1)
    ok_len = length > _DAT_SMALL_LEN_EPS
    n = np.where(ok_len[:, None], raw_n / np.maximum(length, 1e-30)[:, None], np.float32(0.0)).astype(np.float32)

    origin = neg_verts[:, 0:1, :]
    pos_proj = np.sum(n[:, None, :] * (pos_verts - origin), axis=-1)
    pos_min = pos_proj.min(axis=-1)

    neg_proj = np.sum(n[:, None, :] * (neg_verts - origin), axis=-1)
    neg_idx = np.argmax(neg_proj, axis=-1)
    rows = np.arange(m)
    neg_max = neg_proj[rows, neg_idx]
    neg_support = neg_verts[rows, neg_idx]

    gap = (pos_min - neg_max).astype(np.float32)
    valid = ok_len & (gap > 0.0)
    return valid, n, neg_support, gap


def _dat_certify_unoriented_batch(
    axis: np.ndarray, pos_verts: np.ndarray, neg_verts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid, n, sup, gap = _dat_certify_separator_batch(axis, pos_verts, neg_verts)
    if np.all(valid):
        return valid, n, sup, gap
    inv = ~valid
    v2, n2, s2, g2 = _dat_certify_separator_batch(-axis[inv], pos_verts[inv], neg_verts[inv])
    valid[inv] = v2
    n[inv] = n2
    sup[inv] = s2
    gap[inv] = g2
    return valid, n, sup, gap


def _dat_feature_cross_batch(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u2 = np.sum(u * u, axis=-1)
    v2 = np.sum(v * v, axis=-1)
    c = np.cross(u, v)
    c2 = np.sum(c * c, axis=-1)
    ok = (u2 > _DAT_SMALL_LEN_EPS ** 2) & (v2 > _DAT_SMALL_LEN_EPS ** 2) & (c2 > 1.0e-8 * u2 * v2)
    return np.where(ok[:, None], c / np.sqrt(np.maximum(c2, 1e-30))[:, None], np.float32(0.0)).astype(np.float32)


def _dat_closest_on_segment_batch(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    d2 = np.sum(d * d, axis=-1)
    pa = p - a
    pb = p - b
    use_a = np.sum(pa * pa, axis=-1) <= np.sum(pb * pb, axis=-1)
    safe_d2 = np.maximum(d2, 1e-30)
    t_a = np.clip(np.sum(pa * d, axis=-1) / safe_d2, 0.0, 1.0)[:, None]
    t_b = np.clip(np.sum(pb * (-d), axis=-1) / safe_d2, 0.0, 1.0)[:, None]
    res = np.where(use_a[:, None], a + t_a * d, b - t_b * d)
    return np.where((d2 > _DAT_SMALL_LEN_EPS ** 2)[:, None], res, a).astype(np.float32)


def _dat_vt_separator_batch(
    pv: np.ndarray, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, eps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_verts = pv[:, None, :]
    neg_verts = np.stack([p0, p1, p2], axis=1)
    closest, _ = triangle_closest_point_batch(p0, p1, p2, pv)
    axis0 = pv - closest

    best_valid, best_n, best_sup, best_gap = _dat_certify_unoriented_batch(axis0, pos_verts, neg_verts)
    best_gap = np.where(best_valid, best_gap, np.float32(0.0))
    need_fb = (~best_valid) | (best_gap < 2.0 * eps)

    if np.any(need_fb):
        pv_s, p0_s, p1_s, p2_s = pos_verts[need_fb], p0[need_fb], p1[need_fb], p2[need_fb]
        neg_s = neg_verts[need_fb]
        ba, ca, cb = p1_s - p0_s, p2_s - p0_s, p2_s - p1_s
        face_n = _dat_feature_cross_batch(ba, ca)
        cand_axes = (
            face_n,
            np.cross(face_n, ba),
            np.cross(face_n, ca),
            np.cross(face_n, cb),
        )
        bn_s = best_n[need_fb]
        bs_s = best_sup[need_fb]
        bg_s = best_gap[need_fb]
        for ax in cand_axes:
            v, n, sup, gap = _dat_certify_unoriented_batch(ax, pv_s, neg_s)
            better = v & (gap > bg_s)
            if np.any(better):
                bn_s = np.where(better[:, None], n, bn_s)
                bs_s = np.where(better[:, None], sup, bs_s)
                bg_s = np.where(better, gap, bg_s)
        best_n[need_fb] = bn_s
        best_sup[need_fb] = bs_s
        best_gap[need_fb] = bg_s

    return best_n, best_sup, best_gap


def _dat_ee_separator_batch(
    pa0: np.ndarray, pa1: np.ndarray, pb0: np.ndarray, pb1: np.ndarray, eps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da, db = pa1 - pa0, pb1 - pb0
    s, t = closest_point_edge_edge_batch(pa0, pa1, pb0, pb1, eps=1.0e-12)
    axis0 = (pa0 + s[:, None] * da) - (pb0 + t[:, None] * db)
    pos_verts = np.stack([pa0, pa1], axis=1)
    neg_verts = np.stack([pb0, pb1], axis=1)

    best_valid, best_n, best_sup, best_gap = _dat_certify_unoriented_batch(axis0, pos_verts, neg_verts)
    best_gap = np.where(best_valid, best_gap, np.float32(0.0))
    need_fb = (~best_valid) | (best_gap < 2.0 * eps)

    if np.any(need_fb):
        pos_s, neg_s = pos_verts[need_fb], neg_verts[need_fb]
        pa0_s, pa1_s, pb0_s, pb1_s = pa0[need_fb], pa1[need_fb], pb0[need_fb], pb1[need_fb]
        da_s, db_s, ax0_s = da[need_fb], db[need_fb], axis0[need_fb]
        da2 = np.sum(da_s * da_s, axis=-1)
        db2 = np.sum(db_s * db_s, axis=-1)
        cross_ax = _dat_feature_cross_batch(db_s, da_s)
        perp_a = np.where(
            (da2 > _DAT_SMALL_LEN_EPS ** 2)[:, None],
            ax0_s - (np.sum(ax0_s * da_s, axis=-1) / np.maximum(da2, 1e-30))[:, None] * da_s,
            np.float32(0.0),
        )
        perp_b = np.where(
            (db2 > _DAT_SMALL_LEN_EPS ** 2)[:, None],
            ax0_s - (np.sum(ax0_s * db_s, axis=-1) / np.maximum(db2, 1e-30))[:, None] * db_s,
            np.float32(0.0),
        )
        cand_axes = (
            cross_ax,
            pa0_s - _dat_closest_on_segment_batch(pa0_s, pb0_s, pb1_s),
            pa1_s - _dat_closest_on_segment_batch(pa1_s, pb0_s, pb1_s),
            _dat_closest_on_segment_batch(pb0_s, pa0_s, pa1_s) - pb0_s,
            _dat_closest_on_segment_batch(pb1_s, pa0_s, pa1_s) - pb1_s,
            perp_a,
            perp_b,
        )
        bn_s = best_n[need_fb]
        bs_s = best_sup[need_fb]
        bg_s = best_gap[need_fb]
        for ax in cand_axes:
            v, n, sup, gap = _dat_certify_unoriented_batch(ax, pos_s, neg_s)
            better = v & (gap > bg_s)
            if np.any(better):
                bn_s = np.where(better[:, None], n, bn_s)
                bs_s = np.where(better[:, None], sup, bs_s)
                bg_s = np.where(better, gap, bg_s)
        best_n[need_fb] = bn_s
        best_sup[need_fb] = bs_s
        best_gap[need_fb] = bg_s

    return best_n, best_sup, best_gap


def _dat_division_plane_batch(
    n: np.ndarray, neg_support: np.ndarray, gap: np.ndarray,
    pos_app: np.ndarray, neg_app: np.ndarray, eps: np.ndarray
) -> np.ndarray:
    wide = gap >= 2.0 * eps
    tot = pos_app + neg_app
    raw_r = np.where(tot > 0.0, neg_app / np.maximum(tot, 1e-30), np.float32(0.5))
    lo = np.maximum(np.float32(0.05), eps / np.maximum(gap, np.float32(1e-30)))
    clamped_r = np.clip(raw_r, lo, np.float32(1.0) - lo)
    ratio = np.where(wide, clamped_r, np.float32(0.5)).astype(np.float32)
    return (neg_support + (ratio * gap)[:, None] * n).astype(np.float32)


def _dat_clip_side(
    fractions: np.ndarray, ids: np.ndarray, pos: np.ndarray, dvec: np.ndarray,
    n: np.ndarray, plane: np.ndarray, sign: float, gamma: float, eps: np.ndarray
) -> None:
    nn = np.float32(sign) * n
    s0 = np.sum(nn * (pos - plane), axis=-1) - eps
    s1 = s0 + np.sum(nn * dvec, axis=-1)
    freeze = (s0 < 0.0) & (s1 < s0)
    if np.any(freeze):
        fractions[ids[freeze]] = np.float32(0.0)
    hit = (s0 >= 0.0) & (s1 < 0.0)
    if np.any(hit):
        denom = np.maximum(s0[hit] - s1[hit], np.float32(1e-30))
        t_clip = np.clip(s0[hit] / denom * np.float32(gamma), 0.0, 1.0).astype(np.float32)
        np.minimum.at(fractions, ids[hit], t_clip)


def dat_project_numpy(
    snapshot: ContactSnapshot,
    proposed: np.ndarray,
    current: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    query_radius: float,
    gamma: float = 0.85,
) -> tuple[np.ndarray, bool]:
    """Divide and Truncate (DAT) penetration-free projection (vectorized NumPy)."""
    disp = (proposed - current).astype(np.float32, copy=False)
    fractions = np.ones(len(current), dtype=np.float32)
    pairs = snapshot.contacts

    v_lo, v_hi = _dat_expand_box_batch(current, current, np.linalg.norm(disp, axis=-1))

    # VT separating-plane truncation
    if len(pairs.vertex_ids) > 0 and len(faces) > 0:
        tri_p = current[faces]
        tri_d = disp[faces]
        f_motion = np.sqrt(np.max(np.sum(tri_d * tri_d, axis=-1), axis=1))
        f_lo, f_hi = _dat_expand_box_batch(tri_p.min(axis=1), tri_p.max(axis=1), f_motion)

        v = pairs.vertex_ids
        fid = pairs.face_ids
        keep = ~_dat_aabbs_separated_batch(v_lo[v], v_hi[v], f_lo[fid], f_hi[fid])
        if np.any(keep):
            v_k = v[keep]
            f_k = faces[fid[keep]]
            dv_k = disp[v_k]
            d0_k, d1_k, d2_k = disp[f_k[:, 0]], disp[f_k[:, 1]], disp[f_k[:, 2]]
            moving = (
                (np.sum(dv_k * dv_k, axis=-1) > 0.0)
                | (np.sum(d0_k * d0_k, axis=-1) > 0.0)
                | (np.sum(d1_k * d1_k, axis=-1) > 0.0)
                | (np.sum(d2_k * d2_k, axis=-1) > 0.0)
            )
            if np.any(moving):
                v_i = v_k[moving]
                f_i = f_k[moving]
                pv_i = current[v_i]
                p0_i, p1_i, p2_i = current[f_i[:, 0]], current[f_i[:, 1]], current[f_i[:, 2]]
                dv_i = dv_k[moving]
                d0_i, d1_i, d2_i = d0_k[moving], d1_k[moving], d2_k[moving]

                pts_stack = np.stack([pv_i, p0_i, p1_i, p2_i], axis=1)
                scale = np.maximum(np.float32(1.0), np.max(np.abs(pts_stack), axis=(1, 2)))
                eps = _dat_separation_eps(scale)

                n, support, gap = _dat_vt_separator_batch(pv_i, p0_i, p1_i, p2_i, eps)
                sep_ok = gap > 0.0
                if np.any(sep_ok):
                    n, support, gap, eps = n[sep_ok], support[sep_ok], gap[sep_ok], eps[sep_ok]
                    v_i, f_i = v_i[sep_ok], f_i[sep_ok]
                    pv_i, p0_i, p1_i, p2_i = pv_i[sep_ok], p0_i[sep_ok], p1_i[sep_ok], p2_i[sep_ok]
                    dv_i, d0_i, d1_i, d2_i = dv_i[sep_ok], d0_i[sep_ok], d1_i[sep_ok], d2_i[sep_ok]

                    v_app = np.maximum(-np.sum(n * dv_i, axis=-1), np.float32(0.0))
                    t_app = np.maximum(
                        np.maximum(np.sum(n * d0_i, axis=-1), np.sum(n * d1_i, axis=-1)),
                        np.maximum(np.sum(n * d2_i, axis=-1), np.float32(0.0)),
                    )
                    plane = _dat_division_plane_batch(n, support, gap, v_app, t_app, eps)

                    _dat_clip_side(fractions, v_i, pv_i, dv_i, n, plane, 1.0, gamma, eps)
                    _dat_clip_side(fractions, f_i[:, 0], p0_i, d0_i, n, plane, -1.0, gamma, eps)
                    _dat_clip_side(fractions, f_i[:, 1], p1_i, d1_i, n, plane, -1.0, gamma, eps)
                    _dat_clip_side(fractions, f_i[:, 2], p2_i, d2_i, n, plane, -1.0, gamma, eps)

    # EE separating-plane truncation
    if len(pairs.edge_a) > 0 and len(edges) > 0:
        edge_p = current[edges]
        edge_d = disp[edges]
        e_motion = np.sqrt(np.max(np.sum(edge_d * edge_d, axis=-1), axis=1))
        e_lo, e_hi = _dat_expand_box_batch(edge_p.min(axis=1), edge_p.max(axis=1), e_motion)

        ea_ids = pairs.edge_a
        eb_ids = pairs.edge_b
        keep = ~_dat_aabbs_separated_batch(e_lo[ea_ids], e_hi[ea_ids], e_lo[eb_ids], e_hi[eb_ids])
        if np.any(keep):
            ea_k = edges[ea_ids[keep]]
            eb_k = edges[eb_ids[keep]]
            da0_k, da1_k = disp[ea_k[:, 0]], disp[ea_k[:, 1]]
            db0_k, db1_k = disp[eb_k[:, 0]], disp[eb_k[:, 1]]
            moving = (
                (np.sum(da0_k * da0_k, axis=-1) > 0.0)
                | (np.sum(da1_k * da1_k, axis=-1) > 0.0)
                | (np.sum(db0_k * db0_k, axis=-1) > 0.0)
                | (np.sum(db1_k * db1_k, axis=-1) > 0.0)
            )
            if np.any(moving):
                ea_i, eb_i = ea_k[moving], eb_k[moving]
                pa0_i, pa1_i = current[ea_i[:, 0]], current[ea_i[:, 1]]
                pb0_i, pb1_i = current[eb_i[:, 0]], current[eb_i[:, 1]]
                da0_i, da1_i = da0_k[moving], da1_k[moving]
                db0_i, db1_i = db0_k[moving], db1_k[moving]

                pts_stack = np.stack([pa0_i, pa1_i, pb0_i, pb1_i], axis=1)
                scale = np.maximum(np.float32(1.0), np.max(np.abs(pts_stack), axis=(1, 2)))
                eps = _dat_separation_eps(scale)

                n, support, gap = _dat_ee_separator_batch(pa0_i, pa1_i, pb0_i, pb1_i, eps)
                sep_ok = gap > 0.0
                if np.any(sep_ok):
                    n, support, gap, eps = n[sep_ok], support[sep_ok], gap[sep_ok], eps[sep_ok]
                    ea_i, eb_i = ea_i[sep_ok], eb_i[sep_ok]
                    pa0_i, pa1_i, pb0_i, pb1_i = pa0_i[sep_ok], pa1_i[sep_ok], pb0_i[sep_ok], pb1_i[sep_ok]
                    da0_i, da1_i, db0_i, db1_i = da0_i[sep_ok], da1_i[sep_ok], db0_i[sep_ok], db1_i[sep_ok]

                    a_app = np.maximum(np.maximum(-np.sum(n * da0_i, axis=-1), -np.sum(n * da1_i, axis=-1)), np.float32(0.0))
                    b_app = np.maximum(np.maximum(np.sum(n * db0_i, axis=-1), np.sum(n * db1_i, axis=-1)), np.float32(0.0))
                    plane = _dat_division_plane_batch(n, support, gap, a_app, b_app, eps)

                    _dat_clip_side(fractions, ea_i[:, 0], pa0_i, da0_i, n, plane, 1.0, gamma, eps)
                    _dat_clip_side(fractions, ea_i[:, 1], pa1_i, da1_i, n, plane, 1.0, gamma, eps)
                    _dat_clip_side(fractions, eb_i[:, 0], pb0_i, db0_i, n, plane, -1.0, gamma, eps)
                    _dat_clip_side(fractions, eb_i[:, 1], pb1_i, db1_i, n, plane, -1.0, gamma, eps)

    # Apply conservative sphere budget relative to snapshot.reference
    radius = gamma * query_radius * 0.5
    direction = disp * fractions[:, None]
    offset = current - snapshot.reference
    target_offset = offset + direction
    dist_after = np.linalg.norm(target_offset, axis=-1)
    exceed = dist_after > radius
    budget = np.ones(len(current), dtype=np.float32)
    if np.any(exceed):
        d_ex = direction[exceed]
        o_ex = offset[exceed]
        a_q = np.sum(d_ex * d_ex, axis=-1)
        b_q = 2.0 * np.sum(o_ex * d_ex, axis=-1)
        c_q = np.sum(o_ex * o_ex, axis=-1) - radius * radius
        disc = np.sqrt(np.maximum(b_q * b_q - 4.0 * a_q * c_q, 0.0))
        root = np.where(
            b_q >= 0.0,
            -2.0 * c_q / np.maximum(b_q + disc, 1e-30),
            (-b_q + disc) / np.maximum(2.0 * a_q, 1e-30),
        )
        budget[exceed] = np.clip(root, 0.0, 1.0).astype(np.float32)

    positions = (current + direction * budget[:, None]).astype(np.float32)
    needs_refresh = bool(np.any(budget < 1.0) or np.any(np.linalg.norm(positions - snapshot.reference, axis=-1) >= radius * (1.0 - 1e-6)))
    return positions, needs_refresh


def _remap_filter_keys(
    keys: np.ndarray, old_cols: int, new_cols: int, row_offset: int = 0, col_offset: int = 0
) -> np.ndarray:
    if len(keys) == 0 or old_cols <= 0:
        return np.empty(0, dtype=np.int64)
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


def _query_aabb_pairs(
    lo: np.ndarray, hi: np.ndarray, other_lo: np.ndarray, other_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find overlapping boxes by partitioning the first set and culling at each split."""
    centers = lo + (hi - lo) * 0.5
    pairs = []

    def visit(ids: np.ndarray, other_ids: np.ndarray) -> None:
        keep = ~_dat_aabbs_separated_batch(
            lo[ids].min(axis=0), hi[ids].max(axis=0), other_lo[other_ids], other_hi[other_ids]
        )
        other_ids = other_ids[keep]
        if not len(other_ids):
            return
        if len(ids) <= 16:
            a, b = np.nonzero(~_dat_aabbs_separated_batch(
                lo[ids, None], hi[ids, None], other_lo[other_ids], other_hi[other_ids]
            ))
            if len(a):
                pairs.append((ids[a], other_ids[b]))
            return
        axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
        mid = len(ids) // 2
        ids = ids[np.argpartition(centers[ids, axis], mid)]
        visit(ids[:mid], other_ids)
        visit(ids[mid:], other_ids)

    if len(lo) and len(other_lo):
        visit(np.arange(len(lo), dtype=np.int32), np.arange(len(other_lo), dtype=np.int32))
    if not pairs:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty
    left, right = zip(*pairs)
    return np.concatenate(left), np.concatenate(right)


def _swept_cloth_conflicts(
    current: np.ndarray, proposed: np.ndarray,
    faces: np.ndarray, edges: np.ndarray, vt_filter: np.ndarray, ee_filter: np.ndarray,
    margin: float,
    *,
    cross_only: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Find vertices in pairs that lose their separating plane during a sweep."""
    lo = np.minimum(current, proposed) - margin
    hi = np.maximum(current, proposed) + margin
    moved = np.any(current != proposed, axis=1)
    conflicts = []

    def check(left: np.ndarray, right: np.ndarray, filter_keys: np.ndarray, *, edge_pairs: bool = False) -> None:
        left_lo, left_hi = lo[left].min(axis=1), hi[left].max(axis=1)
        right_lo, right_hi = lo[right].min(axis=1), hi[right].max(axis=1)
        moved_left = moved[left].any(axis=1)
        left_moving = np.flatnonzero(moved_left)
        left_static = np.flatnonzero(~moved_left)
        right_moving = np.flatnonzero(moved[right].any(axis=1))

        # Test moving primitives against all neighbors and test static primitives
        # only against moving neighbors. Static pairs cannot block the sweep.
        a, b = _query_aabb_pairs(left_lo[left_moving], left_hi[left_moving], right_lo, right_hi)
        c, d = _query_aabb_pairs(
            left_lo[left_static], left_hi[left_static], right_lo[right_moving], right_hi[right_moving],
        )
        a, b = np.concatenate([left_moving[a], left_static[c]]), np.concatenate([b, right_moving[d]])
        if edge_pairs:
            keep = a < b
            a, b = a[keep], b[keep]
        if cross_only is not None:
            nv, nf, ne = cross_only
            keep = ((a < ne) != (b < ne)) if edge_pairs else ((a < nv) != (b < nf))
            a, b = a[keep], b[keep]
        keys = a.astype(np.int64) * len(right) + b
        keep = ~np.isin(keys, filter_keys)
        left_ids, right_ids = left[a[keep]], right[b[keep]]
        if not len(left_ids):
            return

        p, q = current[left_ids], current[right_ids]
        scale = np.maximum(np.abs(p).max(axis=(1, 2)), np.abs(q).max(axis=(1, 2)))
        eps = _dat_separation_eps(scale)
        if edge_pairs:
            axis, _, start_gap = _dat_ee_separator_batch(*p.transpose(1, 0, 2), *q.transpose(1, 0, 2), eps)
        else:
            axis, _, start_gap = _dat_vt_separator_batch(p[:, 0], *q.transpose(1, 0, 2), eps)
        end_p, end_q = proposed[left_ids], proposed[right_ids]
        origin = end_q[:, :1]
        end_gap = (
            np.einsum("ijk,ik->ij", end_p - origin, axis).min(axis=1)
            - np.einsum("ijk,ik->ij", end_q - origin, axis).max(axis=1)
        )
        # A common axis separating both endpoints also separates the linear sweep.
        lost_gap = (start_gap > 0.0) & (end_gap < np.minimum(start_gap, eps))
        conflicts.extend((left_ids[lost_gap].ravel(), right_ids[lost_gap].ravel()))

    check(np.arange(len(current))[:, None], faces, vt_filter)
    check(edges, edges, ee_filter, edge_pairs=True)
    return np.unique(np.concatenate(conflicts)) if conflicts else np.empty(0, dtype=np.int32)


class JointBodyDAT:
    """Coupled deformable-and-collider DAT + cross-contact (adapted from upstream nedo.collision.joint)."""

    def __init__(
        self,
        deform_rest: np.ndarray,
        deform_faces: np.ndarray,
        deform_edges: np.ndarray,
        deform_vt_filter: np.ndarray,
        deform_ee_filter: np.ndarray,
        body_verts: np.ndarray,
        body_faces: np.ndarray,
        query_radius: float = 0.02,
        gamma: float = 0.85,
        filter_rings: int = 2,
        edge_eps: float = 1e-5,
        *,
        enable_self_collision: bool = True,
    ) -> None:
        self.nv = len(deform_rest)
        self.nf = len(deform_faces)
        self.ne = len(deform_edges)
        self.nb = len(body_verts)
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        self.edge_eps = float(edge_eps)
        self.enable_self_collision = enable_self_collision
        self.deform_vt_filter = deform_vt_filter
        self.deform_ee_filter = deform_ee_filter

        body_faces_i32 = np.ascontiguousarray(body_faces, dtype=np.int32).reshape(-1, 3)
        self.body_faces = body_faces_i32.copy()
        if len(body_faces_i32) > 0:
            body_edges_i32, _, _ = mesh_topology(body_faces_i32)
        else:
            body_edges_i32 = np.empty((0, 2), dtype=np.int32)

        self.faces_comb = np.ascontiguousarray(
            np.concatenate([deform_faces, body_faces_i32 + self.nv], axis=0), dtype=np.int32
        )
        self.edges_comb = np.ascontiguousarray(
            np.concatenate([deform_edges, body_edges_i32 + self.nv], axis=0), dtype=np.int32
        )

        self.body_vertex_ids = (np.unique(body_faces_i32) + self.nv).astype(np.int32)
        self.body_surface = np.zeros(self.nb, dtype=bool)
        if len(self.body_vertex_ids):
            self.body_surface[self.body_vertex_ids - self.nv] = True
        self.surface_vertices = np.concatenate([np.ones(self.nv, dtype=bool), self.body_surface])
        self.vt_filter_comb = np.ascontiguousarray(
            np.sort(_remap_filter_keys(deform_vt_filter, self.nf, len(self.faces_comb))), dtype=np.int64
        )
        self.ee_filter_comb = np.ascontiguousarray(
            np.sort(_remap_filter_keys(deform_ee_filter, self.ne, len(self.edges_comb))), dtype=np.int64
        )

        self.snapshot: ContactSnapshot | None = None
        self.cloth_snapshot: ContactSnapshot | None = None
        self.last_refreshed: bool = False
        empty = np.empty(0, dtype=np.int32)
        self.cross_pairs = ContactPairs(empty, empty, empty, empty)

    def matches_body(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        query_radius: float | None = None,
        gamma: float | None = None,
        edge_eps: float | None = None,
        enable_self_collision: bool | None = None,
    ) -> bool:
        return (
            len(vertices) == self.nb
            and (query_radius is None or self.query_radius == query_radius)
            and (gamma is None or self.gamma == gamma)
            and (edge_eps is None or self.edge_eps == edge_eps)
            and (enable_self_collision is None or self.enable_self_collision == enable_self_collision)
            and np.array_equal(faces, self.body_faces)
        )

    def pin_sweep_is_clear(self, current: np.ndarray, proposed: np.ndarray, body: np.ndarray) -> bool:
        """Check the prescribed cloth motion against the current contact surfaces."""
        cross_only = None if self.enable_self_collision else (self.nv, self.nf, self.ne)
        conflicts = _swept_cloth_conflicts(
            np.concatenate([current, body]), np.concatenate([proposed, body]),
            self.faces_comb, self.edges_comb,
            self.vt_filter_comb, self.ee_filter_comb,
            4.0 * _DAT_SEPARATION_EPS, cross_only=cross_only,
        )
        return len(conflicts) == 0

    def prepare(
        self,
        positions: np.ndarray,
        target: np.ndarray,
        body_prev: np.ndarray,
        body_target: np.ndarray,
        pinned: np.ndarray,
        pin_indices: np.ndarray,
        reuse_contacts: bool,
        native=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        candidate = positions.copy()
        # Blender commits collider animation independently of the cloth solver.
        # Advance translating surfaces before DAT so the contact solve uses the
        # prescribed pose instead of a truncated collider that won't be displayed.
        advanced = self.advance_translating_body(
            candidate, body_prev, body_target, pinned,
            enable_self_collision=self.enable_self_collision,
        )
        body_curr = body_target.copy() if advanced else body_prev.copy()
        pins_moving = len(pin_indices) > 0 and not np.array_equal(
            candidate[pin_indices], target[pin_indices],
        )
        if pins_moving:
            prescribed = candidate.copy()
            prescribed[pin_indices] = target[pin_indices]
            # A clear sweep can reach the full target. Let DAT limit any blocked motion.
            if self.pin_sweep_is_clear(candidate, prescribed, body_curr):
                candidate = prescribed
                if not advanced:
                    # The original pins may have blocked the collider carry.
                    advanced = self.advance_translating_body(
                        candidate, body_prev, body_target, pinned,
                        enable_self_collision=self.enable_self_collision,
                    )
                    if advanced:
                        body_curr = body_target.copy()

        if pins_moving or advanced or self.snapshot is None or not reuse_contacts:
            self.detect(np.concatenate([candidate, body_curr], axis=0), native=native)

        for _ in range(8):
            candidate, body_curr, _ = self.project(candidate, body_curr, target, body_target, native=native)
            if not self.last_refreshed:
                break
        return candidate, body_curr

    def advance_translating_body(
        self, deform: np.ndarray, body_prev: np.ndarray, body_target: np.ndarray, pinned: np.ndarray,
        *, enable_self_collision: bool,
    ) -> bool:
        """Carry free vertices swept by translating triangles to the collider's target pose."""
        if np.array_equal(body_prev, body_target):
            return False
        faces = self.faces_comb[self.nf:] - self.nv
        motion = (body_target - body_prev)[faces]
        displacement = motion[:, 0]
        scale = np.max(np.abs(body_target))
        tolerance = 4.0 * np.finfo(np.float32).eps * max(1.0, scale)
        if np.any(np.abs(motion - displacement[:, None]) > tolerance):
            return False

        travel = np.linalg.norm(displacement, axis=1)
        moving = travel > tolerance
        if not np.any(moving):
            return False

        # In the translating triangle's frame a stationary cloth vertex
        # traces a segment with the opposite displacement.
        free = np.flatnonzero(~pinned)
        moving_faces = faces[moving]
        triangles = body_prev[moving_faces]
        moved_triangles = body_target[moving_faces]
        lo = np.minimum(triangles.min(axis=1), moved_triangles.min(axis=1)) - 2.0 * tolerance
        hi = np.maximum(triangles.max(axis=1), moved_triangles.max(axis=1)) + 2.0 * tolerance
        points = deform[free]
        vertices, hits = _query_aabb_pairs(points, points, lo, hi)
        if not len(hits):
            return True
        a, b, c = triangles[hits].transpose(1, 0, 2)
        direction = displacement[moving][hits]
        ab, ac = b - a, c - a
        normal = np.cross(ab, ac)
        area = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(area, 1e-30)[:, None]
        relative = deform[free[vertices]] - a
        signed_start = np.einsum("ij,ij->i", relative, normal)
        advance = np.einsum("ij,ij->i", direction, normal)
        # Include a vertex initially on the plane if the plane advances into it.
        crosses = (area > 1e-20) & (np.abs(advance) > tolerance)
        time = signed_start / np.where(crosses, advance, 1.0)
        crosses &= (time >= 0.0) & (time <= 1.0)
        local_hit = relative - time[:, None] * direction
        for edge, offset in ((ab, local_hit), (c - b, local_hit - ab), (-ac, local_hit - ac)):
            side = np.einsum("ij,ij->i", np.cross(edge, offset), normal)
            crosses &= side >= -tolerance * np.linalg.norm(edge, axis=1)

        # Preserve the original side, independent of triangle winding.
        order = np.argsort(time[crosses], kind="stable")
        swept = np.flatnonzero(crosses)[order]
        _, first = np.unique(vertices[swept], return_index=True)
        contact = swept[first]
        if not len(contact):
            return True
        margin = max(4.0 * _DAT_SEPARATION_EPS, 2.0 * tolerance)
        penetration = np.abs(advance[contact] - signed_start[contact]) + margin
        hit_ids = free[vertices[contact]]
        push_normal = np.copysign(1.0, advance[contact])[:, None] * normal[contact]
        proposed = deform.copy()
        proposed[hit_ids] += penetration[:, None] * push_normal
        if enable_self_collision:
            carry = penetration.max() * push_normal[np.argmax(penetration)]
            carry_ids = hit_ids
            for attempt in range(5):
                conflicts = _swept_cloth_conflicts(
                    deform, proposed, self.faces_comb[:self.nf], self.edges_comb[:self.ne],
                    self.deform_vt_filter, self.deform_ee_filter, margin,
                )
                if not len(conflicts):
                    break
                if attempt == 4 or np.any(pinned[conflicts]) or np.any(push_normal @ carry < penetration - tolerance):
                    return False
                # Carry blocking cloth together, with its original relative spacing.
                carry_ids = np.union1d(carry_ids, conflicts)
                proposed[carry_ids] = deform[carry_ids] + carry
        if np.any(~moving):
            # Carry only if free cloth stays on its original side of stationary
            # collider faces. The moving faces drive the carry.
            stationary_ids, stationary_faces = np.unique(faces[~moving], return_inverse=True)
            stationary_faces = stationary_faces.reshape(-1, 3).astype(np.int32) + self.nv
            stationary_edges, _, _ = mesh_topology(stationary_faces)
            stationary = body_target[stationary_ids]
            empty = np.empty(0, dtype=np.int64)
            conflicts = _swept_cloth_conflicts(
                np.concatenate([deform, stationary]), np.concatenate([proposed, stationary]),
                np.concatenate([self.faces_comb[:self.nf], stationary_faces]),
                np.concatenate([self.edges_comb[:self.ne], stationary_edges]),
                empty, empty, margin, cross_only=(self.nv, self.nf, self.ne),
            )
            if len(conflicts):
                return False
        deform[:] = proposed
        return True

    def detect(self, combined_pos: np.ndarray, native=None) -> ContactSnapshot:
        ref = np.ascontiguousarray(combined_pos, dtype=np.float32).copy()
        if native is not None and native.supports_surface_contacts:
            pairs = native.detect_self_contacts(
                ref, self.faces_comb, self.edges_comb, self.vt_filter_comb, self.ee_filter_comb,
                self.query_radius, surface_split=(self.nv, self.nf, self.ne, self.enable_self_collision),
            )
            surface = self.surface_vertices[pairs.vertex_ids]
            pairs = _filter_contact_pairs(pairs, surface)
        else:
            pairs = self._detect_numpy(ref, native)

        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf) if len(pairs.vertex_ids) else np.empty(0, dtype=bool)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne) if len(pairs.edge_a) else np.empty(0, dtype=bool)
        self.cloth_snapshot = ContactSnapshot(
            ref[:self.nv].copy(),
            _filter_contact_pairs(pairs, cloth_vt, cloth_ee),
        )
        # Point contacts already cover cloth vertices against collider faces.
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf) if len(pairs.vertex_ids) else np.empty(0, dtype=bool)
        cross_ee = (pairs.edge_a < self.ne) ^ (pairs.edge_b < self.ne) if len(pairs.edge_a) else np.empty(0, dtype=bool)
        self.cross_pairs = _filter_contact_pairs(pairs, cross_vt, cross_ee)
        self.snapshot = ContactSnapshot(ref, pairs)
        return self.snapshot

    def _detect_numpy(self, ref: np.ndarray, native=None) -> ContactPairs:
        faces = ref[self.faces_comb]
        edges = ref[self.edges_comb]
        face_lo = faces.min(axis=1) if len(faces) else np.empty((0, 3), dtype=np.float32)
        face_hi = faces.max(axis=1) if len(faces) else np.empty((0, 3), dtype=np.float32)
        edge_lo = edges.min(axis=1) if len(edges) else np.empty((0, 3), dtype=np.float32)
        edge_hi = edges.max(axis=1) if len(edges) else np.empty((0, 3), dtype=np.float32)
        radius = np.float32(self.query_radius)
        r2 = radius * radius

        def filter_euclidean(
            a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray,
            idx_a: np.ndarray, idx_b: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if len(idx_a) == 0:
                return idx_a, idx_b
            gap = np.maximum(
                np.maximum(a_lo[idx_a] - b_hi[idx_b], b_lo[idx_b] - a_hi[idx_a]),
                np.float32(0.0),
            )
            keep = np.sum(gap * gap, axis=-1) <= r2
            return idx_a[keep], idx_b[keep]

        # DAT needs cloth/cloth and cloth/body pairs. Collider interiors never
        # interact with each other, so query the two surfaces directly.
        cloth = ref[:self.nv]
        body = ref[self.body_vertex_ids]
        cloth_vertex, body_face = _query_aabb_pairs(
            cloth, cloth, face_lo[self.nf:] - radius, face_hi[self.nf:] + radius,
        )
        cloth_vertex, body_face = filter_euclidean(
            cloth, cloth, face_lo[self.nf:], face_hi[self.nf:], cloth_vertex, body_face,
        )
        body_vertex, cloth_face = _query_aabb_pairs(
            body, body, face_lo[:self.nf] - radius, face_hi[:self.nf] + radius,
        )
        body_vertex, cloth_face = filter_euclidean(
            body, body, face_lo[:self.nf], face_hi[:self.nf], body_vertex, cloth_face,
        )
        cloth_edge, body_edge = _query_aabb_pairs(
            edge_lo[:self.ne], edge_hi[:self.ne],
            edge_lo[self.ne:] - radius, edge_hi[self.ne:] + radius,
        )
        cloth_edge, body_edge = filter_euclidean(
            edge_lo[:self.ne], edge_hi[:self.ne], edge_lo[self.ne:], edge_hi[self.ne:], cloth_edge, body_edge,
        )
        body_vertex = self.body_vertex_ids[body_vertex]
        body_edge += self.ne

        if self.enable_self_collision:
            detect = native.detect_self_contacts if native is not None else detect_self_contacts_numpy
            cloth_pairs = detect(
                cloth, self.faces_comb[:self.nf], self.edges_comb[:self.ne],
                self.deform_vt_filter, self.deform_ee_filter, self.query_radius,
            )
        else:
            empty = np.empty(0, dtype=np.int32)
            cloth_pairs = ContactPairs(empty, empty, empty, empty)
        return ContactPairs(
            np.concatenate([cloth_pairs.vertex_ids, cloth_vertex, body_vertex]),
            np.concatenate([cloth_pairs.face_ids, body_face + self.nf, cloth_face]),
            np.concatenate([cloth_pairs.edge_a, cloth_edge]),
            np.concatenate([cloth_pairs.edge_b, body_edge]),
        )

    def project(
        self,
        deform_curr: np.ndarray,
        body_curr: np.ndarray,
        deform_prop: np.ndarray,
        body_prop: np.ndarray,
        native=None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        curr_comb = np.ascontiguousarray(np.concatenate([deform_curr, body_curr], axis=0), dtype=np.float32)
        prop_comb = np.ascontiguousarray(np.concatenate([deform_prop, body_prop], axis=0), dtype=np.float32)
        if self.snapshot is None:
            self.detect(curr_comb, native=native)
        if native is not None:
            proj, refresh = native.dat_project(
                self.snapshot, prop_comb, curr_comb, self.faces_comb, self.edges_comb,
                self.query_radius, self.gamma,
            )
        else:
            proj, refresh = dat_project_numpy(
                self.snapshot, prop_comb, curr_comb, self.faces_comb, self.edges_comb,
                self.query_radius, self.gamma,
            )
        if not np.all(self.body_surface):
            b_proj = proj[self.nv:]
            b_proj = np.where(self.body_surface[:, None], b_proj, body_prop)
            proj[self.nv:] = b_proj
        self.last_refreshed = bool(refresh)
        if refresh:
            self.detect(proj, native=native)
        body_moved = bool(np.any(proj[self.nv:] != body_curr))
        return proj[:self.nv].copy(), proj[self.nv:].copy(), body_moved

    def cross_contact_gradient(
        self,
        deform_x: np.ndarray,
        body_x: np.ndarray,
        prev_deform: np.ndarray,
        prev_body: np.ndarray,
        radius: float,
        stiffness: float,
        friction: float,
        friction_eps: float,
        dt: float,
        out_deform_grad: np.ndarray,
        native=None,
    ) -> None:
        if stiffness <= 0.0 or radius <= 0.0:
            return
        if len(self.cross_pairs.vertex_ids) == 0 and len(self.cross_pairs.edge_a) == 0:
            return
        x_comb = np.ascontiguousarray(np.concatenate([deform_x, body_x], axis=0), dtype=np.float32)
        curr_comb = np.ascontiguousarray(np.concatenate([prev_deform, prev_body], axis=0), dtype=np.float32)
        g_comb = np.zeros_like(x_comb)
        if native is not None:
            native.cloth_contact_gradient(
                x_comb, curr_comb, self.faces_comb, self.edges_comb, self.cross_pairs,
                radius, stiffness, friction, friction_eps, dt, self.edge_eps, g_comb,
                reference=self.snapshot.reference if self.snapshot is not None else None,
            )
        else:
            cloth_contact_gradient_numpy(
                x_comb, curr_comb, self.faces_comb, self.edges_comb, self.cross_pairs,
                radius, stiffness, friction, friction_eps, dt, self.edge_eps, g_comb,
            )
        out_deform_grad += g_comb[:self.nv]


class CoupledSurfaceContacts:
    """Unified broad-phase, mutual VT/EE contact + friction, and joint DAT across multiple meshes."""

    def __init__(self, models: list[ClothModel | TetModel]) -> None:
        self.slices: list[tuple[int, int]] = []
        faces_parts: list[np.ndarray] = []
        edges_parts: list[np.ndarray] = []
        vt_parts: list[np.ndarray] = []
        ee_parts: list[np.ndarray] = []

        v_off = 0
        f_off = 0
        e_off = 0
        total_f = sum(len(m.faces) for m in models)
        total_e = sum(len(m.edges) for m in models)

        for m in models:
            nv = len(m.rest)
            nf = len(m.faces)
            ne = len(m.edges)
            self.slices.append((v_off, v_off + nv))
            if nf > 0:
                faces_parts.append(m.faces + v_off)
            if ne > 0:
                edges_parts.append(m.edges + v_off)
            if len(m.vt_filter) > 0 and total_f > 0:
                vt_parts.append(_remap_filter_keys(m.vt_filter, nf, total_f, row_offset=v_off, col_offset=f_off))
            if len(m.ee_filter) > 0 and total_e > 0:
                ee_parts.append(_remap_filter_keys(m.ee_filter, ne, total_e, row_offset=e_off, col_offset=e_off))
            v_off += nv
            f_off += nf
            e_off += ne

        self.total_verts = v_off
        self.faces = (
            np.ascontiguousarray(np.concatenate(faces_parts, axis=0), dtype=np.int32)
            if faces_parts
            else np.empty((0, 3), dtype=np.int32)
        )
        self.edges = (
            np.ascontiguousarray(np.concatenate(edges_parts, axis=0), dtype=np.int32)
            if edges_parts
            else np.empty((0, 2), dtype=np.int32)
        )
        self.vt_filter = np.sort(np.concatenate(vt_parts)) if vt_parts else np.empty(0, dtype=np.int64)
        self.ee_filter = np.sort(np.concatenate(ee_parts)) if ee_parts else np.empty(0, dtype=np.int64)
        self.empty_pairs = ContactPairs(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    def detect(self, combined_pos: np.ndarray, query_radius: float, native=None) -> ContactSnapshot:
        ref = np.ascontiguousarray(combined_pos, dtype=np.float32).copy()
        if len(self.faces) == 0 or query_radius <= 0.0:
            return ContactSnapshot(ref, self.empty_pairs)
        if native is not None:
            pairs = native.detect_self_contacts(
                ref, self.faces, self.edges, self.vt_filter, self.ee_filter, query_radius
            )
        else:
            pairs = detect_self_contacts_numpy(
                ref, self.faces, self.edges, self.vt_filter, self.ee_filter, query_radius
            )
        return ContactSnapshot(ref, pairs)

    def contact_gradient(
        self,
        combined_x: np.ndarray,
        combined_curr: np.ndarray,
        snapshot: ContactSnapshot,
        radius: float,
        stiffness: float,
        friction: float,
        friction_eps: float,
        dt: float,
        edge_eps: float,
        native=None,
    ) -> np.ndarray:
        grad = np.zeros_like(combined_x)
        pairs = snapshot.contacts
        if stiffness <= 0.0 or radius <= 0.0 or (len(pairs.vertex_ids) == 0 and len(pairs.edge_a) == 0):
            return grad
        if native is not None:
            native.cloth_contact_gradient(
                combined_x, combined_curr, self.faces, self.edges, pairs,
                radius, stiffness, friction, friction_eps, dt, edge_eps, grad,
                reference=snapshot.reference,
            )
        else:
            cloth_contact_gradient_numpy(
                combined_x, combined_curr, self.faces, self.edges, pairs,
                radius, stiffness, friction, friction_eps, dt, edge_eps, grad,
            )
        return grad

    def dat_project(
        self,
        snapshot: ContactSnapshot,
        proposed: np.ndarray,
        current: np.ndarray,
        query_radius: float,
        gamma: float,
        native=None,
    ) -> tuple[np.ndarray, bool]:
        if native is not None:
            return native.dat_project(
                snapshot, proposed, current, self.faces, self.edges, query_radius, gamma
            )
        return dat_project_numpy(
            snapshot, proposed, current, self.faces, self.edges, query_radius, gamma
        )
