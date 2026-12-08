"""Self-collision (Spatial Hash + VT/EE contact + DAT penetration-free truncation) & Body colliders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import ClothModel, TetModel, build_contact_filter_keys, mesh_topology


@dataclass
class ContactPairs:
    vertex_ids: np.ndarray  # (M_vt,) int32
    face_ids: np.ndarray    # (M_vt,) int32
    edge_a: np.ndarray      # (M_ee,) int32
    edge_b: np.ndarray      # (M_ee,) int32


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
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)

    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.maximum(e, 1e-12)

    t_low = t < 0.0
    t_high = t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s = np.where(t_low, np.clip(-c / np.maximum(a, 1e-12), 0.0, 1.0), s)
    s = np.where(t_high, np.clip((b - c) / np.maximum(a, 1e-12), 0.0, 1.0), s)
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
    e_lo = np.floor((e_pts.min(axis=1) - query_radius * 0.5) * inv_cell).astype(np.int64)
    e_hi = np.floor((e_pts.max(axis=1) + query_radius * 0.5) * inv_cell).astype(np.int64)

    cell_edges: dict[tuple[int, int, int], list[int]] = {}
    ee_a_list: list[int] = []
    ee_b_list: list[int] = []
    seen_ee: set[int] = set()
    num_edges = len(edges)

    for e_id in range(num_edges):
        lx, ly, lz = e_lo[e_id].tolist()
        hx, hy, hz = e_hi[e_id].tolist()
        if (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1) > 27:
            # Oversized edge fallback: vectorized AABB test against remaining edges
            mn0 = np.minimum(e_pts[e_id, 0], e_pts[e_id, 1]) - query_radius
            mx0 = np.maximum(e_pts[e_id, 0], e_pts[e_id, 1]) + query_radius
            if e_id + 1 < num_edges:
                rem_pts = e_pts[e_id + 1:]
                mn1 = np.minimum(rem_pts[:, 0], rem_pts[:, 1])
                mx1 = np.maximum(rem_pts[:, 0], rem_pts[:, 1])
                gap = np.maximum(np.maximum(mn0 - mx1, mn1 - mx0), 0.0)
                hits = np.nonzero(np.sum(gap * gap, axis=-1) <= query_radius * query_radius)[0]
                for h_off in hits.tolist():
                    other = e_id + 1 + h_off
                    pair_key = e_id * num_edges + other
                    if pair_key not in seen_ee:
                        seen_ee.add(pair_key)
                        ee_a_list.append(e_id)
                        ee_b_list.append(other)
            continue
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
    disp = proposed - current
    fractions = np.ones(len(current), dtype=np.float32)
    pairs = snapshot.contacts

    # VT separating-plane truncation
    if len(pairs.vertex_ids) > 0:
        v = pairs.vertex_ids
        f = faces[pairs.face_ids]
        pv = current[v]
        p0, p1, p2 = current[f[:, 0]], current[f[:, 1]], current[f[:, 2]]
        dv = disp[v]
        d0, d1, d2 = disp[f[:, 0]], disp[f[:, 1]], disp[f[:, 2]]

        closest, _ = triangle_closest_point_batch(p0, p1, p2, pv)
        axis = pv - closest
        alen = np.linalg.norm(axis, axis=-1)
        valid = alen > 1e-8
        if np.any(valid):
            n = axis[valid] / alen[valid, None]
            v_i = v[valid]
            f_i = f[valid]
            pv_i, p0_i, p1_i, p2_i = pv[valid], p0[valid], p1[valid], p2[valid]
            dv_i, d0_i, d1_i, d2_i = dv[valid], d0[valid], d1[valid], d2[valid]

            # Certify positive separation along n
            proj_tri = np.stack([
                np.sum(n * p0_i, axis=-1),
                np.sum(n * p1_i, axis=-1),
                np.sum(n * p2_i, axis=-1),
            ], axis=-1)
            neg_max = proj_tri.max(axis=-1)
            pos_val = np.sum(n * pv_i, axis=-1)
            gap = pos_val - neg_max
            sep_ok = gap > 1e-7
            if np.any(sep_ok):
                n = n[sep_ok]
                gap = gap[sep_ok]
                neg_max = neg_max[sep_ok]
                v_i, f_i = v_i[sep_ok], f_i[sep_ok]
                pv_i, p0_i, p1_i, p2_i = pv_i[sep_ok], p0_i[sep_ok], p1_i[sep_ok], p2_i[sep_ok]
                dv_i, d0_i, d1_i, d2_i = dv_i[sep_ok], d0_i[sep_ok], d1_i[sep_ok], d2_i[sep_ok]

                v_app = np.maximum(-np.sum(n * dv_i, axis=-1), 0.0)
                t_app = np.maximum(
                    np.maximum(np.sum(n * d0_i, axis=-1), np.sum(n * d1_i, axis=-1)),
                    np.maximum(np.sum(n * d2_i, axis=-1), 0.0),
                )
                tot = v_app + t_app
                ratio = np.where(tot > 0.0, t_app / np.maximum(tot, 1e-12), 0.5)
                ratio = np.clip(ratio, 0.05, 0.95)
                plane_d = neg_max + ratio * gap

                # Clip vertex v (positive side) and triangle vertices (negative side)
                def _clip_side(ids, pos, dvec, sign):
                    s0 = sign * (np.sum(n * pos, axis=-1) - plane_d) - 1e-6
                    s1 = s0 + sign * np.sum(n * dvec, axis=-1)
                    hit = (s0 >= 0.0) & (s1 < 0.0)
                    if np.any(hit):
                        t_clip = np.clip(s0[hit] / np.maximum(s0[hit] - s1[hit], 1e-12) * gamma, 0.0, 1.0)
                        np.minimum.at(fractions, ids[hit], t_clip.astype(np.float32))

                _clip_side(v_i, pv_i, dv_i, 1.0)
                _clip_side(f_i[:, 0], p0_i, d0_i, -1.0)
                _clip_side(f_i[:, 1], p1_i, d1_i, -1.0)
                _clip_side(f_i[:, 2], p2_i, d2_i, -1.0)

    # EE separating-plane truncation
    if len(pairs.edge_a) > 0:
        ea = edges[pairs.edge_a]
        eb = edges[pairs.edge_b]
        pa0, pa1 = current[ea[:, 0]], current[ea[:, 1]]
        pb0, pb1 = current[eb[:, 0]], current[eb[:, 1]]
        da0, da1 = disp[ea[:, 0]], disp[ea[:, 1]]
        db0, db1 = disp[eb[:, 0]], disp[eb[:, 1]]

        s, t = closest_point_edge_edge_batch(pa0, pa1, pb0, pb1)
        axis = (pa0 + s[:, None] * (pa1 - pa0)) - (pb0 + t[:, None] * (pb1 - pb0))
        alen = np.linalg.norm(axis, axis=-1)
        valid = alen > 1e-8
        if np.any(valid):
            n = axis[valid] / alen[valid, None]
            ea_i, eb_i = ea[valid], eb[valid]
            pa0_i, pa1_i, pb0_i, pb1_i = pa0[valid], pa1[valid], pb0[valid], pb1[valid]
            da0_i, da1_i, db0_i, db1_i = da0[valid], da1[valid], db0[valid], db1[valid]

            pos_min = np.minimum(np.sum(n * pa0_i, axis=-1), np.sum(n * pa1_i, axis=-1))
            neg_max = np.maximum(np.sum(n * pb0_i, axis=-1), np.sum(n * pb1_i, axis=-1))
            gap = pos_min - neg_max
            sep_ok = gap > 1e-7
            if np.any(sep_ok):
                n = n[sep_ok]
                gap = gap[sep_ok]
                neg_max = neg_max[sep_ok]
                ea_i, eb_i = ea_i[sep_ok], eb_i[sep_ok]
                pa0_i, pa1_i, pb0_i, pb1_i = pa0_i[sep_ok], pa1_i[sep_ok], pb0_i[sep_ok], pb1_i[sep_ok]
                da0_i, da1_i, db0_i, db1_i = da0_i[sep_ok], da1_i[sep_ok], db0_i[sep_ok], db1_i[sep_ok]

                a_app = np.maximum(np.maximum(-np.sum(n * da0_i, axis=-1), -np.sum(n * da1_i, axis=-1)), 0.0)
                b_app = np.maximum(np.maximum(np.sum(n * db0_i, axis=-1), np.sum(n * db1_i, axis=-1)), 0.0)
                tot = a_app + b_app
                ratio = np.clip(np.where(tot > 0.0, b_app / np.maximum(tot, 1e-12), 0.5), 0.05, 0.95)
                plane_d = neg_max + ratio * gap

                for ids, pos, dvec, sign in (
                    (ea_i[:, 0], pa0_i, da0_i, 1.0),
                    (ea_i[:, 1], pa1_i, da1_i, 1.0),
                    (eb_i[:, 0], pb0_i, db0_i, -1.0),
                    (eb_i[:, 1], pb1_i, db1_i, -1.0),
                ):
                    s0 = sign * (np.sum(n * pos, axis=-1) - plane_d) - 1e-6
                    s1 = s0 + sign * np.sum(n * dvec, axis=-1)
                    hit = (s0 >= 0.0) & (s1 < 0.0)
                    if np.any(hit):
                        t_clip = np.clip(s0[hit] / np.maximum(s0[hit] - s1[hit], 1e-12) * gamma, 0.0, 1.0)
                        np.minimum.at(fractions, ids[hit], t_clip.astype(np.float32))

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


def _primitive_extents(positions: np.ndarray, primitives: np.ndarray) -> np.ndarray:
    if len(primitives) == 0:
        return np.empty(0, dtype=np.float32)
    pts = positions[primitives]
    return np.max(pts.max(axis=1) - pts.min(axis=1), axis=1)


def query_bipartite_numpy(
    positions: np.ndarray,
    num_cloth_verts: int,
    cloth_edges: np.ndarray,
    body_faces: np.ndarray,
    body_edges: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized bipartite AABB query between cloth primitives and oversized collider primitives."""
    empty = np.empty(0, dtype=np.int32)
    if radius <= 0.0:
        return empty, empty, empty, empty

    r2 = float(radius * radius)
    lv, lf = empty, empty
    if len(body_faces) > 0 and num_cloth_verts > 0:
        cp = positions[:num_cloth_verts]  # (Nc, 3)
        bt = positions[body_faces]        # (Fb, 3, 3)
        bt_lo = bt.min(axis=1)            # (Fb, 3)
        bt_hi = bt.max(axis=1)            # (Fb, 3)
        # Vectorized (Nc, Fb, 3) check in manageable chunks if large
        vt_v_list: list[np.ndarray] = []
        vt_f_list: list[np.ndarray] = []
        for f_start in range(0, len(body_faces), 256):
            f_end = min(f_start + 256, len(body_faces))
            gap = np.maximum(
                np.maximum(bt_lo[None, f_start:f_end, :] - cp[:, None, :], cp[:, None, :] - bt_hi[None, f_start:f_end, :]),
                0.0,
            )
            vi, fi = np.nonzero(np.sum(gap * gap, axis=-1) <= r2)
            if len(vi):
                vt_v_list.append(vi.astype(np.int32))
                vt_f_list.append((fi + f_start).astype(np.int32))
        if vt_v_list:
            lv = np.concatenate(vt_v_list)
            lf = np.concatenate(vt_f_list)

    lea, leb = empty, empty
    if len(body_edges) > 0 and len(cloth_edges) > 0:
        ce = positions[cloth_edges]       # (Ec, 2, 3)
        be = positions[body_edges]        # (Eb, 2, 3)
        ce_lo, ce_hi = ce.min(axis=1), ce.max(axis=1)
        be_lo, be_hi = be.min(axis=1), be.max(axis=1)
        ee_a_list: list[np.ndarray] = []
        ee_b_list: list[np.ndarray] = []
        for b_start in range(0, len(body_edges), 256):
            b_end = min(b_start + 256, len(body_edges))
            gap = np.maximum(
                np.maximum(ce_lo[:, None, :] - be_hi[None, b_start:b_end, :], be_lo[None, b_start:b_end, :] - ce_hi[:, None, :]),
                0.0,
            )
            ea_i, eb_i = np.nonzero(np.sum(gap * gap, axis=-1) <= r2)
            if len(ea_i):
                ee_a_list.append(ea_i.astype(np.int32))
                ee_b_list.append((eb_i + b_start).astype(np.int32))
        if ee_a_list:
            lea = np.concatenate(ee_a_list)
            leb = np.concatenate(ee_b_list)

    return lv, lf, lea, leb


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
    ) -> None:
        self.nv = len(deform_rest)
        self.nf = len(deform_faces)
        self.ne = len(deform_edges)
        self.nb = len(body_verts)
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        self.edge_eps = float(edge_eps)

        body_faces_i32 = np.ascontiguousarray(body_faces, dtype=np.int32).reshape(-1, 3)
        body_verts_f32 = np.ascontiguousarray(body_verts, dtype=np.float32).reshape(-1, 3)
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

        # Keep oversized collider primitives out of the fine spatial hash grid
        cloth_ext = float(_primitive_extents(deform_rest, deform_faces).max()) if self.nf > 0 else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = _primitive_extents(body_verts_f32, body_faces_i32) > large_thresh if len(body_faces_i32) else np.empty(0, dtype=bool)
        be_large = _primitive_extents(body_verts_f32, body_edges_i32) > large_thresh if len(body_edges_i32) else np.empty(0, dtype=bool)
        self.has_large = bool(np.any(bf_large) or np.any(be_large))

        if self.has_large:
            small_bf_ids = np.nonzero(~bf_large)[0].astype(np.int32)
            large_bf_ids = np.nonzero(bf_large)[0].astype(np.int32)
            small_be_ids = np.nonzero(~be_large)[0].astype(np.int32)
            large_be_ids = np.nonzero(be_large)[0].astype(np.int32)

            self.det_faces = np.ascontiguousarray(
                np.concatenate([deform_faces, body_faces_i32[small_bf_ids] + self.nv], axis=0), dtype=np.int32
            )
            self.det_edges = np.ascontiguousarray(
                np.concatenate([deform_edges, body_edges_i32[small_be_ids] + self.nv], axis=0), dtype=np.int32
            )
            self.small_face_map = np.concatenate([
                np.arange(self.nf, dtype=np.int32), (small_bf_ids + self.nf).astype(np.int32)
            ])
            self.small_edge_map = np.concatenate([
                np.arange(self.ne, dtype=np.int32), (small_be_ids + self.ne).astype(np.int32)
            ])
            self.large_faces = np.ascontiguousarray(body_faces_i32[large_bf_ids] + self.nv, dtype=np.int32)
            self.large_edges = np.ascontiguousarray(body_edges_i32[large_be_ids] + self.nv, dtype=np.int32)
            self.large_face_map = (large_bf_ids + self.nf).astype(np.int32)
            self.large_edge_map = (large_be_ids + self.ne).astype(np.int32)
            self.deform_edges_i32 = np.ascontiguousarray(deform_edges, dtype=np.int32)
            self.det_vt_filter = np.sort(_remap_filter_keys(deform_vt_filter, self.nf, len(self.det_faces)))
            self.det_ee_filter = np.sort(_remap_filter_keys(deform_ee_filter, self.ne, len(self.det_edges)))
        else:
            self.det_faces = self.faces_comb
            self.det_edges = self.edges_comb
            body_vt, body_ee = build_contact_filter_keys(body_faces_i32, body_edges_i32, self.nb, filter_rings)
            self.det_vt_filter = np.sort(np.concatenate([
                _remap_filter_keys(deform_vt_filter, self.nf, len(self.faces_comb)),
                _remap_filter_keys(body_vt, len(body_faces_i32), len(self.faces_comb), row_offset=self.nv, col_offset=self.nf),
            ]))
            self.det_ee_filter = np.sort(np.concatenate([
                _remap_filter_keys(deform_ee_filter, self.ne, len(self.edges_comb)),
                _remap_filter_keys(body_ee, len(body_edges_i32), len(self.edges_comb), row_offset=self.ne, col_offset=self.ne),
            ]))

        self.body_surface = np.zeros(self.nb, dtype=bool)
        if len(body_faces_i32):
            self.body_surface[body_faces_i32.ravel()] = True
        self.surface_vertices = np.concatenate([np.ones(self.nv, dtype=bool), self.body_surface])

        self.snapshot: ContactSnapshot | None = None
        self.cloth_snapshot: ContactSnapshot | None = None
        self.last_refreshed: bool = False
        empty = np.empty(0, dtype=np.int32)
        self.cross_pairs = ContactPairs(empty, empty, empty, empty)

    def matches_topology(self, nv: int, nb: int, n_bfaces: int) -> bool:
        return self.nv == nv and self.nb == nb and (len(self.faces_comb) - self.nf) == n_bfaces

    def detect(self, combined_pos: np.ndarray, native=None) -> ContactSnapshot:
        ref = np.ascontiguousarray(combined_pos, dtype=np.float32).copy()
        if native is not None:
            pairs = native.detect_self_contacts(
                ref, self.det_faces, self.det_edges, self.det_vt_filter, self.det_ee_filter, self.query_radius
            )
        else:
            pairs = detect_self_contacts_numpy(
                ref, self.det_faces, self.det_edges, self.det_vt_filter, self.det_ee_filter, self.query_radius
            )

        keep_vt = self.surface_vertices[pairs.vertex_ids] if len(pairs.vertex_ids) else np.empty(0, dtype=bool)
        keep_vt = keep_vt & ((pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf)) if len(pairs.vertex_ids) else keep_vt
        keep_ee = ((pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)) if len(pairs.edge_a) else np.empty(0, dtype=bool)

        vt_v = pairs.vertex_ids[keep_vt]
        vt_f = pairs.face_ids[keep_vt]
        ee_a = pairs.edge_a[keep_ee]
        ee_b = pairs.edge_b[keep_ee]

        if self.has_large:
            vt_f = self.small_face_map[vt_f] if len(vt_f) else vt_f
            ee_a = self.small_edge_map[ee_a] if len(ee_a) else ee_a
            ee_b = self.small_edge_map[ee_b] if len(ee_b) else ee_b
            lv, lf, lea, leb = query_bipartite_numpy(
                ref, self.nv, self.deform_edges_i32, self.large_faces, self.large_edges, self.query_radius
            )
            if len(lv):
                vt_v = np.concatenate([vt_v, lv])
                vt_f = np.concatenate([vt_f, self.large_face_map[lf]])
            if len(lea):
                ee_a = np.concatenate([ee_a, lea])
                ee_b = np.concatenate([ee_b, self.large_edge_map[leb]])

        all_pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(ref, all_pairs)

        c_vt = (vt_v < self.nv) & (vt_f < self.nf) if len(vt_v) else np.empty(0, dtype=bool)
        c_ee = (ee_a < self.ne) & (ee_b < self.ne) if len(ee_a) else np.empty(0, dtype=bool)
        self.cloth_snapshot = ContactSnapshot(
            ref[:self.nv].copy(),
            ContactPairs(vt_v[c_vt], vt_f[c_vt], ee_a[c_ee], ee_b[c_ee]),
        )

        # Cross pairs: body_vertex vs deform_face, and cross EE pairs
        x_vt = (vt_v >= self.nv) & (vt_f < self.nf) if len(vt_v) else np.empty(0, dtype=bool)
        x_ee = ((ee_a < self.ne) ^ (ee_b < self.ne)) if len(ee_a) else np.empty(0, dtype=bool)
        self.cross_pairs = ContactPairs(vt_v[x_vt], vt_f[x_vt], ee_a[x_ee], ee_b[x_ee])
        return self.snapshot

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
