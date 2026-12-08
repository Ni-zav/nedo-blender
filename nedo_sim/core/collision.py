"""Self-collision (Spatial Hash + VT/EE contact + DAT penetration-free truncation) & Body colliders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import ClothModel, TetModel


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
        if len(ee_a_list) >= max_pairs:
            break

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
