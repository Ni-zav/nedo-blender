"""Exact analytical physical energies and gradients for NeDO (pure NumPy)."""
from __future__ import annotations

import numpy as np

from .geometry import ClothModel, TetModel


def stretching_coefficients(tri_ke: float, tri_ka: float) -> tuple[float, float]:
    bulk = float(tri_ka + tri_ke)
    slope = (bulk * (1e-10 - 1.0) - float(tri_ke)) / 2e-10
    return bulk, slope


def lame_parameters(young_modulus: float, poisson_ratio: float, lame_shift: bool = True) -> tuple[float, float]:
    e = float(young_modulus)
    nu = float(np.clip(poisson_ratio, 0.0, 0.495))
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, (lam + mu if lame_shift else lam)


def vertex_gradient_numpy(
    x: np.ndarray,
    inertial: np.ndarray,
    current: np.ndarray,
    mass: np.ndarray,
    dt: float,
    gravity_vec: np.ndarray,
    wind_force: np.ndarray | None,
    body_points: np.ndarray | None,
    body_disp: np.ndarray | None,
    body_normals: np.ndarray | None,
    body_radius: float,
    body_stiffness: float,
    friction: float,
    friction_eps: float,
    out_grad: np.ndarray,
) -> None:
    """Inertia + gravity + wind + body contact & friction gradient (writes to out_grad)."""
    inv_dt2 = np.float32(1.0 / (dt * dt))
    # Inertia: m / dt^2 * (x - inertial)
    out_grad[:] = (mass[:, None] * inv_dt2) * (x - inertial)
    # Gravity: E_g = -m * (g_vec . x) => grad = -m * g_vec
    # Note: for standard Y-up gravity_vec = (0, -9.81, 0), -m * g_vec = (0, +9.81*m, 0)
    out_grad -= mass[:, None] * gravity_vec[None, :]

    if wind_force is not None:
        out_grad -= wind_force

    if body_points is not None and body_stiffness > 0.0 and len(body_points) > 0:
        eps = float(friction_eps * dt)
        # body_points: (N, K, 3) or (N, 3)
        if body_points.ndim == 2:
            pts = body_points[:, None, :]
            disps = body_disp[:, None, :]
            norms = body_normals[:, None, :]
        else:
            pts, disps, norms = body_points, body_disp, body_normals

        diff = x[:, None, :] - pts  # (N, K, 3)
        gap = np.sum(diff * norms, axis=-1)  # (N, K)
        pen = np.maximum(np.float32(body_radius) - gap, np.float32(0.0))
        active = pen > 0.0
        if np.any(active):
            load = np.float32(body_stiffness / max(body_radius, 1e-8)) * pen * pen
            # Normal contact gradient: -load * normal
            c_grad = -load[..., None] * norms

            # Friction gradient
            if friction > 0.0:
                rel = (x - current)[:, None, :] - disps
                rel_n = np.sum(rel * norms, axis=-1, keepdims=True)
                tang = rel - rel_n * norms
                dist = np.linalg.norm(tang, axis=-1)
                ratio = np.minimum(dist / max(eps, 1e-12), np.float32(1.0))
                f_load = np.float32(friction) * load
                deriv = np.where(dist < eps, f_load * ratio * (np.float32(2.0) - ratio), f_load)
                inv_dist = np.where(dist > 1e-12, np.float32(1.0) / np.maximum(dist, np.float32(1e-12)), np.float32(0.0))
                f_grad = (deriv * inv_dist)[..., None] * tang
                f_grad -= np.sum(f_grad * norms, axis=-1, keepdims=True) * norms
                c_grad = c_grad + np.where(active[..., None], f_grad, np.float32(0.0))

            out_grad += np.sum(np.where(active[..., None], c_grad, np.float32(0.0)), axis=1)


def cloth_stretching_gradient_numpy(
    x: np.ndarray,
    faces: np.ndarray,
    dm_inv: np.ndarray,
    area: np.ndarray,
    tri_ke: float,
    tri_ka: float,
    grad: np.ndarray,
    active_mask: np.ndarray | None = None,
    face_mu: np.ndarray | None = None,
    face_bulk: np.ndarray | None = None,
    face_slope: np.ndarray | None = None,
) -> float:
    """Exact 2D Neo-Hookean cloth stretching energy gradient (accumulates into grad)."""
    if len(faces) == 0:
        return 0.0
    bulk, slope = stretching_coefficients(tri_ke, tri_ka)
    mu = np.float32(tri_ke) if face_mu is None else face_mu.astype(np.float32, copy=False)
    bulk_f = np.float32(bulk) if face_bulk is None else face_bulk.astype(np.float32, copy=False)
    slope_f = np.float32(slope) if face_slope is None else face_slope.astype(np.float32, copy=False)

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    a = x[i1] - x[i0]
    b = x[i2] - x[i0]

    dm00 = dm_inv[:, 0, 0:1]
    dm01 = dm_inv[:, 0, 1:2]
    dm10 = dm_inv[:, 1, 0:1]
    dm11 = dm_inv[:, 1, 1:2]

    f0 = a * dm00 + b * dm10
    f1 = a * dm01 + b * dm11
    cross = np.cross(f0, f1)
    det = np.sum(cross * cross, axis=-1)
    ratio = np.sqrt(np.maximum(det, np.float32(1e-20)))

    deriv = (bulk_f * (ratio - np.float32(1.0)) - mu) / (np.float32(2.0) * ratio)
    deriv = np.where(det < np.float32(1e-20), slope_f, deriv)

    eff_area = area if active_mask is None else np.where(active_mask, area, np.float32(0.0))
    a_col = eff_area[:, None]
    d_col = (np.float32(2.0) * deriv)[:, None]
    mu_col = mu if np.ndim(mu) == 0 else mu[:, None]

    p0 = a_col * (mu_col * f0 + d_col * np.cross(f1, cross))
    p1 = a_col * (mu_col * f1 + d_col * np.cross(cross, f0))

    g1 = p0 * dm00 + p1 * dm01
    g2 = p0 * dm10 + p1 * dm11

    np.add.at(grad, i0, -g1 - g2)
    np.add.at(grad, i1, g1)
    np.add.at(grad, i2, g2)
    return 0.0


def cloth_stretching_energy_numpy(
    x: np.ndarray,
    faces: np.ndarray,
    dm_inv: np.ndarray,
    area: np.ndarray,
    tri_ke: float,
    tri_ka: float,
    face_mu: np.ndarray | None = None,
    face_bulk: np.ndarray | None = None,
    face_slope: np.ndarray | None = None,
) -> float:
    """Exact 2D Neo-Hookean cloth stretching scalar energy (for verification & diagnostics)."""
    if len(faces) == 0:
        return 0.0
    bulk, slope = stretching_coefficients(tri_ke, tri_ka)
    mu_v = tri_ke if face_mu is None else face_mu.astype(np.float64, copy=False)
    bulk_v = bulk if face_bulk is None else face_bulk.astype(np.float64, copy=False)
    slope_v = slope if face_slope is None else face_slope.astype(np.float64, copy=False)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    a = x[i1].astype(np.float64) - x[i0].astype(np.float64)
    b = x[i2].astype(np.float64) - x[i0].astype(np.float64)
    dm = dm_inv.astype(np.float64)
    f0 = a * dm[:, 0, 0:1] + b * dm[:, 1, 0:1]
    f1 = a * dm[:, 0, 1:2] + b * dm[:, 1, 1:2]
    cross = np.cross(f0, f1)
    det = np.sum(cross * cross, axis=-1)
    ratio = np.sqrt(np.maximum(det, 1e-20))
    inv = np.sum(f0 * f0, axis=-1) + np.sum(f1 * f1, axis=-1)
    density = 0.5 * mu_v * (inv - 2.0 * ratio) + 0.5 * bulk_v * (ratio - 1.0) ** 2
    density = np.where(det < 1e-20, density + slope_v * (det - 1e-20), density)
    return float(np.sum(area.astype(np.float64) * density))


def _wrap_pi(angle: np.ndarray) -> np.ndarray:
    pi_f = np.float32(np.pi)
    two_pi_f = np.float32(2.0 * np.pi)
    diff = np.where(angle > pi_f, angle - two_pi_f, angle)
    return np.where(diff < -pi_f, diff + two_pi_f, diff)


def cloth_bending_gradient_numpy(
    x: np.ndarray,
    hinges: np.ndarray,
    weights: np.ndarray,
    grad: np.ndarray,
    rest_angles: np.ndarray | None = None,
) -> None:
    """Exact dihedral-angle bending energy gradient (accumulates into grad)."""
    if len(hinges) == 0:
        return
    h0, h1, h2, h3 = hinges[:, 0], hinges[:, 1], hinges[:, 2], hinges[:, 3]
    x0, x1, x2, x3 = x[h0], x[h1], x[h2], x[h3]
    a = x2 - x0
    b = x3 - x0
    c = x3 - x1
    d = x2 - x1
    edge = x3 - x2
    first = np.cross(a, b)
    second = np.cross(c, d)

    al = np.linalg.norm(first, axis=-1)
    bl = np.linalg.norm(second, axis=-1)
    el = np.linalg.norm(edge, axis=-1)
    valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6) & (weights > 0.0)
    if not np.any(valid):
        return

    al_s = np.where(valid, al, np.float32(1.0))[:, None]
    bl_s = np.where(valid, bl, np.float32(1.0))[:, None]
    el_s = np.where(valid, el, np.float32(1.0))[:, None]

    n1 = first / al_s
    n2 = second / bl_s
    tang = edge / el_s
    cross = np.cross(n1, n2)
    cosine = np.sum(n1 * n2, axis=-1)
    sine = np.sum(tang * cross, axis=-1)
    angle = np.arctan2(sine, cosine)
    if rest_angles is not None:
        angle = _wrap_pi(angle - rest_angles.astype(np.float32, copy=False))

    denom = np.maximum(cosine * cosine + sine * sine, np.float32(1e-12))
    scale = np.where(valid, weights * angle / denom, np.float32(0.0))
    dc = (-sine * scale)[:, None]
    ds = (cosine * scale)[:, None]

    v1 = dc * n2 + ds * np.cross(n2, tang)
    g1 = (v1 - n1 * np.sum(n1 * v1, axis=-1, keepdims=True)) / al_s

    v2 = dc * n1 + ds * np.cross(tang, n1)
    g2 = (v2 - n2 * np.sum(n2 * v2, axis=-1, keepdims=True)) / bl_s

    ve = ds * cross
    ge = (ve - tang * np.sum(tang * ve, axis=-1, keepdims=True)) / el_s

    ga = np.cross(b, g1)
    gb = np.cross(g1, a)
    gc = np.cross(d, g2)
    gd = np.cross(g2, c)

    np.add.at(grad, h0, -ga - gb)
    np.add.at(grad, h1, -gc - gd)
    np.add.at(grad, h2, ga + gd - ge)
    np.add.at(grad, h3, gb + gc + ge)


def cloth_bending_energy_numpy(
    x: np.ndarray,
    hinges: np.ndarray,
    weights: np.ndarray,
    rest_angles: np.ndarray | None = None,
) -> float:
    if len(hinges) == 0:
        return 0.0
    x64 = x.astype(np.float64)
    x0, x1, x2, x3 = x64[hinges[:, 0]], x64[hinges[:, 1]], x64[hinges[:, 2]], x64[hinges[:, 3]]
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
    angle = np.arctan2(np.sum(tang * np.cross(n1, n2), axis=-1), np.sum(n1 * n2, axis=-1))
    if rest_angles is not None:
        diff = angle - rest_angles.astype(np.float64, copy=False)
        diff = np.where(diff > np.pi, diff - 2.0 * np.pi, diff)
        angle = np.where(diff < -np.pi, diff + 2.0 * np.pi, diff)
    return float(np.sum(np.where(valid, 0.5 * weights.astype(np.float64) * angle * angle, 0.0)))


def tet_elasticity_gradient_numpy(
    x: np.ndarray,
    tets: np.ndarray,
    dm_inv: np.ndarray,
    volume: np.ndarray,
    mu: float,
    lam: float,
    grad: np.ndarray,
    stiffness_scale: np.ndarray | None = None,
) -> None:
    """Exact 3D Stable Neo-Hookean tetrahedral elasticity gradient (accumulates into grad)."""
    if len(tets) == 0:
        return
    i0, i1, i2, i3 = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    # Ds columns: [x1-x0, x2-x0, x3-x0] -> shape (T, 3, 3)
    ds = np.stack([x[i1] - x[i0], x[i2] - x[i0], x[i3] - x[i0]], axis=-1)
    f = ds @ dm_inv  # (T, 3, 3)
    f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c0 = np.cross(f1, f2)
    c1 = np.cross(f2, f0)
    c2 = np.cross(f0, f1)

    j_det = np.sum(f0 * c0, axis=-1)
    if stiffness_scale is not None:
        sc = stiffness_scale.astype(np.float32, copy=False)
        mu_v = (np.float32(mu) * sc)[:, None]
        lam_v = np.float32(lam) * sc
        shift = np.float32(1.0) + np.float32(mu / max(lam, 1e-8))
        pressure = (lam_v * (j_det - shift))[:, None]
    else:
        mu_v = np.float32(mu)
        pressure = (np.float32(lam) * (j_det - np.float32(1.0 + mu / max(lam, 1e-8))))[:, None]

    stress = np.stack([mu_v * f0 + pressure * c0, mu_v * f1 + pressure * c1, mu_v * f2 + pressure * c2], axis=-1)
    h = (volume[:, None, None] * stress) @ np.swapaxes(dm_inv, 1, 2)  # (T, 3, 3)
    gj, gk, gl = h[:, :, 0], h[:, :, 1], h[:, :, 2]

    np.add.at(grad, i0, -gj - gk - gl)
    np.add.at(grad, i1, gj)
    np.add.at(grad, i2, gk)
    np.add.at(grad, i3, gl)


def tet_elasticity_energy_numpy(
    x: np.ndarray,
    tets: np.ndarray,
    dm_inv: np.ndarray,
    volume: np.ndarray,
    mu: float,
    lam: float,
    stiffness_scale: np.ndarray | None = None,
) -> float:
    if len(tets) == 0:
        return 0.0
    x64 = x.astype(np.float64)
    ds = np.stack([x64[tets[:, 1]] - x64[tets[:, 0]],
                   x64[tets[:, 2]] - x64[tets[:, 0]],
                   x64[tets[:, 3]] - x64[tets[:, 0]]], axis=-1)
    f = ds @ dm_inv.astype(np.float64)
    f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c0 = np.cross(f1, f2)
    sc = 1.0 if stiffness_scale is None else stiffness_scale.astype(np.float64, copy=False)
    mu_v = mu * sc
    lam_v = lam * sc
    stretch = np.sum(f0 * c0, axis=-1) - 1.0 - mu / lam
    inv = np.sum(f * f, axis=(1, 2))
    return float(np.sum(volume.astype(np.float64) * (
        0.5 * mu_v * (inv - 3.0) + 0.5 * lam_v * stretch * stretch - 0.5 * mu_v * mu_v / np.maximum(lam_v, 1e-12)
    )))


def stitch_gradient_numpy(
    x: np.ndarray,
    stitch_indices: np.ndarray,
    stitch_ratios: np.ndarray,
    stiffness: float,
    grad: np.ndarray,
) -> None:
    """Exact sewing / stitching constraint gradient."""
    if len(stitch_indices) == 0 or stiffness <= 0.0:
        return
    i, j, k = stitch_indices[:, 0], stitch_indices[:, 1], stitch_indices[:, 2]
    r = stitch_ratios[:, None]
    gap = (x[i] - x[j]) - r * (x[k] - x[j])
    force = np.float32(stiffness) * gap
    np.add.at(grad, i, force)
    np.add.at(grad, j, -(np.float32(1.0) - r) * force)
    np.add.at(grad, k, -r * force)


def attachment_gradient_numpy(
    x: np.ndarray,
    attachment_ids: np.ndarray,
    attachment_targets: np.ndarray,
    attachment_stiffness: float,
    grad: np.ndarray,
) -> None:
    """Soft spring attachment constraint gradient matching upstream StitchEnergy."""
    if len(attachment_ids) == 0 or attachment_stiffness <= 0.0:
        return
    gap = x[attachment_ids] - attachment_targets
    np.add.at(grad, attachment_ids, np.float32(attachment_stiffness) * gap)
