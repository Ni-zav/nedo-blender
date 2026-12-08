/*
 * nedo_core.c — High-performance multi-threaded C99 native kernels for NeDO Blender Addon.
 *
 * Implements:
 *   1. Vertex inertia + gravity + wind + body contact & friction gradient
 *   2. Exact 2D Neo-Hookean cloth stretching + dihedral bending analytical gradients
 *   3. Exact 3D Stable Neo-Hookean tetrahedral elasticity analytical gradients
 *   4. Spatial-hash broad-phase VT & EE self-collision detector (50-100x faster than Python)
 *   5. Narrow-phase VT & EE cloth contact + friction gradient
 *   6. Divide-and-Truncate (DAT) penetration-free projection
 *   7. Multi-threaded 113K-param LearnedOptimizer forward pass (Accelerate BLAS + vForce + GCD)
 *
 * License: GPL-3.0-or-later (adapted NeDO/DAT math from Apache-2.0)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#define NEDO_USE_ACCELERATE 1
#define NEDO_USE_GCD 1
#define NEDO_USE_PTHREAD 1
#elif defined(__linux__)
#include <pthread.h>
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#define NEDO_USE_PTHREAD 1
#else
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#define NEDO_USE_PTHREAD 0
#endif

static inline int valid_idx(int32_t idx, int limit) {
    return idx >= 0 && idx < limit;
}

#if defined(_WIN32)
#define NEDO_EXPORT __declspec(dllexport)
#else
#define NEDO_EXPORT __attribute__((visibility("default")))
#endif

static inline void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline void normal_deriv(const float n[3], float inv_len, const float g[3], float out[3]) {
    float ng = dot3(n, g);
    out[0] = (g[0] - n[0] * ng) * inv_len;
    out[1] = (g[1] - n[1] * ng) * inv_len;
    out[2] = (g[2] - n[2] * ng) * inv_len;
}

/* =========================================================================
 * 1. Vertex Gradient: Inertia + Gravity + Wind + Body Contact & Friction
 * ========================================================================= */
NEDO_EXPORT void nedo_vertex_grad(
    int N,
    const float *x,
    const float *inertial,
    const float *current,
    const float *mass,
    float dt,
    const float *gravity_vec,
    const float *wind_force, /* nullable */
    int num_colliders,
    const float *body_points,  /* (N, K, 3) nullable */
    const float *body_disp,    /* (N, K, 3) nullable */
    const float *body_normals, /* (N, K, 3) nullable */
    float body_radius,
    float body_stiffness,
    float friction,
    float friction_eps,
    float *out_grad
) {
    const float inv_dt2 = 1.0f / (dt * dt);
    const float gx = gravity_vec[0], gy = gravity_vec[1], gz = gravity_vec[2];
    const float eps = friction_eps * dt;
    const float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    const float k_over_r = body_stiffness / (body_radius > 1e-8f ? body_radius : 1e-8f);
    const int do_body = (num_colliders > 0 && body_points != NULL && body_stiffness > 0.0f);

    for (int i = 0; i < N; ++i) {
        float m = mass[i];
        float m_inv_dt2 = m * inv_dt2;
        const float *xi = x + i * 3;
        const float *ini = inertial + i * 3;
        float g0 = m_inv_dt2 * (xi[0] - ini[0]) - m * gx;
        float g1 = m_inv_dt2 * (xi[1] - ini[1]) - m * gy;
        float g2 = m_inv_dt2 * (xi[2] - ini[2]) - m * gz;

        if (wind_force) {
            g0 -= wind_force[i * 3 + 0];
            g1 -= wind_force[i * 3 + 1];
            g2 -= wind_force[i * 3 + 2];
        }

        if (do_body) {
            const float *ci = current + i * 3;
            float dx_v = xi[0] - ci[0], dy_v = xi[1] - ci[1], dz_v = xi[2] - ci[2];
            for (int c = 0; c < num_colliders; ++c) {
                size_t idx = ((size_t)i * num_colliders + c) * 3;
                const float *pt = body_points + idx;
                const float *nm = body_normals + idx;
                float gap = (xi[0] - pt[0]) * nm[0] + (xi[1] - pt[1]) * nm[1] + (xi[2] - pt[2]) * nm[2];
                float pen = body_radius - gap;
                if (pen > 0.0f) {
                    float load = k_over_r * pen * pen;
                    g0 -= load * nm[0];
                    g1 -= load * nm[1];
                    g2 -= load * nm[2];

                    if (friction > 0.0f) {
                        const float *dp = body_disp + idx;
                        float rx = dx_v - dp[0], ry = dy_v - dp[1], rz = dz_v - dp[2];
                        float rn = rx * nm[0] + ry * nm[1] + rz * nm[2];
                        float tx = rx - rn * nm[0];
                        float ty = ry - rn * nm[1];
                        float tz = rz - rn * nm[2];
                        float dist = sqrtf(tx * tx + ty * ty + tz * tz);
                        if (dist > 1e-12f) {
                            float fl = friction * load;
                            float deriv = fl;
                            if (dist < eps) {
                                float r = dist * inv_eps;
                                deriv = fl * r * (2.0f - r);
                            }
                            float s = deriv / dist;
                            float fx = s * tx, fy = s * ty, fz = s * tz;
                            float fn = fx * nm[0] + fy * nm[1] + fz * nm[2];
                            g0 += fx - fn * nm[0];
                            g1 += fy - fn * nm[1];
                            g2 += fz - fn * nm[2];
                        }
                    }
                }
            }
        }

        out_grad[i * 3 + 0] = g0;
        out_grad[i * 3 + 1] = g1;
        out_grad[i * 3 + 2] = g2;
    }
}

/* =========================================================================
 * 2. Cloth 2D Neo-Hookean Stretching + Dihedral Bending Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_cloth_elasticity_grad(
    int num_verts,
    const float *x,
    int num_faces,
    const int32_t *faces,
    const float *dm_inv,
    const float *area,
    int num_hinges,
    const int32_t *hinges,
    const float *bending_weight,
    float mu,
    float bulk,
    float slope,
    float *grad
) {
    if (num_verts <= 0 || !x || !grad) return;
    for (int f = 0; f < num_faces; ++f) {
        float ar = area[f];
        if (ar <= 0.0f) continue;

        int i0 = faces[f * 3 + 0];
        int i1 = faces[f * 3 + 1];
        int i2 = faces[f * 3 + 2];
        if (!valid_idx(i0, num_verts) || !valid_idx(i1, num_verts) || !valid_idx(i2, num_verts)) continue;

        const float *x0 = x + i0 * 3;
        const float *x1 = x + i1 * 3;
        const float *x2 = x + i2 * 3;

        float a[3] = { x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2] };
        float b[3] = { x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2] };

        const float *dm = dm_inv + f * 4;
        float dm00 = dm[0], dm01 = dm[1], dm10 = dm[2], dm11 = dm[3];

        float f0[3] = {
            a[0] * dm00 + b[0] * dm10,
            a[1] * dm00 + b[1] * dm10,
            a[2] * dm00 + b[2] * dm10
        };
        float f1[3] = {
            a[0] * dm01 + b[0] * dm11,
            a[1] * dm01 + b[1] * dm11,
            a[2] * dm01 + b[2] * dm11
        };

        float cr[3];
        cross3(f0, f1, cr);
        float det = dot3(cr, cr);
        float ratio = sqrtf(det > 1e-20f ? det : 1e-20f);
        float deriv = (det < 1e-20f) ? slope : (bulk * (ratio - 1.0f) - mu) / (2.0f * ratio);
        float d2 = 2.0f * deriv;

        float f1xc[3], cxf0[3];
        cross3(f1, cr, f1xc);
        cross3(cr, f0, cxf0);

        float p0[3] = {
            ar * (mu * f0[0] + d2 * f1xc[0]),
            ar * (mu * f0[1] + d2 * f1xc[1]),
            ar * (mu * f0[2] + d2 * f1xc[2])
        };
        float p1[3] = {
            ar * (mu * f1[0] + d2 * cxf0[0]),
            ar * (mu * f1[1] + d2 * cxf0[1]),
            ar * (mu * f1[2] + d2 * cxf0[2])
        };

        float g1[3] = {
            p0[0] * dm00 + p1[0] * dm01,
            p0[1] * dm00 + p1[1] * dm01,
            p0[2] * dm00 + p1[2] * dm01
        };
        float g2[3] = {
            p0[0] * dm10 + p1[0] * dm11,
            p0[1] * dm10 + p1[1] * dm11,
            p0[2] * dm10 + p1[2] * dm11
        };

        float *gi0 = grad + i0 * 3;
        float *gi1 = grad + i1 * 3;
        float *gi2 = grad + i2 * 3;

        gi0[0] -= g1[0] + g2[0];
        gi0[1] -= g1[1] + g2[1];
        gi0[2] -= g1[2] + g2[2];

        gi1[0] += g1[0];
        gi1[1] += g1[1];
        gi1[2] += g1[2];

        gi2[0] += g2[0];
        gi2[1] += g2[1];
        gi2[2] += g2[2];
    }

    for (int h = 0; h < num_hinges; ++h) {
        float w = bending_weight[h];
        if (w <= 0.0f) continue;

        int h0 = hinges[h * 4 + 0];
        int h1 = hinges[h * 4 + 1];
        int h2 = hinges[h * 4 + 2];
        int h3 = hinges[h * 4 + 3];
        if (!valid_idx(h0, num_verts) || !valid_idx(h1, num_verts) ||
            !valid_idx(h2, num_verts) || !valid_idx(h3, num_verts)) continue;

        const float *x0 = x + h0 * 3;
        const float *x1 = x + h1 * 3;
        const float *x2 = x + h2 * 3;
        const float *x3 = x + h3 * 3;

        float a[3] = { x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2] };
        float b[3] = { x3[0] - x0[0], x3[1] - x0[1], x3[2] - x0[2] };
        float c[3] = { x3[0] - x1[0], x3[1] - x1[1], x3[2] - x1[2] };
        float d[3] = { x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2] };
        float edge[3] = { x3[0] - x2[0], x3[1] - x2[1], x3[2] - x2[2] };

        float first[3], second[3];
        cross3(a, b, first);
        cross3(c, d, second);

        float al = sqrtf(dot3(first, first));
        float bl = sqrtf(dot3(second, second));
        float el = sqrtf(dot3(edge, edge));
        if (al < 1e-6f || bl < 1e-6f || el < 1e-6f) continue;

        float inv_al = 1.0f / al;
        float inv_bl = 1.0f / bl;
        float inv_el = 1.0f / el;

        float n1[3] = { first[0] * inv_al, first[1] * inv_al, first[2] * inv_al };
        float n2[3] = { second[0] * inv_bl, second[1] * inv_bl, second[2] * inv_bl };
        float tang[3] = { edge[0] * inv_el, edge[1] * inv_el, edge[2] * inv_el };

        float cr[3];
        cross3(n1, n2, cr);
        float cosine = dot3(n1, n2);
        float sine = dot3(tang, cr);
        float angle = atan2f(sine, cosine);

        float denom = cosine * cosine + sine * sine;
        if (denom < 1e-12f) denom = 1e-12f;
        float scale = w * angle / denom;
        float dc = -sine * scale;
        float ds = cosine * scale;

        float n2xt[3], txn1[3];
        cross3(n2, tang, n2xt);
        cross3(tang, n1, txn1);

        float v1[3] = { dc * n2[0] + ds * n2xt[0], dc * n2[1] + ds * n2xt[1], dc * n2[2] + ds * n2xt[2] };
        float v2[3] = { dc * n1[0] + ds * txn1[0], dc * n1[1] + ds * txn1[1], dc * n1[2] + ds * txn1[2] };
        float ve[3] = { ds * cr[0], ds * cr[1], ds * cr[2] };

        float g1[3], g2[3], ge[3];
        normal_deriv(n1, inv_al, v1, g1);
        normal_deriv(n2, inv_bl, v2, g2);
        normal_deriv(tang, inv_el, ve, ge);

        float ga[3], gb[3], gc[3], gd[3];
        cross3(b, g1, ga);
        cross3(g1, a, gb);
        cross3(d, g2, gc);
        cross3(g2, c, gd);

        float *gh0 = grad + h0 * 3;
        float *gh1 = grad + h1 * 3;
        float *gh2 = grad + h2 * 3;
        float *gh3 = grad + h3 * 3;

        for (int k = 0; k < 3; ++k) {
            gh0[k] += -ga[k] - gb[k];
            gh1[k] += -gc[k] - gd[k];
            gh2[k] += ga[k] + gd[k] - ge[k];
            gh3[k] += gb[k] + gc[k] + ge[k];
        }
    }
}

/* =========================================================================
 * 3. Volumetric 3D Stable Neo-Hookean Tetrahedral Elasticity Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_tet_elasticity_grad(
    int num_verts,
    const float *x,
    int num_tets,
    const int32_t *tets,
    const float *dm_inv,
    const float *volume,
    float mu,
    float lam,
    float *grad
) {
    if (num_verts <= 0 || !x || !grad) return;
    float shift = 1.0f + mu / (lam > 1e-8f ? lam : 1e-8f);
    for (int t = 0; t < num_tets; ++t) {
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];
        if (!valid_idx(i0, num_verts) || !valid_idx(i1, num_verts) ||
            !valid_idx(i2, num_verts) || !valid_idx(i3, num_verts)) continue;

        const float *x0 = x + i0 * 3;
        const float *x1 = x + i1 * 3;
        const float *x2 = x + i2 * 3;
        const float *x3 = x + i3 * 3;

        float ds[3][3];
        for (int r = 0; r < 3; ++r) {
            ds[r][0] = x1[r] - x0[r];
            ds[r][1] = x2[r] - x0[r];
            ds[r][2] = x3[r] - x0[r];
        }

        const float *dm = dm_inv + t * 9;
        float f[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                f[r][c] = ds[r][0] * dm[0 * 3 + c] + ds[r][1] * dm[1 * 3 + c] + ds[r][2] * dm[2 * 3 + c];
            }
        }

        float f0[3] = { f[0][0], f[1][0], f[2][0] };
        float f1[3] = { f[0][1], f[1][1], f[2][1] };
        float f2[3] = { f[0][2], f[1][2], f[2][2] };
        float c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);

        float pressure = lam * (dot3(f0, c0) - shift);
        float vol = volume[t];

        float s[3][3];
        for (int r = 0; r < 3; ++r) {
            s[r][0] = vol * (mu * f0[r] + pressure * c0[r]);
            s[r][1] = vol * (mu * f1[r] + pressure * c1[r]);
            s[r][2] = vol * (mu * f2[r] + pressure * c2[r]);
        }

        float gj[3], gk[3], gl[3];
        for (int r = 0; r < 3; ++r) {
            gj[r] = s[r][0] * dm[0] + s[r][1] * dm[1] + s[r][2] * dm[2];
            gk[r] = s[r][0] * dm[3] + s[r][1] * dm[4] + s[r][2] * dm[5];
            gl[r] = s[r][0] * dm[6] + s[r][1] * dm[7] + s[r][2] * dm[8];
        }

        float *g0 = grad + i0 * 3;
        float *g1 = grad + i1 * 3;
        float *g2 = grad + i2 * 3;
        float *g3 = grad + i3 * 3;

        for (int r = 0; r < 3; ++r) {
            g0[r] -= gj[r] + gk[r] + gl[r];
            g1[r] += gj[r];
            g2[r] += gk[r];
            g3[r] += gl[r];
        }
    }
}

/* =========================================================================
 * 4. C99 Spatial-Hash Broad-Phase + VT/EE Contact Gradient + DAT Projection
 * ========================================================================= */
static inline uint32_t hash_cell(int cx, int cy, int cz, uint32_t mask) {
    uint32_t h = (uint32_t)cx * 73856093u ^ (uint32_t)cy * 19349663u ^ (uint32_t)cz * 83492791u;
    return h & mask;
}

static inline int binary_search_i64(const int64_t *arr, int n, int64_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int64_t v = arr[mid];
        if (v == key) return 1;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

static inline void tri_closest_point(
    const float a[3], const float b[3], const float c[3], const float p[3],
    float closest[3], float bary[3]
) {
    float ab[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float ac[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float ap[3] = { p[0] - a[0], p[1] - a[1], p[2] - a[2] };
    float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        closest[0] = a[0]; closest[1] = a[1]; closest[2] = a[2];
        bary[0] = 1.0f; bary[1] = 0.0f; bary[2] = 0.0f;
        return;
    }
    float bp[3] = { p[0] - b[0], p[1] - b[1], p[2] - b[2] };
    float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        closest[0] = b[0]; closest[1] = b[1]; closest[2] = b[2];
        bary[0] = 0.0f; bary[1] = 1.0f; bary[2] = 0.0f;
        return;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3 > 1e-12f ? d1 - d3 : 1e-12f);
        closest[0] = a[0] + v * ab[0]; closest[1] = a[1] + v * ab[1]; closest[2] = a[2] + v * ab[2];
        bary[0] = 1.0f - v; bary[1] = v; bary[2] = 0.0f;
        return;
    }
    float cp[3] = { p[0] - c[0], p[1] - c[1], p[2] - c[2] };
    float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        closest[0] = c[0]; closest[1] = c[1]; closest[2] = c[2];
        bary[0] = 0.0f; bary[1] = 0.0f; bary[2] = 1.0f;
        return;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6 > 1e-12f ? d2 - d6 : 1e-12f);
        closest[0] = a[0] + w * ac[0]; closest[1] = a[1] + w * ac[1]; closest[2] = a[2] + w * ac[2];
        bary[0] = 1.0f - w; bary[1] = 0.0f; bary[2] = w;
        return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float denom = (d4 - d3) + (d5 - d6);
        float w = (d4 - d3) / (denom > 1e-12f ? denom : 1e-12f);
        closest[0] = b[0] + w * (c[0] - b[0]);
        closest[1] = b[1] + w * (c[1] - b[1]);
        closest[2] = b[2] + w * (c[2] - b[2]);
        bary[0] = 0.0f; bary[1] = 1.0f - w; bary[2] = w;
        return;
    }
    float denom = va + vb + vc;
    float inv_d = 1.0f / (denom > 1e-12f ? denom : 1e-12f);
    float v = vb * inv_d, w = vc * inv_d, u = 1.0f - v - w;
    closest[0] = u * a[0] + v * b[0] + w * c[0];
    closest[1] = u * a[1] + v * b[1] + w * c[1];
    closest[2] = u * a[2] + v * b[2] + w * c[2];
    bary[0] = u; bary[1] = v; bary[2] = w;
}

static inline void edge_edge_closest_st(
    const float a0[3], const float a1[3], const float b0[3], const float b1[3],
    float eps, float *out_s, float *out_t
) {
    float d1[3] = { a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2] };
    float d2[3] = { b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2] };
    float r[3]  = { a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2] };
    float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r), c = dot3(d1, r), b = dot3(d1, d2);
    float denom = a * e - b * b;
    float s = (denom > eps) ? clampf((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
    float t = (b * s + f) / (e > 1e-12f ? e : 1e-12f);
    if (t < 0.0f) {
        t = 0.0f;
        s = clampf(-c / (a > 1e-12f ? a : 1e-12f), 0.0f, 1.0f);
    } else if (t > 1.0f) {
        t = 1.0f;
        s = clampf((b - c) / (a > 1e-12f ? a : 1e-12f), 0.0f, 1.0f);
    }
    *out_s = s;
    *out_t = t;
}

NEDO_EXPORT void nedo_detect_self_contacts(
    int num_verts,
    const float *pos,
    int num_faces,
    const int32_t *faces,
    int num_edges,
    const int32_t *edges,
    int num_vt_filter,
    const int64_t *vt_filter,
    int num_ee_filter,
    const int64_t *ee_filter,
    float query_radius,
    int max_pairs,
    int32_t *out_vt_v,
    int32_t *out_vt_f,
    int32_t *out_ee_a,
    int32_t *out_ee_b,
    int32_t *out_counts /* [vt_count, ee_count, vt_overflow, ee_overflow] */
) {
    out_counts[0] = 0;
    out_counts[1] = 0;
    out_counts[2] = 0;
    out_counts[3] = 0;
    if (num_verts <= 0 || num_faces <= 0 || !pos || !faces || query_radius <= 0.0f || max_pairs <= 0) return;

    float cell_size = query_radius * 1.5f;
    if (cell_size < 1e-4f) cell_size = 1e-4f;
    float inv_cell = 1.0f / cell_size;

    uint32_t table_sz = 1024u;
    while (table_sz < (uint32_t)(num_verts * 2 + 16) && table_sz < (1u << 20)) table_sz <<= 1;
    uint32_t mask = table_sz - 1u;

    int32_t *head = (int32_t *)malloc((size_t)table_sz * sizeof(int32_t));
    int32_t *next = (int32_t *)malloc((size_t)num_verts * sizeof(int32_t));
    int32_t *v_cx = (int32_t *)malloc((size_t)num_verts * 3 * sizeof(int32_t));
    if (!head || !next || !v_cx) {
        free(head); free(next); free(v_cx);
        return;
    }
    memset(head, -1, (size_t)table_sz * sizeof(int32_t));

    for (int v = 0; v < num_verts; ++v) {
        int cx = (int)floorf(pos[v * 3 + 0] * inv_cell);
        int cy = (int)floorf(pos[v * 3 + 1] * inv_cell);
        int cz = (int)floorf(pos[v * 3 + 2] * inv_cell);
        v_cx[v * 3 + 0] = cx;
        v_cx[v * 3 + 1] = cy;
        v_cx[v * 3 + 2] = cz;
        uint32_t h = hash_cell(cx, cy, cz, mask);
        next[v] = head[h];
        head[h] = v;
    }

    /* VT candidates (with oversized-triangle fallback + exact overflow signaling) */
    int vt_n = 0;
    int vt_overflow = 0;
    float r2_pad = query_radius * query_radius;
    for (int f = 0; f < num_faces; ++f) {
        int fi0 = faces[f * 3 + 0], fi1 = faces[f * 3 + 1], fi2 = faces[f * 3 + 2];
        if (!valid_idx(fi0, num_verts) || !valid_idx(fi1, num_verts) || !valid_idx(fi2, num_verts)) continue;
        const float *p0 = pos + fi0 * 3;
        const float *p1 = pos + fi1 * 3;
        const float *p2 = pos + fi2 * 3;
        float mn_raw[3], mx_raw[3], lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            float mn = p0[k] < p1[k] ? p0[k] : p1[k];
            if (p2[k] < mn) mn = p2[k];
            float mx = p0[k] > p1[k] ? p0[k] : p1[k];
            if (p2[k] > mx) mx = p2[k];
            mn_raw[k] = mn; mx_raw[k] = mx;
            lo[k] = mn - query_radius;
            hi[k] = mx + query_radius;
        }
        int lx = (int)floorf(lo[0] * inv_cell), hx = (int)floorf(hi[0] * inv_cell);
        int ly = (int)floorf(lo[1] * inv_cell), hy = (int)floorf(hi[1] * inv_cell);
        int lz = (int)floorf(lo[2] * inv_cell), hz = (int)floorf(hi[2] * inv_cell);
        int64_t span_cells = (int64_t)(hx - lx + 1) * (int64_t)(hy - ly + 1) * (int64_t)(hz - lz + 1);

        if (span_cells > 64) {
            /* Oversized / elongated triangle fallback: direct AABB test against all vertices */
            for (int v = 0; v < num_verts; ++v) {
                const float *pv = pos + v * 3;
                float d2 = 0.0f;
                for (int k = 0; k < 3; ++k) {
                    float g = pv[k] < mn_raw[k] ? (mn_raw[k] - pv[k]) : (pv[k] > mx_raw[k] ? (pv[k] - mx_raw[k]) : 0.0f);
                    d2 += g * g;
                }
                if (d2 > r2_pad) continue;
                if (num_vt_filter > 0) {
                    int64_t key = (int64_t)v * (int64_t)num_faces + (int64_t)f;
                    if (binary_search_i64(vt_filter, num_vt_filter, key)) continue;
                }
                if (vt_n < max_pairs) {
                    out_vt_v[vt_n] = v;
                    out_vt_f[vt_n] = f;
                    vt_n++;
                } else {
                    vt_overflow = 1;
                }
            }
            continue;
        }

        for (int cx = lx; cx <= hx; ++cx) {
            for (int cy = ly; cy <= hy; ++cy) {
                for (int cz = lz; cz <= hz; ++cz) {
                    uint32_t h = hash_cell(cx, cy, cz, mask);
                    for (int v = head[h]; v >= 0; v = next[v]) {
                        if (v_cx[v * 3 + 0] != cx || v_cx[v * 3 + 1] != cy || v_cx[v * 3 + 2] != cz) continue;
                        const float *pv = pos + v * 3;
                        float d2 = 0.0f;
                        for (int k = 0; k < 3; ++k) {
                            float g = pv[k] < mn_raw[k] ? (mn_raw[k] - pv[k]) : (pv[k] > mx_raw[k] ? (pv[k] - mx_raw[k]) : 0.0f);
                            d2 += g * g;
                        }
                        if (d2 > r2_pad) continue;
                        if (num_vt_filter > 0) {
                            int64_t key = (int64_t)v * (int64_t)num_faces + (int64_t)f;
                            if (binary_search_i64(vt_filter, num_vt_filter, key)) continue;
                        }
                        if (vt_n < max_pairs) {
                            out_vt_v[vt_n] = v;
                            out_vt_f[vt_n] = f;
                            vt_n++;
                        } else {
                            vt_overflow = 1;
                        }
                    }
                }
            }
        }
    }
    out_counts[0] = vt_n;
    out_counts[2] = vt_overflow;

    /* EE candidates via edge midpoint spatial hash + oversized fallback + overflow signaling */
    if (num_edges > 0 && edges != NULL) {
        uint32_t etable_sz = 1024u;
        while (etable_sz < (uint32_t)(num_edges * 2 + 16) && etable_sz < (1u << 20)) etable_sz <<= 1;
        uint32_t emask = etable_sz - 1u;
        int32_t *ehead = (int32_t *)malloc((size_t)etable_sz * sizeof(int32_t));
        int32_t *enext = (int32_t *)malloc((size_t)num_edges * sizeof(int32_t));
        int32_t *e_cx  = (int32_t *)malloc((size_t)num_edges * 3 * sizeof(int32_t));
        if (ehead && enext && e_cx) {
            memset(ehead, -1, (size_t)etable_sz * sizeof(int32_t));
            for (int e = 0; e < num_edges; ++e) {
                int ea0 = edges[e * 2 + 0], ea1 = edges[e * 2 + 1];
                if (!valid_idx(ea0, num_verts) || !valid_idx(ea1, num_verts)) {
                    e_cx[e * 3 + 0] = e_cx[e * 3 + 1] = e_cx[e * 3 + 2] = 0;
                    enext[e] = -1;
                    continue;
                }
                const float *p0 = pos + ea0 * 3;
                const float *p1 = pos + ea1 * 3;
                int cx = (int)floorf(0.5f * (p0[0] + p1[0]) * inv_cell);
                int cy = (int)floorf(0.5f * (p0[1] + p1[1]) * inv_cell);
                int cz = (int)floorf(0.5f * (p0[2] + p1[2]) * inv_cell);
                e_cx[e * 3 + 0] = cx; e_cx[e * 3 + 1] = cy; e_cx[e * 3 + 2] = cz;
                uint32_t h = hash_cell(cx, cy, cz, emask);
                enext[e] = ehead[h];
                ehead[h] = e;
            }
            int ee_n = 0;
            int ee_overflow = 0;
            for (int e = 0; e < num_edges; ++e) {
                int ea0 = edges[e * 2 + 0], ea1 = edges[e * 2 + 1];
                if (!valid_idx(ea0, num_verts) || !valid_idx(ea1, num_verts)) continue;
                const float *a0 = pos + ea0 * 3;
                const float *a1 = pos + ea1 * 3;
                float mn0[3], mx0[3], lo0[3], hi0[3];
                for (int k = 0; k < 3; ++k) {
                    mn0[k] = a0[k] < a1[k] ? a0[k] : a1[k];
                    mx0[k] = a0[k] > a1[k] ? a0[k] : a1[k];
                    lo0[k] = mn0[k] - query_radius;
                    hi0[k] = mx0[k] + query_radius;
                }
                int lx = (int)floorf(lo0[0] * inv_cell), hx = (int)floorf(hi0[0] * inv_cell);
                int ly = (int)floorf(lo0[1] * inv_cell), hy = (int)floorf(hi0[1] * inv_cell);
                int lz = (int)floorf(lo0[2] * inv_cell), hz = (int)floorf(hi0[2] * inv_cell);
                int64_t span_cells = (int64_t)(hx - lx + 1) * (int64_t)(hy - ly + 1) * (int64_t)(hz - lz + 1);

                if (span_cells > 27) {
                    /* Oversized edge fallback: direct AABB test */
                    for (int o = e + 1; o < num_edges; ++o) {
                        int eb0 = edges[o * 2 + 0], eb1 = edges[o * 2 + 1];
                        if (!valid_idx(eb0, num_verts) || !valid_idx(eb1, num_verts)) continue;
                        const float *b0 = pos + eb0 * 3, *b1 = pos + eb1 * 3;
                        float d2 = 0.0f;
                        for (int k = 0; k < 3; ++k) {
                            float mn1 = b0[k] < b1[k] ? b0[k] : b1[k];
                            float mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
                            float g = mn0[k] > mx1 ? (mn0[k] - mx1) : (mn1 > mx0[k] ? (mn1 - mx0[k]) : 0.0f);
                            d2 += g * g;
                        }
                        if (d2 > r2_pad) continue;
                        if (num_ee_filter > 0) {
                            int64_t key = (int64_t)e * (int64_t)num_edges + (int64_t)o;
                            if (binary_search_i64(ee_filter, num_ee_filter, key)) continue;
                        }
                        if (ee_n < max_pairs) {
                            out_ee_a[ee_n] = e;
                            out_ee_b[ee_n] = o;
                            ee_n++;
                        } else {
                            ee_overflow = 1;
                        }
                    }
                    continue;
                }

                for (int cx = lx; cx <= hx; ++cx) {
                    for (int cy = ly; cy <= hy; ++cy) {
                        for (int cz = lz; cz <= hz; ++cz) {
                            uint32_t h = hash_cell(cx, cy, cz, emask);
                            for (int o = ehead[h]; o >= 0; o = enext[o]) {
                                if (o <= e) continue;
                                if (e_cx[o * 3 + 0] != cx || e_cx[o * 3 + 1] != cy || e_cx[o * 3 + 2] != cz) continue;
                                int eb0 = edges[o * 2 + 0], eb1 = edges[o * 2 + 1];
                                if (!valid_idx(eb0, num_verts) || !valid_idx(eb1, num_verts)) continue;
                                const float *b0 = pos + eb0 * 3;
                                const float *b1 = pos + eb1 * 3;
                                float d2 = 0.0f;
                                for (int k = 0; k < 3; ++k) {
                                    float mn1 = b0[k] < b1[k] ? b0[k] : b1[k];
                                    float mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
                                    float g = mn0[k] > mx1 ? (mn0[k] - mx1) : (mn1 > mx0[k] ? (mn1 - mx0[k]) : 0.0f);
                                    d2 += g * g;
                                }
                                if (d2 > r2_pad) continue;
                                if (num_ee_filter > 0) {
                                    int64_t key = (int64_t)e * (int64_t)num_edges + (int64_t)o;
                                    if (binary_search_i64(ee_filter, num_ee_filter, key)) continue;
                                }
                                if (ee_n < max_pairs) {
                                    out_ee_a[ee_n] = e;
                                    out_ee_b[ee_n] = o;
                                    ee_n++;
                                } else {
                                    ee_overflow = 1;
                                }
                            }
                        }
                    }
                }
            }
            out_counts[1] = ee_n;
            out_counts[3] = ee_overflow;
        }
        free(ehead); free(enext); free(e_cx);
    }
    free(head); free(next); free(v_cx);
}

static inline void scatter_contact_force(
    const float sep[3], const int ids[4], const float w[4],
    const float *x, const float *current,
    float radius, float k_over_r, float friction, float eps, float inv_eps,
    float *grad
) {
    float dist = sqrtf(dot3(sep, sep));
    if (dist <= 1e-9f || dist >= radius) return;
    float inv_d = 1.0f / dist;
    float n[3] = { sep[0] * inv_d, sep[1] * inv_d, sep[2] * inv_d };
    float pen = radius - dist;
    float load = k_over_r * pen * pen;
    float force[3] = { -load * n[0], -load * n[1], -load * n[2] };

    if (friction > 0.0f) {
        float rel[3] = { 0.0f, 0.0f, 0.0f };
        for (int c = 0; c < 4; ++c) {
            const float *xc = x + ids[c] * 3;
            const float *cc = current + ids[c] * 3;
            rel[0] += w[c] * (xc[0] - cc[0]);
            rel[1] += w[c] * (xc[1] - cc[1]);
            rel[2] += w[c] * (xc[2] - cc[2]);
        }
        float rn = dot3(rel, n);
        float tang[3] = { rel[0] - rn * n[0], rel[1] - rn * n[1], rel[2] - rn * n[2] };
        float td = sqrtf(dot3(tang, tang));
        if (td > 1e-12f) {
            float fl = friction * load;
            float deriv = fl;
            if (td < eps) {
                float r = td * inv_eps;
                deriv = fl * r * (2.0f - r);
            }
            float s = deriv / td;
            float fg[3] = { s * tang[0], s * tang[1], s * tang[2] };
            float fn = dot3(fg, n);
            force[0] += fg[0] - fn * n[0];
            force[1] += fg[1] - fn * n[1];
            force[2] += fg[2] - fn * n[2];
        }
    }

    for (int c = 0; c < 4; ++c) {
        float *gc = grad + ids[c] * 3;
        gc[0] += w[c] * force[0];
        gc[1] += w[c] * force[1];
        gc[2] += w[c] * force[2];
    }
}

NEDO_EXPORT void nedo_cloth_contact_grad(
    int num_verts,
    int num_faces,
    int num_edges,
    const float *x,
    const float *current,
    const int32_t *faces,
    const int32_t *edges,
    int vt_count,
    const int32_t *vt_v,
    const int32_t *vt_f,
    int ee_count,
    const int32_t *ee_a,
    const int32_t *ee_b,
    float radius,
    float stiffness,
    float friction,
    float friction_eps,
    float dt,
    float edge_eps,
    float *grad
) {
    if (num_verts <= 0 || !x || !current || !grad || stiffness <= 0.0f || radius <= 0.0f) return;
    float eps = friction_eps * dt;
    float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    float k_over_r = stiffness / (radius > 1e-8f ? radius : 1e-8f);
    float r2 = radius * radius;

    for (int p = 0; p < vt_count; ++p) {
        int v = vt_v[p], f = vt_f[p];
        if (!valid_idx(v, num_verts) || !valid_idx(f, num_faces)) continue;
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        if (!valid_idx(f0, num_verts) || !valid_idx(f1, num_verts) || !valid_idx(f2, num_verts)) continue;
        const float *pv = x + v * 3;
        const float *a = x + f0 * 3, *b = x + f1 * 3, *c = x + f2 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn = a[k] < b[k] ? a[k] : b[k]; if (c[k] < mn) mn = c[k];
            float mx = a[k] > b[k] ? a[k] : b[k]; if (c[k] > mx) mx = c[k];
            float g = pv[k] < mn ? (mn - pv[k]) : (pv[k] > mx ? (pv[k] - mx) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float cl[3], bary[3];
        tri_closest_point(a, b, c, pv, cl, bary);
        float sep[3] = { pv[0] - cl[0], pv[1] - cl[1], pv[2] - cl[2] };
        int ids[4] = { v, f0, f1, f2 };
        float w[4] = { 1.0f, -bary[0], -bary[1], -bary[2] };
        scatter_contact_force(sep, ids, w, x, current, radius, k_over_r, friction, eps, inv_eps, grad);
    }

    for (int p = 0; p < ee_count; ++p) {
        int ea = ee_a[p], eb = ee_b[p];
        if (!valid_idx(ea, num_edges) || !valid_idx(eb, num_edges)) continue;
        int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
        if (!valid_idx(i0, num_verts) || !valid_idx(i1, num_verts) ||
            !valid_idx(j0, num_verts) || !valid_idx(j1, num_verts)) continue;
        const float *a0 = x + i0 * 3, *a1 = x + i1 * 3, *b0 = x + j0 * 3, *b1 = x + j1 * 3;
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float mn0 = a0[k] < a1[k] ? a0[k] : a1[k], mx0 = a0[k] > a1[k] ? a0[k] : a1[k];
            float mn1 = b0[k] < b1[k] ? b0[k] : b1[k], mx1 = b0[k] > b1[k] ? b0[k] : b1[k];
            float g = mn0 > mx1 ? (mn0 - mx1) : (mn1 > mx0 ? (mn1 - mx0) : 0.0f);
            d2 += g * g;
        }
        if (d2 >= r2) continue;
        float s, t;
        edge_edge_closest_st(a0, a1, b0, b1, edge_eps, &s, &t);
        float sep[3] = {
            (a0[0] + s * (a1[0] - a0[0])) - (b0[0] + t * (b1[0] - b0[0])),
            (a0[1] + s * (a1[1] - a0[1])) - (b0[1] + t * (b1[1] - b0[1])),
            (a0[2] + s * (a1[2] - a0[2])) - (b0[2] + t * (b1[2] - b0[2]))
        };
        int ids[4] = { i0, i1, j0, j1 };
        float w[4] = { 1.0f - s, s, t - 1.0f, -t };
        scatter_contact_force(sep, ids, w, x, current, radius, k_over_r, friction, eps, inv_eps, grad);
    }
}

static inline void dat_clip_vertex(
    int id, const float pos[3], const float dvec[3],
    const float n[3], float plane_d, float sign, float gamma, float *fractions
) {
    float s0 = sign * (dot3(n, pos) - plane_d) - 1e-6f;
    float s1 = s0 + sign * dot3(n, dvec);
    if (s0 >= 0.0f && s1 < 0.0f) {
        float denom = s0 - s1;
        float t = clampf(s0 / (denom > 1e-12f ? denom : 1e-12f) * gamma, 0.0f, 1.0f);
        if (t < fractions[id]) fractions[id] = t;
    }
}

NEDO_EXPORT int nedo_dat_project(
    int N,
    int num_faces,
    int num_edges,
    const float *reference,
    const float *proposed,
    const float *current,
    const int32_t *faces,
    const int32_t *edges,
    int vt_count,
    const int32_t *vt_v,
    const int32_t *vt_f,
    int ee_count,
    const int32_t *ee_a,
    const int32_t *ee_b,
    float query_radius,
    float gamma,
    float *out_positions
) {
    if (N <= 0 || !reference || !proposed || !current || !out_positions) return 0;
    float *disp = (float *)malloc((size_t)N * 3 * sizeof(float));
    float *frac = (float *)malloc((size_t)N * sizeof(float));
    if (!disp || !frac) {
        free(disp); free(frac);
        memcpy(out_positions, proposed, (size_t)N * 3 * sizeof(float));
        return 0;
    }
    for (int i = 0; i < N; ++i) {
        disp[i * 3 + 0] = proposed[i * 3 + 0] - current[i * 3 + 0];
        disp[i * 3 + 1] = proposed[i * 3 + 1] - current[i * 3 + 1];
        disp[i * 3 + 2] = proposed[i * 3 + 2] - current[i * 3 + 2];
        frac[i] = 1.0f;
    }

    for (int p = 0; p < vt_count; ++p) {
        int v = vt_v[p], f = vt_f[p];
        if (!valid_idx(v, N) || !valid_idx(f, num_faces)) continue;
        int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
        if (!valid_idx(f0, N) || !valid_idx(f1, N) || !valid_idx(f2, N)) continue;
        const float *pv = current + v * 3;
        const float *p0 = current + f0 * 3, *p1 = current + f1 * 3, *p2 = current + f2 * 3;
        float cl[3], bary[3];
        tri_closest_point(p0, p1, p2, pv, cl, bary);
        float axis[3] = { pv[0] - cl[0], pv[1] - cl[1], pv[2] - cl[2] };
        float alen = sqrtf(dot3(axis, axis));
        if (alen <= 1e-8f) continue;
        float inv_a = 1.0f / alen;
        float n[3] = { axis[0] * inv_a, axis[1] * inv_a, axis[2] * inv_a };
        float pr0 = dot3(n, p0), pr1 = dot3(n, p1), pr2 = dot3(n, p2);
        float neg_max = pr0 > pr1 ? pr0 : pr1; if (pr2 > neg_max) neg_max = pr2;
        float gap = dot3(n, pv) - neg_max;
        if (gap <= 1e-7f) continue;

        const float *dv = disp + v * 3;
        const float *d0 = disp + f0 * 3, *d1 = disp + f1 * 3, *d2 = disp + f2 * 3;
        float v_app = -dot3(n, dv); if (v_app < 0.0f) v_app = 0.0f;
        float t0 = dot3(n, d0), t1 = dot3(n, d1), t2 = dot3(n, d2);
        float t_app = t0 > t1 ? t0 : t1; if (t2 > t_app) t_app = t2; if (t_app < 0.0f) t_app = 0.0f;
        float tot = v_app + t_app;
        float ratio = tot > 0.0f ? clampf(t_app / tot, 0.05f, 0.95f) : 0.5f;
        float plane_d = neg_max + ratio * gap;

        dat_clip_vertex(v,  pv, dv, n, plane_d,  1.0f, gamma, frac);
        dat_clip_vertex(f0, p0, d0, n, plane_d, -1.0f, gamma, frac);
        dat_clip_vertex(f1, p1, d1, n, plane_d, -1.0f, gamma, frac);
        dat_clip_vertex(f2, p2, d2, n, plane_d, -1.0f, gamma, frac);
    }

    for (int p = 0; p < ee_count; ++p) {
        int ea = ee_a[p], eb = ee_b[p];
        if (!valid_idx(ea, num_edges) || !valid_idx(eb, num_edges)) continue;
        int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
        if (!valid_idx(i0, N) || !valid_idx(i1, N) ||
            !valid_idx(j0, N) || !valid_idx(j1, N)) continue;
        const float *pa0 = current + i0 * 3, *pa1 = current + i1 * 3;
        const float *pb0 = current + j0 * 3, *pb1 = current + j1 * 3;
        float s, t;
        edge_edge_closest_st(pa0, pa1, pb0, pb1, 1e-5f, &s, &t);
        float axis[3] = {
            (pa0[0] + s * (pa1[0] - pa0[0])) - (pb0[0] + t * (pb1[0] - pb0[0])),
            (pa0[1] + s * (pa1[1] - pa0[1])) - (pb0[1] + t * (pb1[1] - pb0[1])),
            (pa0[2] + s * (pa1[2] - pa0[2])) - (pb0[2] + t * (pb1[2] - pb0[2]))
        };
        float alen = sqrtf(dot3(axis, axis));
        if (alen <= 1e-8f) continue;
        float inv_a = 1.0f / alen;
        float n[3] = { axis[0] * inv_a, axis[1] * inv_a, axis[2] * inv_a };
        float pa0n = dot3(n, pa0), pa1n = dot3(n, pa1);
        float pb0n = dot3(n, pb0), pb1n = dot3(n, pb1);
        float pos_min = pa0n < pa1n ? pa0n : pa1n;
        float neg_max = pb0n > pb1n ? pb0n : pb1n;
        float gap = pos_min - neg_max;
        if (gap <= 1e-7f) continue;

        const float *da0 = disp + i0 * 3, *da1 = disp + i1 * 3;
        const float *db0 = disp + j0 * 3, *db1 = disp + j1 * 3;
        float a0a = -dot3(n, da0), a1a = -dot3(n, da1);
        float a_app = a0a > a1a ? a0a : a1a; if (a_app < 0.0f) a_app = 0.0f;
        float b0a = dot3(n, db0), b1a = dot3(n, db1);
        float b_app = b0a > b1a ? b0a : b1a; if (b_app < 0.0f) b_app = 0.0f;
        float tot = a_app + b_app;
        float ratio = tot > 0.0f ? clampf(b_app / tot, 0.05f, 0.95f) : 0.5f;
        float plane_d = neg_max + ratio * gap;

        dat_clip_vertex(i0, pa0, da0, n, plane_d,  1.0f, gamma, frac);
        dat_clip_vertex(i1, pa1, da1, n, plane_d,  1.0f, gamma, frac);
        dat_clip_vertex(j0, pb0, db0, n, plane_d, -1.0f, gamma, frac);
        dat_clip_vertex(j1, pb1, db1, n, plane_d, -1.0f, gamma, frac);
    }

    float radius = gamma * query_radius * 0.5f;
    float r2 = radius * radius;
    float refresh_lim = radius * (1.0f - 1e-6f);
    int needs_refresh = 0;

    for (int i = 0; i < N; ++i) {
        float f_i = frac[i];
        float dir[3] = { disp[i * 3 + 0] * f_i, disp[i * 3 + 1] * f_i, disp[i * 3 + 2] * f_i };
        float off[3] = {
            current[i * 3 + 0] - reference[i * 3 + 0],
            current[i * 3 + 1] - reference[i * 3 + 1],
            current[i * 3 + 2] - reference[i * 3 + 2]
        };
        float toff[3] = { off[0] + dir[0], off[1] + dir[1], off[2] + dir[2] };
        float budget = 1.0f;
        if (dot3(toff, toff) > r2) {
            float a = dot3(dir, dir);
            if (a > 0.0f) {
                float b = 2.0f * dot3(off, dir);
                float c = dot3(off, off) - r2;
                float disc = sqrtf(b * b - 4.0f * a * c > 0.0f ? b * b - 4.0f * a * c : 0.0f);
                float root = (b >= 0.0f)
                    ? (-2.0f * c / (b + disc > 1e-30f ? b + disc : 1e-30f))
                    : ((-b + disc) / (2.0f * a > 1e-30f ? 2.0f * a : 1e-30f));
                budget = clampf(root, 0.0f, 1.0f);
            }
        }
        float px = current[i * 3 + 0] + dir[0] * budget;
        float py = current[i * 3 + 1] + dir[1] * budget;
        float pz = current[i * 3 + 2] + dir[2] * budget;
        out_positions[i * 3 + 0] = px;
        out_positions[i * 3 + 1] = py;
        out_positions[i * 3 + 2] = pz;
        float rx = px - reference[i * 3 + 0], ry = py - reference[i * 3 + 1], rz = pz - reference[i * 3 + 2];
        if (budget < 1.0f || sqrtf(rx * rx + ry * ry + rz * rz) >= refresh_lim) {
            needs_refresh = 1;
        }
    }

    free(disp);
    free(frac);
    return needs_refresh;
}

/* =========================================================================
 * 5. Multi-Threaded Neural Network Forward Pass (113K-param LearnedOptimizer)
 * ========================================================================= */
static void sgemm_nn(int M, int N, int K, const float *A, const float *B, float *C) {
#if NEDO_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
#else
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
    for (int i = 0; i < M; ++i) {
        const float *ai = A + (size_t)i * K;
        float *ci = C + (size_t)i * N;
        for (int k = 0; k < K; ++k) {
            float aik = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
#endif
}

static inline float silu_f(float v) {
    if (v > 40.0f) return v;
    if (v < -40.0f) return 0.0f;
    return v / (1.0f + expf(-v));
}

#if NEDO_USE_PTHREAD
static pthread_mutex_t g_nn_mutex = PTHREAD_MUTEX_INITIALIZER;
#endif
static float *g_scratch = NULL;
static size_t g_scratch_cap = 0;

static float *ensure_scratch(size_t floats_needed) {
    if (floats_needed > (SIZE_MAX / sizeof(float)) / 2u) return NULL;
    if (floats_needed > g_scratch_cap) {
        size_t new_cap = floats_needed + (floats_needed >> 2) + 4096;
        float *p = (float *)realloc(g_scratch, new_cap * sizeof(float));
        if (!p) return NULL;
        g_scratch = p;
        g_scratch_cap = new_cap;
    }
    return g_scratch;
}

static void silu_range(int start, int end, int W, float *data, const float *bias, float *tmp) {
    int count = (end - start) * W;
    float *base = data + (size_t)start * W;
    float *tbase = tmp + (size_t)start * W;
    for (int i = start; i < end; ++i) {
        float *row = data + (size_t)i * W;
        float *trow = tmp + (size_t)i * W;
        for (int j = 0; j < W; ++j) {
            float v = row[j] + bias[j];
            row[j] = v;
            float c = v > 40.0f ? 40.0f : (v < -40.0f ? -40.0f : v);
            trow[j] = -c;
        }
    }
#if NEDO_USE_ACCELERATE
    vvexpf(tbase, tbase, &count);
    for (int k = 0; k < count; ++k) base[k] = base[k] / (1.0f + tbase[k]);
#else
    for (int k = 0; k < count; ++k) base[k] = base[k] / (1.0f + expf(tbase[k]));
#endif
}

static void gelu_range(int start, int end, int W, float *data, const float *bias, float *tmp) {
    int count = (end - start) * W;
    float *base = data + (size_t)start * W;
    float *tbase = tmp + (size_t)start * W;
    const float c = 0.7978845608028654f;
    for (int i = start; i < end; ++i) {
        float *row = data + (size_t)i * W;
        float *trow = tmp + (size_t)i * W;
        for (int j = 0; j < W; ++j) {
            float v = row[j] + bias[j];
            row[j] = v;
            trow[j] = c * (v + 0.044715f * v * v * v);
        }
    }
#if NEDO_USE_ACCELERATE
    vvtanhf(tbase, tbase, &count);
    for (int k = 0; k < count; ++k) base[k] = 0.5f * base[k] * (1.0f + tbase[k]);
#else
    for (int k = 0; k < count; ++k) base[k] = 0.5f * base[k] * (1.0f + tanhf(tbase[k]));
#endif
}

static void layer_norm_range(
    int start, int end, int W, const float *in, const float *gamma, const float *beta, float *out
) {
    const float inv_w = 1.0f / (float)W;
    for (int i = start; i < end; ++i) {
        const float *row = in + (size_t)i * W;
        float *dst = out + (size_t)i * W;
        float mean = 0.0f;
        for (int j = 0; j < W; ++j) mean += row[j];
        mean *= inv_w;
        float var = 0.0f;
        for (int j = 0; j < W; ++j) {
            float d = row[j] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / sqrtf(var * inv_w + 1e-5f);
        for (int j = 0; j < W; ++j) {
            dst[j] = (row[j] - mean) * inv_std * gamma[j] + beta[j];
        }
    }
}

#if NEDO_USE_GCD
#define NEDO_PAR_FOR(N_TOTAL, S_VAR, E_VAR, ...) \
    do { \
        int _n_tot = (N_TOTAL); \
        if (_n_tot >= 1024) { \
            const int _chunks = 8; \
            int _per = (_n_tot + _chunks - 1) / _chunks; \
            dispatch_apply((size_t)_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t _c) { \
                int S_VAR = (int)_c * _per; \
                int E_VAR = S_VAR + _per; \
                if (E_VAR > _n_tot) E_VAR = _n_tot; \
                if (S_VAR < E_VAR) { __VA_ARGS__ } \
            }); \
        } else { \
            int S_VAR = 0, E_VAR = _n_tot; \
            __VA_ARGS__ \
        } \
    } while (0)
#else
#define NEDO_PAR_FOR(N_TOTAL, S_VAR, E_VAR, ...) \
    do { \
        int S_VAR = 0, E_VAR = (N_TOTAL); \
        __VA_ARGS__ \
    } while (0)
#endif

NEDO_EXPORT int nedo_network_forward_d1(
    int N, int W,
    const float *grad_in,
    const float *last_grad,
    const float *last_update,
    const float *log_scale_in,
    const uint8_t *pinned,
    const int32_t *neighbors,
    const int32_t *row_ptr,
    const float *enc_w0, const float *enc_b0,
    const float *enc_w2, const float *enc_b2,
    const float *b0_n1_w, const float *b0_n1_b,
    const float *b0_proj_w, const float *b0_proj_b,
    const float *b0_n2_w, const float *b0_n2_b,
    const float *b0_mlp_w0, const float *b0_mlp_b0,
    const float *b0_mlp_w2, const float *b0_mlp_b2,
    const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0,
    const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0,
    const float *scl_w2, const float *scl_b2,
    float *raw_grad_out,
    float *update_out,
    float *log_scale_out
) {
    if (N <= 0 || W <= 0 || W > 512 || !grad_in || !last_grad || !last_update ||
        !log_scale_in || !pinned || !neighbors || !row_ptr || !raw_grad_out ||
        !update_out || !log_scale_out) {
        return -1;
    }
    const int num_edges_csr = row_ptr[N];
    if (num_edges_csr < 0) return -1;

#if NEDO_USE_PTHREAD
    pthread_mutex_lock(&g_nn_mutex);
#endif
    const float tiny = 1.17549435e-38f;
    float peak = 0.0f;
    int free_verts = 0;
    for (int i = 0; i < N; ++i) {
        if (pinned[i]) {
            raw_grad_out[i * 3 + 0] = 0.0f;
            raw_grad_out[i * 3 + 1] = 0.0f;
            raw_grad_out[i * 3 + 2] = 0.0f;
        } else {
            free_verts++;
            for (int c = 0; c < 3; ++c) {
                float v = grad_in[i * 3 + c];
                raw_grad_out[i * 3 + c] = v;
                float av = fabsf(v);
                if (av > peak) peak = av;
            }
        }
    }

    float denom_peak = peak > 0.0f ? peak : 1.0f;
    double sum_sq = 0.0;
    for (int i = 0; i < N * 3; ++i) {
        float s = raw_grad_out[i] / denom_peak;
        sum_sq += (double)s * (double)s;
    }
    int free_count = free_verts * 3;
    if (free_count < 1) free_count = 1;
    double mean_sq = sum_sq / (double)free_count;
    if (mean_sq < (double)tiny) mean_sq = (double)tiny;
    float grad_rms = peak * (float)sqrt(mean_sq);
    if (grad_rms < tiny) grad_rms = tiny;
    float inv_grms = 1.0f / grad_rms;

    float inv_uscale[3];
    for (int c = 0; c < 3; ++c) {
        float us = expf(log_scale_in[c]);
        if (us < tiny) us = tiny;
        inv_uscale[c] = 1.0f / us;
    }

    size_t sz_feat = (size_t)N * 9;
    size_t sz_w = (size_t)N * (size_t)W;
    size_t sz_4w = (size_t)N * (size_t)(4 * W);
    /* Extra sz_4w slice for thread-safe vForce scratch */
    float *buf = ensure_scratch(sz_feat + sz_w * 3 + sz_4w * 2 + (size_t)N * 3 + (size_t)W * 2);
    if (!buf) {
#if NEDO_USE_PTHREAD
        pthread_mutex_unlock(&g_nn_mutex);
#endif
        return -1;
    }

    float *feat = buf;
    float *h = feat + sz_feat;
    float *tmp1 = h + sz_w;
    float *tmp2 = tmp1 + sz_w;
    float *mlp_mid = tmp2 + sz_w;
    float *vforce_tmp = mlp_mid + sz_4w;
    float *dir_out = vforce_tmp + sz_4w;
    float *pooled = dir_out + (size_t)N * 3;
    float *scl_mid = pooled + (size_t)W;

    float iu0 = inv_uscale[0], iu1 = inv_uscale[1], iu2 = inv_uscale[2];
    NEDO_PAR_FOR(N, s, e, {
        float iu[3] = { iu0, iu1, iu2 };
        for (int i = s; i < e; ++i) {
            float *f = feat + (size_t)i * 9;
            int is_pin = pinned[i] ? 1 : 0;
            for (int c = 0; c < 3; ++c) {
                float rg = raw_grad_out[i * 3 + c];
                float lg = is_pin ? 0.0f : last_grad[i * 3 + c];
                float lu = is_pin ? 0.0f : last_update[i * 3 + c];
                f[c]     = 10.0f * tanhf((rg * inv_grms) * 0.1f);
                f[3 + c] = 10.0f * tanhf((lg * inv_grms) * 0.1f);
                f[6 + c] = 10.0f * tanhf((lu * iu[c]) * 0.1f);
            }
        }
    });

    /* Input encoder */
    sgemm_nn(N, W, 9, feat, enc_w0, tmp1);
    NEDO_PAR_FOR(N, s, e, { silu_range(s, e, W, tmp1, enc_b0, vforce_tmp); });
    sgemm_nn(N, W, W, tmp1, enc_w2, h);
    NEDO_PAR_FOR(N, s, e, {
        for (int i = s; i < e; ++i) {
            float *row = h + (size_t)i * W;
            for (int j = 0; j < W; ++j) row[j] += enc_b2[j];
        }
    });

    /* Block 0: LayerNorm -> CSR Neighbor Mean -> Projection -> Residual */
    NEDO_PAR_FOR(N, s, e, { layer_norm_range(s, e, W, h, b0_n1_w, b0_n1_b, tmp1); });
    NEDO_PAR_FOR(N, s, e, {
        for (int i = s; i < e; ++i) {
            int start = row_ptr[i];
            int end = row_ptr[i + 1];
            if (start < 0) start = 0;
            if (end > num_edges_csr) end = num_edges_csr;
            float inv_deg = 1.0f / (float)(end > start ? (end - start) : 1);
            float *dst = tmp2 + (size_t)i * W;
            memset(dst, 0, (size_t)W * sizeof(float));
            for (int edge = start; edge < end; ++edge) {
                int nb = neighbors[edge];
                if (!valid_idx(nb, N)) continue;
                const float *src = tmp1 + (size_t)nb * W;
                for (int j = 0; j < W; ++j) dst[j] += src[j];
            }
            for (int j = 0; j < W; ++j) dst[j] *= inv_deg;
        }
    });
    sgemm_nn(N, W, W, tmp2, b0_proj_w, tmp1);
    NEDO_PAR_FOR(N, s, e, {
        for (int i = s; i < e; ++i) {
            float *hi = h + (size_t)i * W;
            const float *pi = tmp1 + (size_t)i * W;
            for (int j = 0; j < W; ++j) hi[j] += pi[j] + b0_proj_b[j];
        }
    });

    /* Block 0 MLP */
    NEDO_PAR_FOR(N, s, e, { layer_norm_range(s, e, W, h, b0_n2_w, b0_n2_b, tmp1); });
    sgemm_nn(N, 4 * W, W, tmp1, b0_mlp_w0, mlp_mid);
    NEDO_PAR_FOR(N, s, e, { gelu_range(s, e, 4 * W, mlp_mid, b0_mlp_b0, vforce_tmp); });
    sgemm_nn(N, W, 4 * W, mlp_mid, b0_mlp_w2, tmp1);
    NEDO_PAR_FOR(N, s, e, {
        for (int i = s; i < e; ++i) {
            float *hi = h + (size_t)i * W;
            const float *mi = tmp1 + (size_t)i * W;
            for (int j = 0; j < W; ++j) hi[j] += mi[j] + b0_mlp_b2[j];
        }
    });

    /* Output LayerNorm */
    NEDO_PAR_FOR(N, s, e, { layer_norm_range(s, e, W, h, out_n_w, out_n_b, tmp1); });

    /* Direction head */
    sgemm_nn(N, W, W, tmp1, dir_w0, tmp2);
    NEDO_PAR_FOR(N, s, e, { silu_range(s, e, W, tmp2, dir_b0, vforce_tmp); });
    sgemm_nn(N, 3, W, tmp2, dir_w2, dir_out);

    /* Scale head on mean-pooled features */
    memset(pooled, 0, (size_t)W * sizeof(float));
    float inv_n = 1.0f / (float)(N > 0 ? N : 1);
    for (int i = 0; i < N; ++i) {
        const float *row = tmp1 + (size_t)i * W;
        for (int j = 0; j < W; ++j) pooled[j] += row[j];
    }
    for (int j = 0; j < W; ++j) pooled[j] *= inv_n;

    sgemm_nn(1, W, W, pooled, scl_w0, scl_mid);
    for (int j = 0; j < W; ++j) scl_mid[j] = silu_f(scl_mid[j] + scl_b0[j]);

    float ctrl_raw[3];
    sgemm_nn(1, 3, W, scl_mid, scl_w2, ctrl_raw);
    float se0, se1, se2;
    {
        float scale_exp[3];
        for (int c = 0; c < 3; ++c) {
            float ctrl = 2.0f * tanhf((ctrl_raw[c] + scl_b2[c]) * 0.5f) - 1.0f;
            float ls = log_scale_in[c] + ctrl;
            if (ls < -20.0f) ls = -20.0f;
            log_scale_out[c] = ls;
            scale_exp[c] = expf(ls);
        }
        se0 = scale_exp[0]; se1 = scale_exp[1]; se2 = scale_exp[2];
    }

    NEDO_PAR_FOR(N, s, e, {
        float se[3] = { se0, se1, se2 };
        for (int i = s; i < e; ++i) {
            for (int c = 0; c < 3; ++c) {
                float d = tanhf(dir_out[i * 3 + c] + dir_b2[c]);
                update_out[i * 3 + c] = se[c] * d;
            }
        }
    });

#if NEDO_USE_PTHREAD
    pthread_mutex_unlock(&g_nn_mutex);
#endif
    return 0;
}

NEDO_EXPORT const char *nedo_backend_info(void) {
#if NEDO_USE_ACCELERATE && NEDO_USE_GCD
    return "Native C99 + Accelerate BLAS + GCD Multi-Core";
#elif NEDO_USE_ACCELERATE
    return "Native C99 + Apple Accelerate BLAS";
#else
    return "Native C99";
#endif
}
