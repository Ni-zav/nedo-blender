/*
 * nedo_core.c — High-performance C99 native kernels for NeDO Blender Addon.
 *
 * Implements:
 *   1. Exact 2D Neo-Hookean cloth stretching + dihedral bending analytical gradients
 *   2. Exact 3D Stable Neo-Hookean tetrahedral elasticity analytical gradients
 *   3. Exact 113K-parameter LearnedOptimizer forward pass (Apple Accelerate BLAS on macOS)
 *
 * License: Apache-2.0
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define NEDO_USE_ACCELERATE 1
#else
#define NEDO_USE_ACCELERATE 0
#endif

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

static inline void normal_deriv(const float n[3], float inv_len, const float g[3], float out[3]) {
    float ng = dot3(n, g);
    out[0] = (g[0] - n[0] * ng) * inv_len;
    out[1] = (g[1] - n[1] * ng) * inv_len;
    out[2] = (g[2] - n[2] * ng) * inv_len;
}

/* =========================================================================
 * 1. Cloth 2D Neo-Hookean Stretching + Dihedral Bending Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_cloth_elasticity_grad(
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
    /* Stretching over triangles */
    for (int f = 0; f < num_faces; ++f) {
        float ar = area[f];
        if (ar <= 0.0f) continue;

        int i0 = faces[f * 3 + 0];
        int i1 = faces[f * 3 + 1];
        int i2 = faces[f * 3 + 2];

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

    /* Dihedral bending over hinges */
    for (int h = 0; h < num_hinges; ++h) {
        float w = bending_weight[h];
        if (w <= 0.0f) continue;

        int h0 = hinges[h * 4 + 0];
        int h1 = hinges[h * 4 + 1];
        int h2 = hinges[h * 4 + 2];
        int h3 = hinges[h * 4 + 3];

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
 * 2. Volumetric 3D Stable Neo-Hookean Tetrahedral Elasticity Gradient
 * ========================================================================= */
NEDO_EXPORT void nedo_tet_elasticity_grad(
    const float *x,
    int num_tets,
    const int32_t *tets,
    const float *dm_inv,
    const float *volume,
    float mu,
    float lam,
    float *grad
) {
    float shift = 1.0f + mu / (lam > 1e-8f ? lam : 1e-8f);
    for (int t = 0; t < num_tets; ++t) {
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];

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

        /* H = S * Dm^T */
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
 * 3. Neural Network Forward Pass (113K-param LearnedOptimizer, depth=1)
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
            for (int j = 0; j < N; ++j) {
                ci[j] += aik * bk[j];
            }
        }
    }
#endif
}

static inline float silu_f(float v) {
    if (v > 40.0f) return v;
    if (v < -40.0f) return 0.0f;
    return v / (1.0f + expf(-v));
}

/* Persistent scratch buffer to avoid malloc/free per iteration */
static float *g_scratch = NULL;
static size_t g_scratch_cap = 0;

static float *ensure_scratch(size_t floats_needed) {
    if (floats_needed > g_scratch_cap) {
        size_t new_cap = floats_needed + (floats_needed >> 2) + 4096;
        float *p = (float *)realloc(g_scratch, new_cap * sizeof(float));
        if (!p) return NULL;
        g_scratch = p;
        g_scratch_cap = new_cap;
    }
    return g_scratch;
}

static void add_bias_silu_rows(int N, int W, float *data, const float *bias) {
    int total = N * W;
    for (int i = 0; i < N; ++i) {
        float *row = data + (size_t)i * W;
        for (int j = 0; j < W; ++j) row[j] += bias[j];
    }
#if NEDO_USE_ACCELERATE
    /* Fast vectorized SiLU via vForce vvexpf */
    static float *neg_buf = NULL;
    static int neg_cap = 0;
    if (total > neg_cap) {
        neg_buf = (float *)realloc(neg_buf, (size_t)total * sizeof(float));
        neg_cap = total;
    }
    for (int i = 0; i < total; ++i) {
        float v = data[i];
        if (v > 40.0f) v = 40.0f;
        else if (v < -40.0f) v = -40.0f;
        neg_buf[i] = -v;
    }
    vvexpf(neg_buf, neg_buf, &total);
    for (int i = 0; i < total; ++i) {
        data[i] = data[i] / (1.0f + neg_buf[i]);
    }
#else
    for (int i = 0; i < total; ++i) data[i] = silu_f(data[i]);
#endif
}

static void add_bias_gelu_rows(int N, int W, float *data, const float *bias) {
    int total = N * W;
    for (int i = 0; i < N; ++i) {
        float *row = data + (size_t)i * W;
        for (int j = 0; j < W; ++j) row[j] += bias[j];
    }
#if NEDO_USE_ACCELERATE
    static float *t_buf = NULL;
    static int t_cap = 0;
    if (total > t_cap) {
        t_buf = (float *)realloc(t_buf, (size_t)total * sizeof(float));
        t_cap = total;
    }
    const float c = 0.7978845608028654f;
    for (int i = 0; i < total; ++i) {
        float v = data[i];
        t_buf[i] = c * (v + 0.044715f * v * v * v);
    }
    vvtanhf(t_buf, t_buf, &total);
    for (int i = 0; i < total; ++i) {
        data[i] = 0.5f * data[i] * (1.0f + t_buf[i]);
    }
#else
    for (int i = 0; i < total; ++i) data[i] = gelu_f(data[i]);
#endif
}

static void layer_norm_rows(
    int N, int W, const float *in, const float *gamma, const float *beta, float *out
) {
    const float inv_w = 1.0f / (float)W;
    for (int i = 0; i < N; ++i) {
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

NEDO_EXPORT int nedo_network_forward_d1(
    int N, int W,
    const float *grad_in,
    const float *last_grad,
    const float *last_update,
    const float *log_scale_in,
    const uint8_t *pinned,
    const int32_t *neighbors,
    const int32_t *row_ptr,
    /* Weights (pre-transposed for row-major A @ B) */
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
    /* Outputs */
    float *raw_grad_out,
    float *update_out,
    float *log_scale_out
) {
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

    /* Scratch buffers (persistent, zero per-call malloc) */
    size_t sz_feat = (size_t)N * 9;
    size_t sz_w = (size_t)N * (size_t)W;
    size_t sz_4w = (size_t)N * (size_t)(4 * W);
    float *buf = ensure_scratch(sz_feat + sz_w * 3 + sz_4w + (size_t)N * 3 + (size_t)W * 2);
    if (!buf) return -1;

    float *feat = buf;
    float *h = feat + sz_feat;
    float *tmp1 = h + sz_w;
    float *tmp2 = tmp1 + sz_w;
    float *mlp_mid = tmp2 + sz_w;
    float *dir_out = mlp_mid + sz_4w;
    float *pooled = dir_out + (size_t)N * 3;
    float *scl_mid = pooled + (size_t)W;

    /* Build 9-channel node features */
    for (int i = 0; i < N; ++i) {
        float *f = feat + (size_t)i * 9;
        int is_pin = pinned[i] ? 1 : 0;
        for (int c = 0; c < 3; ++c) {
            float rg = raw_grad_out[i * 3 + c];
            float lg = is_pin ? 0.0f : last_grad[i * 3 + c];
            float lu = is_pin ? 0.0f : last_update[i * 3 + c];
            f[c]     = 10.0f * tanhf((rg * inv_grms) * 0.1f);
            f[3 + c] = 10.0f * tanhf((lg * inv_grms) * 0.1f);
            f[6 + c] = 10.0f * tanhf((lu * inv_uscale[c]) * 0.1f);
        }
    }

    /* Input encoder: Linear(9->W) -> SiLU -> Linear(W->W) */
    sgemm_nn(N, W, 9, feat, enc_w0, tmp1);
    add_bias_silu_rows(N, W, tmp1, enc_b0);
    sgemm_nn(N, W, W, tmp1, enc_w2, h);
    for (int i = 0; i < N; ++i) {
        float *row = h + (size_t)i * W;
        for (int j = 0; j < W; ++j) row[j] += enc_b2[j];
    }

    /* Block 0: LayerNorm -> CSR Neighbor Mean -> Projection -> Residual */
    layer_norm_rows(N, W, h, b0_n1_w, b0_n1_b, tmp1);
    for (int i = 0; i < N; ++i) {
        int start = row_ptr[i];
        int end = row_ptr[i + 1];
        float inv_deg = 1.0f / (float)(end > start ? (end - start) : 1);
        float *dst = tmp2 + (size_t)i * W;
        memset(dst, 0, (size_t)W * sizeof(float));
        for (int e = start; e < end; ++e) {
            const float *src = tmp1 + (size_t)neighbors[e] * W;
            for (int j = 0; j < W; ++j) dst[j] += src[j];
        }
        for (int j = 0; j < W; ++j) dst[j] *= inv_deg;
    }
    sgemm_nn(N, W, W, tmp2, b0_proj_w, tmp1);
    for (int i = 0; i < N; ++i) {
        float *hi = h + (size_t)i * W;
        const float *pi = tmp1 + (size_t)i * W;
        for (int j = 0; j < W; ++j) hi[j] += pi[j] + b0_proj_b[j];
    }

    /* Block 0 MLP: LayerNorm -> Linear(W->4W) -> GELU -> Linear(4W->W) -> Residual */
    layer_norm_rows(N, W, h, b0_n2_w, b0_n2_b, tmp1);
    sgemm_nn(N, 4 * W, W, tmp1, b0_mlp_w0, mlp_mid);
    add_bias_gelu_rows(N, 4 * W, mlp_mid, b0_mlp_b0);
    sgemm_nn(N, W, 4 * W, mlp_mid, b0_mlp_w2, tmp1);
    for (int i = 0; i < N; ++i) {
        float *hi = h + (size_t)i * W;
        const float *mi = tmp1 + (size_t)i * W;
        for (int j = 0; j < W; ++j) hi[j] += mi[j] + b0_mlp_b2[j];
    }

    /* Output LayerNorm */
    layer_norm_rows(N, W, h, out_n_w, out_n_b, tmp1);

    /* Direction head: Linear(W->W) -> SiLU -> Linear(W->3) -> tanh */
    sgemm_nn(N, W, W, tmp1, dir_w0, tmp2);
    add_bias_silu_rows(N, W, tmp2, dir_b0);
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
    float scale_exp[3];
    for (int c = 0; c < 3; ++c) {
        float ctrl = 2.0f * tanhf((ctrl_raw[c] + scl_b2[c]) * 0.5f) - 1.0f;
        float ls = log_scale_in[c] + ctrl;
        if (ls < -20.0f) ls = -20.0f;
        log_scale_out[c] = ls;
        scale_exp[c] = expf(ls);
    }

    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < 3; ++c) {
            float d = tanhf(dir_out[i * 3 + c] + dir_b2[c]);
            update_out[i * 3 + c] = scale_exp[c] * d;
        }
    }

    return 0;
}

NEDO_EXPORT const char *nedo_backend_info(void) {
#if NEDO_USE_ACCELERATE
    return "Native C99 + Apple Accelerate BLAS";
#else
    return "Native C99";
#endif
}
