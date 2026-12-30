/*
 * test_native_asan.c — AddressSanitizer + UndefinedBehaviorSanitizer harness for nedo_core.c.
 * Tests: empty meshes, OOB indices, degenerate triangles, extreme coordinates,
 * oversized triangles, contact buffer overflow signaling, and multi-threaded safety.
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../nedo_sim/core/native/nedo_core.c"

static void test_empty_and_null(void) {
    float g[3] = {0};
    nedo_cloth_elasticity_grad(0, NULL, 0, NULL, NULL, NULL, 0, NULL, NULL, 10.0f, 30.0f, -1.0f, g);
    nedo_tet_elasticity_grad(0, NULL, 0, NULL, NULL, NULL, 100.0f, 200.0f, g);
    int32_t counts[4] = {0};
    nedo_detect_self_contacts(0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0.01f, 16, NULL, NULL, NULL, NULL, counts);
    assert(counts[0] == 0 && counts[1] == 0);
    int rc = nedo_network_forward_d1(
        0, 96, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    );
    assert(rc == -1);
    printf("[ASan] empty/null guards OK\n");
}

static void test_oob_indices_and_degenerate(void) {
    float x[9] = {0, 0, 0,  0, 0, 0,  1e6f, -1e6f, 1e6f}; /* degenerate + extreme */
    float grad[9] = {0};
    /* Include deliberately out-of-bounds indices (-1, 999) */
    int32_t faces[6] = {0, 1, 2,  -1, 999, 0};
    float dm_inv[8] = {1, 0, 0, 1,  1, 0, 0, 1};
    float area[2] = {0.5f, 0.5f};
    int32_t hinges[4] = {0, 1, 2, 999};
    float bw[1] = {0.01f};
    nedo_cloth_elasticity_grad(3, x, 2, faces, dm_inv, area, 1, hinges, bw, 10.0f, 30.0f, -1.0f, grad);

    nedo_cloth_elasticity_grad_ex(3, x, 2, faces, dm_inv, area, 1, hinges, bw, 10.0f, 30.0f, -1.0f,
                                  NULL, NULL, NULL, NULL, grad);

    int32_t tets[4] = {0, 1, 2, -5};
    float tdm[9] = {1,0,0, 0,1,0, 0,0,1};
    float tvol[1] = {0.1f};
    nedo_tet_elasticity_grad(3, x, 1, tets, tdm, tvol, 100.0f, 200.0f, grad);
    nedo_tet_elasticity_grad_ex(3, x, 1, tets, tdm, tvol, 100.0f, 200.0f, NULL, NULL, NULL, grad);

    /* OOB contact pairs */
    int32_t vt_v[2] = {0, 999}, vt_f[2] = {0, 50};
    int32_t ee_a[1] = {99}, ee_b[1] = {-1};
    int32_t edges[2] = {0, 1};
    nedo_cloth_contact_grad(3, 2, 1, x, x, faces, edges, 2, vt_v, vt_f, 1, ee_a, ee_b,
                            0.01f, 1000.0f, 0.5f, 0.01f, 0.003f, 1e-5f, grad);

    float out_p[9] = {0};
    nedo_dat_project(3, 2, 1, x, x, x, faces, edges, 2, vt_v, vt_f, 1, ee_a, ee_b, 0.02f, 0.85f, out_p);
    printf("[ASan] OOB indices & degenerate geometry OK\n");
}

static void test_overflow_and_oversized_triangle(void) {
    /* 1 huge triangle spanning > 64 cells + 20 vertices near it; tiny max_pairs=4 forces overflow flag */
    int N = 23;
    float *pos = (float *)calloc((size_t)N * 3, sizeof(float));
    /* Giant triangle (0,0,0)-(5,0,0)-(0,0,5) */
    pos[0] = 0.0f; pos[1] = 0.0f; pos[2] = 0.0f;
    pos[3] = 5.0f; pos[4] = 0.0f; pos[5] = 0.0f;
    pos[6] = 0.0f; pos[7] = 0.0f; pos[8] = 5.0f;
    for (int i = 3; i < N; ++i) {
        pos[i * 3 + 0] = 0.5f + 0.05f * (float)(i - 3);
        pos[i * 3 + 1] = 0.005f;
        pos[i * 3 + 2] = 0.5f;
    }
    int32_t faces[3] = {0, 1, 2};
    int32_t edges[6] = {0, 1, 1, 2, 2, 0};
    int32_t vt_v[32], vt_f[32], ee_a[32], ee_b[32], counts[4];

    /* Small buffer -> must set vt_overflow == 1 */
    nedo_detect_self_contacts(N, pos, 1, faces, 3, edges, 0, NULL, 0, NULL, 0.02f, 4, vt_v, vt_f, ee_a, ee_b, counts);
    assert(counts[0] == 4);
    assert(counts[2] == 1); /* overflow signaled! */

    /* Large buffer -> must capture all 20 vertices + 3 triangle vertices = 23 (no filter) with overflow == 0 */
    nedo_detect_self_contacts(N, pos, 1, faces, 3, edges, 0, NULL, 0, NULL, 0.02f, 32, vt_v, vt_f, ee_a, ee_b, counts);
    assert(counts[0] == 23);
    assert(counts[2] == 0);
    free(pos);
    printf("[ASan] oversized-triangle fallback & overflow signaling OK\n");
}

static void test_multithreaded_nn_and_gemm(void) {
    const int N = 2048;
    const int W = 96;
    const int depth = 2;

    float *grad_in = (float *)calloc((size_t)N * 3, sizeof(float));
    float *last_grad = (float *)calloc((size_t)N * 3, sizeof(float));
    float *last_upd = (float *)calloc((size_t)N * 3, sizeof(float));
    float log_scale_in[3] = { -9.0f, -9.0f, -9.0f };
    uint8_t *pinned = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    pinned[0] = 1;

    int32_t *row_ptr = (int32_t *)malloc((size_t)(N + 1) * sizeof(int32_t));
    int32_t *neighbors = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    for (int i = 0; i < N; ++i) {
        row_ptr[i] = i;
        neighbors[i] = i;
        grad_in[i * 3 + 0] = 0.01f * (float)(i % 17 - 8);
        grad_in[i * 3 + 1] = -0.02f * (float)(i % 13 - 6);
        grad_in[i * 3 + 2] = 0.005f * (float)(i % 11 - 5);
    }
    row_ptr[N] = N;

    float *enc_w0 = (float *)calloc((size_t)9 * W, sizeof(float));
    float *enc_b0 = (float *)calloc((size_t)W, sizeof(float));
    float *enc_w2 = (float *)calloc((size_t)W * W, sizeof(float));
    float *enc_b2 = (float *)calloc((size_t)W, sizeof(float));
    float *w_one = (float *)malloc((size_t)W * sizeof(float));
    float *w_zero = (float *)calloc((size_t)W, sizeof(float));
    float *proj_w = (float *)calloc((size_t)W * W, sizeof(float));
    float *mlp_w0 = (float *)calloc((size_t)W * 4 * W, sizeof(float));
    float *mlp_b0 = (float *)calloc((size_t)4 * W, sizeof(float));
    float *mlp_w2 = (float *)calloc((size_t)4 * W * W, sizeof(float));
    float *dir_w2 = (float *)calloc((size_t)W * 3, sizeof(float));
    float dir_b2[3] = { 0.1f, -0.05f, 0.02f };
    float *scl_w2 = (float *)calloc((size_t)W * 3, sizeof(float));
    float scl_b2[3] = { 0.0f, 0.0f, 0.0f };

    for (int j = 0; j < W; ++j) w_one[j] = 1.0f;
    for (int j = 0; j < 9; ++j) enc_w0[j * W + (j % W)] = 0.25f;
    for (int j = 0; j < W; ++j) {
        enc_w2[j * W + j] = 0.5f;
        proj_w[j * W + j] = 0.25f;
        mlp_w0[j * (4 * W) + j] = 0.1f;
        mlp_w2[j * W + j] = 0.1f;
    }
    dir_w2[0 * 3 + 0] = 0.5f;
    dir_w2[1 * 3 + 1] = -0.3f;
    dir_w2[2 * 3 + 2] = 0.4f;

    const float *bn1_w[2] = { w_one, w_one };
    const float *bn1_b[2] = { w_zero, w_zero };
    const float *bp_w[2]  = { proj_w, proj_w };
    const float *bp_b[2]  = { w_zero, w_zero };
    const float *bn2_w[2] = { w_one, w_one };
    const float *bn2_b[2] = { w_zero, w_zero };
    const float *bm0_w[2] = { mlp_w0, mlp_w0 };
    const float *bm0_b[2] = { mlp_b0, mlp_b0 };
    const float *bm2_w[2] = { mlp_w2, mlp_w2 };
    const float *bm2_b[2] = { w_zero, w_zero };

    float *raw_out = (float *)malloc((size_t)N * 3 * sizeof(float));
    float *upd_out = (float *)malloc((size_t)N * 3 * sizeof(float));
    float ls_out[3] = { 0 };

    int rc = nedo_network_forward_dn(
        N, W, depth,
        grad_in, last_grad, last_upd, log_scale_in, pinned,
        neighbors, row_ptr,
        enc_w0, enc_b0, enc_w2, enc_b2,
        bn1_w, bn1_b, bp_w, bp_b, bn2_w, bn2_b, bm0_w, bm0_b, bm2_w, bm2_b,
        w_one, w_zero,
        proj_w, w_zero, dir_w2, dir_b2,
        proj_w, w_zero, scl_w2, scl_b2,
        raw_out, upd_out, ls_out
    );
    assert(rc == 0);
    for (int i = 0; i < N * 3; ++i) {
        assert(isfinite(upd_out[i]));
    }
    for (int c = 0; c < 3; ++c) {
        assert(isfinite(ls_out[c]));
    }

#if !NEDO_USE_ACCELERATE
    /* Verify tiled multi-threaded GEMM against naive scalar reference */
    const int GM = 300, GN = 130, GK = 193;
    float *GA = (float *)malloc((size_t)GM * GK * sizeof(float));
    float *GB = (float *)malloc((size_t)GK * GN * sizeof(float));
    float *GC = (float *)malloc((size_t)GM * GN * sizeof(float));
    for (int i = 0; i < GM * GK; ++i) GA[i] = ((i % 29) - 14) * 0.03f;
    for (int i = 0; i < GK * GN; ++i) GB[i] = ((i % 23) - 11) * 0.02f;
    sgemm_nn(GM, GN, GK, GA, GB, GC);
    float max_err = 0.0f;
    for (int i = 0; i < GM; i += 17) {
        for (int j = 0; j < GN; j += 13) {
            float ref = 0.0f;
            for (int k = 0; k < GK; ++k) ref += GA[i * GK + k] * GB[k * GN + j];
            float err = fabsf(GC[i * GN + j] - ref);
            if (err > max_err) max_err = err;
        }
    }
    assert(max_err < 1e-4f);
    free(GA); free(GB); free(GC);
#endif

    free(grad_in); free(last_grad); free(last_upd); free(pinned);
    free(row_ptr); free(neighbors);
    free(enc_w0); free(enc_b0); free(enc_w2); free(enc_b2);
    free(w_one); free(w_zero); free(proj_w); free(mlp_w0); free(mlp_b0);
    free(mlp_w2); free(dir_w2); free(scl_w2);
    free(raw_out); free(upd_out);
    printf("[ASan] multi-threaded NN & GEMM (%s) OK\n", nedo_backend_info());
}

static void test_surface_contacts_and_network_features(void) {
    /* Two close triangles: face 0 (verts 0..2, edges 0..2) is deformable, face 1 (verts 3..5, edges 3..5) is collider */
    float pos[18] = {
        0.0f, 0.0f, 0.0f,   0.1f, 0.0f, 0.0f,   0.0f, 0.0f, 0.1f,
        0.0f, 0.005f, 0.0f, 0.1f, 0.005f, 0.0f, 0.0f, 0.005f, 0.1f,
    };
    int32_t faces[6] = { 0, 1, 2,  3, 4, 5 };
    int32_t edges[12] = { 0, 1,  1, 2,  2, 0,  3, 4,  4, 5,  5, 3 };
    int32_t vt_v[64], vt_f[64], ee_a[64], ee_b[64], counts[4];

    /* Cross-only (include_self = 0): only deform-vs-body pairs */
    nedo_detect_surface_contacts(
        6, pos, 2, faces, 6, edges, 0, NULL, 0, NULL,
        0.02f, 64, vt_v, vt_f, ee_a, ee_b, counts,
        3, 1, 3, 0
    );
    assert(counts[0] > 0 && counts[1] > 0 && counts[2] == 0 && counts[3] == 0);
    for (int i = 0; i < counts[0]; ++i) {
        assert((vt_v[i] < 3) != (vt_f[i] < 1));
    }
    for (int i = 0; i < counts[1]; ++i) {
        assert(ee_a[i] < 3 && ee_b[i] >= 3);
    }

    /* Include-self (include_self = 1): never emits body-vs-body pairs */
    nedo_detect_surface_contacts(
        6, pos, 2, faces, 6, edges, 0, NULL, 0, NULL,
        0.02f, 64, vt_v, vt_f, ee_a, ee_b, counts,
        3, 1, 3, 1
    );
    assert(counts[0] > 0 && counts[1] > 0 && counts[2] == 0 && counts[3] == 0);
    for (int i = 0; i < counts[0]; ++i) {
        assert(!(vt_v[i] >= 3 && vt_f[i] >= 1));
    }
    for (int i = 0; i < counts[1]; ++i) {
        assert(ee_a[i] < 3);
    }

    /* Clamped boundary splits must not OOB */
    nedo_detect_surface_contacts(
        6, pos, 2, faces, 6, edges, 0, NULL, 0, NULL,
        0.02f, 64, vt_v, vt_f, ee_a, ee_b, counts,
        -5, 99, -1, 0
    );
    assert(counts[1] == 0 && counts[2] == 0 && counts[3] == 0);

    /* Direct network_features check for GPU feature extraction path */
    float grad[9] = { 1.0f, -2.0f, 3.0f,  0.5f, 0.25f, -0.75f,  0.0f, 0.1f, -0.2f };
    float last_grad[9] = { 0 };
    float last_upd[9] = { 0 };
    float log_scale[3] = { -9.0f, -9.0f, -9.0f };
    uint8_t pinned[3] = { 1, 0, 0 };
    float raw_out[9] = { 99.0f };
    float feat[27] = { 0 };
    network_features(3, grad, last_grad, last_upd, log_scale, pinned, raw_out, feat);
    assert(raw_out[0] == 0.0f && raw_out[1] == 0.0f && raw_out[2] == 0.0f);
    for (int i = 0; i < 27; ++i) {
        assert(isfinite(feat[i]));
    }
    printf("[ASan] surface-split contacts & network_features OK\n");
}

static void test_component_scaling_nn_and_features(void) {
    /* Verify both stack (C=2) and heap (C=70 > 64) per-component paths, decoupling, and OOB rejection. */
    const int W = 96;
    float *enc_w0 = (float *)calloc((size_t)9 * W, sizeof(float));
    float *enc_b0 = (float *)calloc((size_t)W, sizeof(float));
    float *enc_w2 = (float *)calloc((size_t)W * W, sizeof(float));
    float *enc_b2 = (float *)calloc((size_t)W, sizeof(float));
    float *w_one = (float *)malloc((size_t)W * sizeof(float));
    float *w_zero = (float *)calloc((size_t)W, sizeof(float));
    float *proj_w = (float *)calloc((size_t)W * W, sizeof(float));
    float *mlp_w0 = (float *)calloc((size_t)W * 4 * W, sizeof(float));
    float *mlp_b0 = (float *)calloc((size_t)4 * W, sizeof(float));
    float *mlp_w2 = (float *)calloc((size_t)4 * W * W, sizeof(float));
    float *dir_w2 = (float *)calloc((size_t)W * 3, sizeof(float));
    float dir_b2[3] = { 0.05f, -0.02f, 0.03f };
    float *scl_w2 = (float *)calloc((size_t)W * 3, sizeof(float));
    float scl_b2[3] = { 0.01f, -0.01f, 0.02f };
    for (int j = 0; j < W; ++j) {
        w_one[j] = 1.0f;
        enc_w2[j * W + j] = 0.5f;
        proj_w[j * W + j] = 0.25f;
        mlp_w0[j * (4 * W) + j] = 0.1f;
        mlp_w2[j * W + j] = 0.1f;
    }
    for (int j = 0; j < 9; ++j) enc_w0[j * W + j] = 0.25f;
    dir_w2[0 * 3 + 0] = 0.4f; dir_w2[1 * 3 + 1] = -0.3f; dir_w2[2 * 3 + 2] = 0.2f;
    scl_w2[0 * 3 + 0] = 0.2f; scl_w2[1 * 3 + 1] = 0.2f; scl_w2[2 * 3 + 2] = 0.2f;

    const float *bn1_w[1] = { w_one };
    const float *bn1_b[1] = { w_zero };
    const float *bp_w[1] = { proj_w };
    const float *bp_b[1] = { w_zero };
    const float *bn2_w[1] = { w_one };
    const float *bn2_b[1] = { w_zero };
    const float *bm0_w[1] = { mlp_w0 };
    const float *bm0_b[1] = { mlp_b0 };
    const float *bm2_w[1] = { mlp_w2 };
    const float *bm2_b[1] = { w_zero };

    /* 1. Two disconnected components: perturbing comp 0 must not alter comp 1 */
    const int N2 = 16;
    float g_a[16 * 3], g_b[16 * 3], zeros2[16 * 3] = {0};
    float ls_in2[2 * 3] = { -9.0f, -9.0f, -9.0f,  -8.5f, -8.5f, -8.5f };
    uint8_t pin2[16] = {0};
    pin2[0] = 1;
    int32_t comp2[16], rp2[17], nb2[16];
    for (int i = 0; i < N2; ++i) {
        comp2[i] = i < 8 ? 0 : 1;
        rp2[i] = i;
        nb2[i] = i;
        g_a[i * 3 + 0] = g_b[i * 3 + 0] = 0.1f * (float)(i + 1);
        g_a[i * 3 + 1] = g_b[i * 3 + 1] = -0.2f * (float)(i + 1);
        g_a[i * 3 + 2] = g_b[i * 3 + 2] = 0.05f * (float)(i + 1);
    }
    rp2[N2] = N2;
    /* Huge perturbation on component 0 only */
    for (int i = 1; i < 8; ++i) {
        g_b[i * 3 + 0] *= 1e4f;
        g_b[i * 3 + 1] *= -5e3f;
    }
    float raw_a[16 * 3], upd_a[16 * 3], ls_a[6];
    float raw_b[16 * 3], upd_b[16 * 3], ls_b[6];
    assert(nedo_network_forward_comp(
        N2, W, 1, g_a, zeros2, zeros2, ls_in2, pin2, nb2, rp2,
        enc_w0, enc_b0, enc_w2, enc_b2, bn1_w, bn1_b, bp_w, bp_b, bn2_w, bn2_b, bm0_w, bm0_b, bm2_w, bm2_b,
        w_one, w_zero, proj_w, w_zero, dir_w2, dir_b2, proj_w, w_zero, scl_w2, scl_b2,
        raw_a, upd_a, ls_a, 2, comp2
    ) == 0);
    assert(nedo_network_forward_comp(
        N2, W, 1, g_b, zeros2, zeros2, ls_in2, pin2, nb2, rp2,
        enc_w0, enc_b0, enc_w2, enc_b2, bn1_w, bn1_b, bp_w, bp_b, bn2_w, bn2_b, bm0_w, bm0_b, bm2_w, bm2_b,
        w_one, w_zero, proj_w, w_zero, dir_w2, dir_b2, proj_w, w_zero, scl_w2, scl_b2,
        raw_b, upd_b, ls_b, 2, comp2
    ) == 0);
    for (int i = 8; i < N2; ++i) {
        for (int k = 0; k < 3; ++k) {
            assert(fabsf(upd_a[i * 3 + k] - upd_b[i * 3 + k]) < 1e-6f);
        }
    }
    for (int k = 0; k < 3; ++k) {
        assert(fabsf(ls_a[3 + k] - ls_b[3 + k]) < 1e-6f);
    }

    /* 2. OOB component_ids rejected cleanly */
    comp2[5] = 2;
    assert(nedo_network_forward_comp(
        N2, W, 1, g_a, zeros2, zeros2, ls_in2, pin2, nb2, rp2,
        enc_w0, enc_b0, enc_w2, enc_b2, bn1_w, bn1_b, bp_w, bp_b, bn2_w, bn2_b, bm0_w, bm0_b, bm2_w, bm2_b,
        w_one, w_zero, proj_w, w_zero, dir_w2, dir_b2, proj_w, w_zero, scl_w2, scl_b2,
        raw_a, upd_a, ls_a, 2, comp2
    ) == -1);
    float feat_bad[16 * 9];
    comp2[5] = -1;
    assert(network_features_comp(N2, 2, comp2, g_a, zeros2, zeros2, ls_in2, pin2, raw_a, feat_bad) == -1);

    /* 3. Heap path (> 64 components): C = 70, N = 140 */
    const int C70 = 70, N70 = 140;
    float *g70 = (float *)calloc((size_t)N70 * 3, sizeof(float));
    float *z70 = (float *)calloc((size_t)N70 * 3, sizeof(float));
    float *ls_in70 = (float *)malloc((size_t)C70 * 3 * sizeof(float));
    float *raw70 = (float *)malloc((size_t)N70 * 3 * sizeof(float));
    float *upd70 = (float *)malloc((size_t)N70 * 3 * sizeof(float));
    float *ls_out70 = (float *)malloc((size_t)C70 * 3 * sizeof(float));
    uint8_t *pin70 = (uint8_t *)calloc((size_t)N70, sizeof(uint8_t));
    int32_t *comp70 = (int32_t *)malloc((size_t)N70 * sizeof(int32_t));
    int32_t *rp70 = (int32_t *)malloc((size_t)(N70 + 1) * sizeof(int32_t));
    int32_t *nb70 = (int32_t *)malloc((size_t)N70 * sizeof(int32_t));
    for (int c = 0; c < C70 * 3; ++c) ls_in70[c] = -9.0f;
    for (int i = 0; i < N70; ++i) {
        comp70[i] = i / 2;
        rp70[i] = i;
        nb70[i] = i;
        g70[i * 3 + 0] = 0.05f * (float)(i % 9 + 1);
        g70[i * 3 + 1] = -0.03f * (float)(i % 7 + 1);
        g70[i * 3 + 2] = 0.02f * (float)(i % 5 + 1);
    }
    rp70[N70] = N70;
    assert(nedo_network_forward_comp(
        N70, W, 1, g70, z70, z70, ls_in70, pin70, nb70, rp70,
        enc_w0, enc_b0, enc_w2, enc_b2, bn1_w, bn1_b, bp_w, bp_b, bn2_w, bn2_b, bm0_w, bm0_b, bm2_w, bm2_b,
        w_one, w_zero, proj_w, w_zero, dir_w2, dir_b2, proj_w, w_zero, scl_w2, scl_b2,
        raw70, upd70, ls_out70, C70, comp70
    ) == 0);
    for (int i = 0; i < N70 * 3; ++i) assert(isfinite(upd70[i]));
    for (int i = 0; i < C70 * 3; ++i) assert(isfinite(ls_out70[i]));

    free(g70); free(z70); free(ls_in70); free(raw70); free(upd70); free(ls_out70);
    free(pin70); free(comp70); free(rp70); free(nb70);
    free(enc_w0); free(enc_b0); free(enc_w2); free(enc_b2);
    free(w_one); free(w_zero); free(proj_w); free(mlp_w0); free(mlp_b0);
    free(mlp_w2); free(dir_w2); free(scl_w2);
    printf("[ASan] per-component NN & features (C=2, C=70, OOB guards) OK\n");
}

static void test_bloom_filter_buckets_and_collider_bvh(void) {
    /* 1. NedoFilterTable parity vs binary_search_i64 (small, >128 Bloom, unsorted fallback) */
    NedoFilterTable ft;
    memset(&ft, 0, sizeof(ft));
    const int n_rows = 32, n_cols = 40;
    int64_t keys[256];
    int n_keys = 0;
    for (int r = 0; r < n_rows; ++r) {
        for (int c = (r * 3) % 7; c < n_cols && n_keys < 256; c += 5) {
            keys[n_keys++] = (int64_t)r * (int64_t)n_cols + (int64_t)c;
        }
    }
    assert(n_keys > 128);
    assert(ensure_filter_table(&ft, keys, n_keys, n_rows, n_cols) == 1);
    /* Second call exercises cache hit; in-place edit between sampled indices must invalidate */
    assert(ensure_filter_table(&ft, keys, n_keys, n_rows, n_cols) == 1);
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < n_cols; ++c) {
            int64_t k = (int64_t)r * (int64_t)n_cols + (int64_t)c;
            assert(filter_table_contains(&ft, r, c) == binary_search_i64(keys, n_keys, k));
        }
    }
    int64_t old_k1 = keys[1];
    keys[1] = old_k1 + 1;
    assert(ensure_filter_table(&ft, keys, n_keys, n_rows, n_cols) == 1);
    assert(filter_table_contains(&ft, (int)(old_k1 / n_cols), (int)(old_k1 % n_cols)) == 0);
    assert(filter_table_contains(&ft, (int)((old_k1 + 1) / n_cols), (int)((old_k1 + 1) % n_cols)) == 1);
    keys[1] = old_k1;
    /* Out-of-range row/col queries are safe */
    assert(filter_table_contains(&ft, -1, 0) == 0);
    assert(filter_table_contains(&ft, n_rows, 0) == 0);
    assert(filter_table_contains(&ft, 0, -1) == 0);
    /* Unsorted input safely declines table build */
    int64_t unsorted[4] = { 10, 5, 20, 30 };
    assert(ensure_filter_table(&ft, unsorted, 4, n_rows, n_cols) == 0);
    filter_table_free(&ft);

    /* 2. Bucketed detect + contact grad + DAT exact parity vs unbucketed full scan */
    const int side = 8;
    const int nv_layer = side * side;
    const int nv = nv_layer * 2;
    const int nf_layer = (side - 1) * (side - 1) * 2;
    const int nf = nf_layer * 2;
    float *ref = (float *)malloc((size_t)nv * 3u * sizeof(float));
    float *cur = (float *)malloc((size_t)nv * 3u * sizeof(float));
    float *prop = (float *)malloc((size_t)nv * 3u * sizeof(float));
    int32_t *faces = (int32_t *)malloc((size_t)nf * 3u * sizeof(int32_t));
    int32_t *edges = (int32_t *)malloc((size_t)(nf * 3) * 2u * sizeof(int32_t));
    assert(ref && cur && prop && faces && edges);

    for (int layer = 0; layer < 2; ++layer) {
        for (int r = 0; r < side; ++r) {
            for (int c = 0; c < side; ++c) {
                int i = layer * nv_layer + r * side + c;
                ref[i * 3 + 0] = (float)c * 0.02f;
                ref[i * 3 + 1] = layer == 0 ? 0.0f : (0.0025f + 0.001f * (float)(r % 3));
                ref[i * 3 + 2] = (float)r * 0.02f;
                cur[i * 3 + 0] = ref[i * 3 + 0] + (layer == 0 ? 0.0004f : -0.0003f);
                cur[i * 3 + 1] = ref[i * 3 + 1] + (layer == 0 ? 0.0005f : -0.0006f);
                cur[i * 3 + 2] = ref[i * 3 + 2];
                prop[i * 3 + 0] = cur[i * 3 + 0];
                prop[i * 3 + 1] = cur[i * 3 + 1] + (layer == 0 ? 0.0012f : -0.0012f);
                prop[i * 3 + 2] = cur[i * 3 + 2];
            }
        }
        int fi = layer * nf_layer;
        for (int r = 0; r < side - 1; ++r) {
            for (int c = 0; c < side - 1; ++c) {
                int a = layer * nv_layer + r * side + c;
                int b = a + 1, c0 = a + side, d = c0 + 1;
                faces[fi * 3 + 0] = a; faces[fi * 3 + 1] = c0; faces[fi * 3 + 2] = b; fi++;
                faces[fi * 3 + 0] = b; faces[fi * 3 + 1] = c0; faces[fi * 3 + 2] = d; fi++;
            }
        }
    }
    int ne = 0;
    for (int f = 0; f < nf; ++f) {
        int v0 = faces[f * 3 + 0], v1 = faces[f * 3 + 1], v2 = faces[f * 3 + 2];
        edges[ne * 2 + 0] = v0 < v1 ? v0 : v1; edges[ne * 2 + 1] = v0 < v1 ? v1 : v0; ne++;
        edges[ne * 2 + 0] = v1 < v2 ? v1 : v2; edges[ne * 2 + 1] = v1 < v2 ? v2 : v1; ne++;
        edges[ne * 2 + 0] = v2 < v0 ? v2 : v0; edges[ne * 2 + 1] = v2 < v0 ? v0 : v2; ne++;
    }

    const int cap = 65536;
    int32_t *vt_v = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *vt_f = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *ee_a = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *ee_b = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t counts[4] = {0}, bends[32] = {0};
    assert(vt_v && vt_f && ee_a && ee_b);

    const float qrad = 0.025f;
    nedo_detect_surface_contacts_bucketed(
        nv, ref, nf, faces, ne, edges, 0, NULL, 0, NULL,
        qrad, cap, vt_v, vt_f, ee_a, ee_b, counts, bends,
        nv, nf, ne, 1
    );
    assert(counts[0] > 64 && counts[1] > 64 && counts[2] == 0 && counts[3] == 0);
    for (int k = 1; k < 16; ++k) {
        assert(bends[k] >= bends[k - 1] && bends[k] <= counts[0]);
        assert(bends[16 + k] >= bends[16 + k - 1] && bends[16 + k] <= counts[1]);
    }

    float *g_bkt = (float *)calloc((size_t)nv * 3u, sizeof(float));
    float *g_full = (float *)calloc((size_t)nv * 3u, sizeof(float));
    nedo_cloth_contact_grad_bucketed(
        nv, nf, ne, cur, ref, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        0.004f, 1000.0f, 0.4f, 0.01f, 1.0f / 120.0f, 1e-5f,
        ref, bends, qrad, g_bkt
    );
    nedo_cloth_contact_grad(
        nv, nf, ne, cur, ref, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        0.004f, 1000.0f, 0.4f, 0.01f, 1.0f / 120.0f, 1e-5f, g_full
    );
    for (int i = 0; i < nv * 3; ++i) {
        float tol = 1e-5f * (1.0f + fabsf(g_full[i]));
        assert(isfinite(g_bkt[i]) && fabsf(g_bkt[i] - g_full[i]) <= tol);
    }

    float *out_bkt = (float *)malloc((size_t)nv * 3u * sizeof(float));
    float *out_full = (float *)malloc((size_t)nv * 3u * sizeof(float));
    int r_bkt = nedo_dat_project_bucketed(
        nv, nf, ne, ref, prop, cur, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        qrad, 0.85f, bends, qrad, out_bkt
    );
    int r_full = nedo_dat_project(
        nv, nf, ne, ref, prop, cur, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        qrad, 0.85f, out_full
    );
    assert(r_bkt == r_full);
    for (int i = 0; i < nv * 3; ++i) {
        assert(isfinite(out_bkt[i]) && fabsf(out_bkt[i] - out_full[i]) < 1e-6f);
    }

    /* Zero-motion DAT early exit parity */
    int rz_bkt = nedo_dat_project_bucketed(
        nv, nf, ne, ref, cur, cur, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        qrad, 0.85f, bends, qrad, out_bkt
    );
    int rz_full = nedo_dat_project(
        nv, nf, ne, ref, cur, cur, faces, edges,
        counts[0], vt_v, vt_f, counts[1], ee_a, ee_b,
        qrad, 0.85f, out_full
    );
    assert(rz_bkt == rz_full);
    for (int i = 0; i < nv * 3; ++i) {
        assert(fabsf(out_bkt[i] - out_full[i]) < 1e-7f);
    }

    free(ref); free(cur); free(prop); free(faces); free(edges);
    free(vt_v); free(vt_f); free(ee_a); free(ee_b);
    free(g_bkt); free(g_full); free(out_bkt); free(out_full);

    /* 3. NedoColliderBvh: empty, OOB/degenerate, unit cube pseudonormals, animated refit */
    NedoColliderBvh *empty_bvh = nedo_collider_bvh_create(0, NULL, 0, NULL);
    assert(empty_bvh != NULL);
    assert(nedo_collider_bvh_refit(empty_bvh, NULL) == 0);
    float q0[3] = { 0.0f, 0.0f, 0.0f }, op0[3], on0[3], od0;
    int32_t of0 = 99;
    nedo_collider_bvh_query(empty_bvh, 1, q0, 1.0f, op0, on0, &of0, &od0);
    assert(of0 == -1 && op0[1] < -1e5f);
    nedo_collider_bvh_destroy(empty_bvh);

    /* Unit cube [0,1]^3 with outward CCW triangles + 1 extra degenerate tri + 1 OOB tri */
    float cube_v[8 * 3] = {
        0,0,0, 1,0,0, 1,1,0, 0,1,0,
        0,0,1, 1,0,1, 1,1,1, 0,1,1
    };
    int32_t cube_t[14 * 3] = {
        0,2,1, 0,3,2, /* -Z */
        4,5,6, 4,6,7, /* +Z */
        0,1,5, 0,5,4, /* -Y */
        2,3,7, 2,7,6, /* +Y */
        0,4,7, 0,7,3, /* -X */
        1,2,6, 1,6,5, /* +X */
        0,0,1,        /* degenerate zero-area tri */
        0,1,99        /* OOB vertex index */
    };
    NedoColliderBvh *cbvh = nedo_collider_bvh_create(8, cube_v, 14, cube_t);
    assert(cbvh != NULL);

    float qpts[5 * 3] = {
        1.10f, 0.50f, 0.50f,  /* outside +X face */
        0.95f, 0.50f, 0.50f,  /* inside near +X face */
        1.05f, 1.05f, 0.50f,  /* outside +X/+Y edge */
        1.05f, 1.05f, 1.05f,  /* outside (1,1,1) corner */
        5.00f, 5.00f, 5.00f   /* out of reach */
    };
    float out_p[5 * 3], out_n[5 * 3], out_d[5];
    int32_t out_f[5];
    nedo_collider_bvh_query(cbvh, 5, qpts, 0.25f, out_p, out_n, out_f, out_d);
    /* 0: outside +X face */
    assert(out_f[0] >= 0 && fabsf(out_p[0] - 1.0f) < 1e-5f && fabsf(out_n[0] - 1.0f) < 1e-5f);
    /* 1: inside near +X face -> outward +X normal */
    assert(out_f[1] >= 0 && fabsf(out_p[3] - 1.0f) < 1e-5f && fabsf(out_n[3] - 1.0f) < 1e-5f);
    /* 2: outside +X/+Y edge -> (1, 1, 0)/sqrt(2) */
    assert(out_f[2] >= 0 && fabsf(out_n[6] - 0.70710678f) < 1e-4f && fabsf(out_n[7] - 0.70710678f) < 1e-4f);
    /* 3: outside (1,1,1) corner -> (1, 1, 1)/sqrt(3) */
    assert(out_f[3] >= 0 && fabsf(out_n[9] - 0.57735027f) < 1e-4f && fabsf(out_n[10] - 0.57735027f) < 1e-4f && fabsf(out_n[11] - 0.57735027f) < 1e-4f);
    /* 4: miss */
    assert(out_f[4] == -1 && out_p[4 * 3 + 1] < -1e5f);

    /* Animated refit: translate cube by +0.5 along X */
    float moved_v[8 * 3];
    for (int i = 0; i < 8; ++i) {
        moved_v[i * 3 + 0] = cube_v[i * 3 + 0] + 0.5f;
        moved_v[i * 3 + 1] = cube_v[i * 3 + 1];
        moved_v[i * 3 + 2] = cube_v[i * 3 + 2];
    }
    assert(nedo_collider_bvh_refit(cbvh, moved_v) == 0);
    float q_moved[3] = { 1.60f, 0.50f, 0.50f };
    nedo_collider_bvh_query(cbvh, 1, q_moved, 0.25f, op0, on0, &of0, &od0);
    assert(of0 >= 0 && fabsf(op0[0] - 1.5f) < 1e-5f && fabsf(on0[0] - 1.0f) < 1e-5f && fabsf(od0 - 0.1f) < 1e-5f);
    nedo_collider_bvh_destroy(cbvh);

    /* 4. Thin triangle precision in tri_closest_voronoi, bucketed DAT, and collider BVH */
    float thin_v[3 * 3] = { 0.0f, 0.0f, 0.0f,  0.01f, 0.0f, 0.0f,  0.005f, 0.0f, 0.00005f };
    int32_t thin_t[3] = { 0, 1, 2 };
    NedoColliderBvh *tbvh = nedo_collider_bvh_create(3, thin_v, 1, thin_t);
    assert(tbvh != NULL);
    float tq[3] = { 0.005f, 0.00001f, 0.000025f };
    nedo_collider_bvh_query(tbvh, 1, tq, 0.012f, op0, on0, &of0, &od0);
    assert(of0 == 0 && fabsf(od0 - 0.00001f) < 1e-6f);
    nedo_collider_bvh_destroy(tbvh);
    printf("[ASan] Bloom filter, 16-bucket contacts & refittable collider BVH OK\n");
}

int main(void) {
    test_empty_and_null();
    test_oob_indices_and_degenerate();
    test_overflow_and_oversized_triangle();
    test_multithreaded_nn_and_gemm();
    test_surface_contacts_and_network_features();
    test_component_scaling_nn_and_features();
    test_bloom_filter_buckets_and_collider_bvh();
    printf("ALL ASAN/UBSAN C MEMORY SAFETY TESTS PASSED!\n");
    return 0;
}
