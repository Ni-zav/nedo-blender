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

int main(void) {
    test_empty_and_null();
    test_oob_indices_and_degenerate();
    test_overflow_and_oversized_triangle();
    test_multithreaded_nn_and_gemm();
    test_surface_contacts_and_network_features();
    printf("ALL ASAN/UBSAN C MEMORY SAFETY TESTS PASSED!\n");
    return 0;
}
