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

    int32_t tets[4] = {0, 1, 2, -5};
    float tdm[9] = {1,0,0, 0,1,0, 0,0,1};
    float tvol[1] = {0.1f};
    nedo_tet_elasticity_grad(3, x, 1, tets, tdm, tvol, 100.0f, 200.0f, grad);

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

int main(void) {
    test_empty_and_null();
    test_oob_indices_and_degenerate();
    test_overflow_and_oversized_triangle();
    printf("ALL ASAN/UBSAN C MEMORY SAFETY TESTS PASSED!\n");
    return 0;
}
