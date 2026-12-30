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

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#ifndef NEDO_FORCE_PORTABLE_BACKEND
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#define NEDO_USE_ACCELERATE 1
#define NEDO_USE_GCD 1
#else
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#endif
#include <pthread.h>
#include <unistd.h>
#define NEDO_USE_PTHREAD 1
#define NEDO_USE_WIN32_TP 0
#elif defined(_WIN32)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#define NEDO_USE_PTHREAD 0
#define NEDO_USE_WIN32_TP 1
#elif defined(__linux__) || defined(__unix__)
#include <pthread.h>
#include <unistd.h>
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#define NEDO_USE_PTHREAD 1
#define NEDO_USE_WIN32_TP 0
#else
#define NEDO_USE_ACCELERATE 0
#define NEDO_USE_GCD 0
#define NEDO_USE_PTHREAD 0
#define NEDO_USE_WIN32_TP 0
#endif

#if !NEDO_USE_ACCELERATE && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#define NEDO_ARCH_X64 1
#else
#define NEDO_ARCH_X64 0
#endif

static inline int valid_idx(int32_t idx, int limit) {
    return idx >= 0 && idx < limit;
}

#if defined(_WIN32)
#define NEDO_EXPORT __declspec(dllexport)
#else
#define NEDO_EXPORT __attribute__((visibility("default")))
#endif

#if defined(_MSC_VER)
#define NEDO_RESTRICT __restrict
#else
#define NEDO_RESTRICT restrict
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

static inline double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline void normal_deriv(const float n[3], float inv_len, const float g[3], float out[3]) {
    float ng = dot3(n, g);
    out[0] = (g[0] - n[0] * ng) * inv_len;
    out[1] = (g[1] - n[1] * ng) * inv_len;
    out[2] = (g[2] - n[2] * ng) * inv_len;
}

/* =========================================================================
 * 0. Cross-Platform Threading Pool, Chunk Dispatch & Reduction Scratch
 * ========================================================================= */
#define NEDO_MAX_WORKERS 32
#define NEDO_GRAD_MAX_CHUNKS 16

typedef void (*nedo_range_fn)(int start, int end, void *ctx);
typedef void (*nedo_chunk_fn)(int chunk_id, int start, int end, void *ctx);

#if NEDO_USE_PTHREAD
typedef pthread_mutex_t NedoLock;
#define NEDO_LOCK_INIT PTHREAD_MUTEX_INITIALIZER
#define NEDO_LOCK(l) pthread_mutex_lock(&(l))
#define NEDO_UNLOCK(l) pthread_mutex_unlock(&(l))
#elif NEDO_USE_WIN32_TP
typedef SRWLOCK NedoLock;
#define NEDO_LOCK_INIT SRWLOCK_INIT
#define NEDO_LOCK(l) AcquireSRWLockExclusive(&(l))
#define NEDO_UNLOCK(l) ReleaseSRWLockExclusive(&(l))
#else
typedef int NedoLock;
#define NEDO_LOCK_INIT 0
#define NEDO_LOCK(l) ((void)(l))
#define NEDO_UNLOCK(l) ((void)(l))
#endif

static int nedo_detect_worker_count(void) {
    int n = 1;
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    n = (int)si.dwNumberOfProcessors;
#elif defined(__APPLE__) || defined(__linux__) || defined(__unix__)
    long res = sysconf(_SC_NPROCESSORS_ONLN);
    if (res > 0) n = (int)res;
#endif
    if (n < 1) n = 1;
    if (n > NEDO_MAX_WORKERS) n = NEDO_MAX_WORKERS;
    return n;
}

#if NEDO_USE_GCD

static void nedo_parallel_for(int n_total, int min_par, nedo_range_fn fn, void *ctx) {
    if (n_total <= 0) return;
    if (n_total >= min_par) {
        int chunks = nedo_detect_worker_count();
        if (chunks > n_total) chunks = n_total;
        if (chunks <= 1) {
            fn(0, n_total, ctx);
            return;
        }
        dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            int s = (int)(((int64_t)n_total * (int64_t)c) / chunks);
            int e = (int)(((int64_t)n_total * (int64_t)(c + 1)) / chunks);
            if (s < e) fn(s, e, ctx);
        });
    } else {
        fn(0, n_total, ctx);
    }
}

static int nedo_parallel_chunks(int n_total, int min_par, int max_chunks, nedo_chunk_fn fn, void *ctx) {
    if (n_total <= 0) return 0;
    int chunks = nedo_detect_worker_count();
    if (max_chunks > 0 && chunks > max_chunks) chunks = max_chunks;
    if (chunks > n_total) chunks = n_total;
    if (n_total < min_par || chunks <= 1) {
        fn(0, 0, n_total, ctx);
        return 1;
    }
    dispatch_apply((size_t)chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        int s = (int)(((int64_t)n_total * (int64_t)c) / chunks);
        int e = (int)(((int64_t)n_total * (int64_t)(c + 1)) / chunks);
        if (s < e) fn((int)c, s, e, ctx);
    });
    return chunks;
}

#elif NEDO_USE_WIN32_TP

typedef struct {
    nedo_range_fn fn;
    nedo_chunk_fn cfn;
    void *ctx;
    int chunk_id;
    int start;
    int end;
} NedoWinTask;

static SRWLOCK g_win_tp_init_lock = SRWLOCK_INIT;
static PTP_WORK g_win_works[NEDO_MAX_WORKERS];
static NedoWinTask g_win_tasks[NEDO_MAX_WORKERS];
static int g_win_tp_workers = 0;
static int g_win_tp_initialized = 0;
static volatile LONG g_win_tp_busy = 0;

static VOID CALLBACK nedo_win_tp_cb(PTP_CALLBACK_INSTANCE inst, PVOID param, PTP_WORK work) {
    (void)inst;
    (void)work;
    NedoWinTask *t = (NedoWinTask *)param;
    if (t->start < t->end) {
        if (t->cfn) t->cfn(t->chunk_id, t->start, t->end, t->ctx);
        else if (t->fn) t->fn(t->start, t->end, t->ctx);
    }
}

static void nedo_win_tp_ensure_init(void) {
    if (g_win_tp_initialized) return;
    AcquireSRWLockExclusive(&g_win_tp_init_lock);
    if (!g_win_tp_initialized) {
        int n = nedo_detect_worker_count();
        int created = 0;
        for (int i = 0; i < n - 1; ++i) {
            g_win_works[i] = CreateThreadpoolWork(nedo_win_tp_cb, &g_win_tasks[i], NULL);
            if (g_win_works[i]) {
                created++;
            } else {
                break;
            }
        }
        g_win_tp_workers = created + 1;
        g_win_tp_initialized = 1;
    }
    ReleaseSRWLockExclusive(&g_win_tp_init_lock);
}

static void nedo_parallel_for(int n_total, int min_par, nedo_range_fn fn, void *ctx) {
    if (n_total <= 0) return;
    if (n_total < min_par) {
        fn(0, n_total, ctx);
        return;
    }
    if (InterlockedCompareExchange(&g_win_tp_busy, 1, 0) != 0) {
        fn(0, n_total, ctx);
        return;
    }
    nedo_win_tp_ensure_init();
    int chunks = g_win_tp_workers;
    if (chunks > n_total) chunks = n_total;
    if (chunks <= 1) {
        InterlockedExchange(&g_win_tp_busy, 0);
        fn(0, n_total, ctx);
        return;
    }
    int spawned = 0;
    for (int c = 1; c < chunks; ++c) {
        int s = (int)(((int64_t)n_total * (int64_t)c) / chunks);
        int e = (int)(((int64_t)n_total * (int64_t)(c + 1)) / chunks);
        if (s >= e) continue;
        g_win_tasks[spawned].fn = fn;
        g_win_tasks[spawned].cfn = NULL;
        g_win_tasks[spawned].ctx = ctx;
        g_win_tasks[spawned].chunk_id = c;
        g_win_tasks[spawned].start = s;
        g_win_tasks[spawned].end = e;
        SubmitThreadpoolWork(g_win_works[spawned]);
        spawned++;
    }
    int e0 = (int)((int64_t)n_total / chunks);
    if (0 < e0) fn(0, e0, ctx);
    for (int c = 0; c < spawned; ++c) {
        WaitForThreadpoolWorkCallbacks(g_win_works[c], FALSE);
    }
    InterlockedExchange(&g_win_tp_busy, 0);
}

static int nedo_parallel_chunks(int n_total, int min_par, int max_chunks, nedo_chunk_fn fn, void *ctx) {
    if (n_total <= 0) return 0;
    if (n_total < min_par) {
        fn(0, 0, n_total, ctx);
        return 1;
    }
    if (InterlockedCompareExchange(&g_win_tp_busy, 1, 0) != 0) {
        fn(0, 0, n_total, ctx);
        return 1;
    }
    nedo_win_tp_ensure_init();
    int chunks = g_win_tp_workers;
    if (max_chunks > 0 && chunks > max_chunks) chunks = max_chunks;
    if (chunks > n_total) chunks = n_total;
    if (chunks <= 1) {
        InterlockedExchange(&g_win_tp_busy, 0);
        fn(0, 0, n_total, ctx);
        return 1;
    }
    int spawned = 0;
    for (int c = 1; c < chunks; ++c) {
        int s = (int)(((int64_t)n_total * (int64_t)c) / chunks);
        int e = (int)(((int64_t)n_total * (int64_t)(c + 1)) / chunks);
        if (s >= e) continue;
        g_win_tasks[spawned].fn = NULL;
        g_win_tasks[spawned].cfn = fn;
        g_win_tasks[spawned].ctx = ctx;
        g_win_tasks[spawned].chunk_id = c;
        g_win_tasks[spawned].start = s;
        g_win_tasks[spawned].end = e;
        SubmitThreadpoolWork(g_win_works[spawned]);
        spawned++;
    }
    int e0 = (int)((int64_t)n_total / chunks);
    if (0 < e0) fn(0, 0, e0, ctx);
    for (int c = 0; c < spawned; ++c) {
        WaitForThreadpoolWorkCallbacks(g_win_works[c], FALSE);
    }
    InterlockedExchange(&g_win_tp_busy, 0);
    return chunks;
}

#elif NEDO_USE_PTHREAD

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t threads[NEDO_MAX_WORKERS - 1];
    int initialized;
    int active;
    int shutdown;
    uint64_t epoch;
    int n_total;
    int active_chunks;
    int remaining;
    nedo_range_fn fn;
    nedo_chunk_fn cfn;
    void *ctx;
} NedoThreadPool;

static NedoThreadPool g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .initialized = 0,
    .active = 0,
    .shutdown = 0,
    .epoch = 0,
};

static void *nedo_pool_worker(void *arg) {
    int worker_id = (int)(intptr_t)arg; /* 1 .. NEDO_MAX_WORKERS - 1 */
    uint64_t seen_epoch = 0;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.epoch == seen_epoch) {
            pthread_cond_wait(&g_pool.cv_work, &g_pool.mu);
        }
        if (g_pool.shutdown) break;
        seen_epoch = g_pool.epoch;
        int n_total = g_pool.n_total;
        int chunks = g_pool.active_chunks;
        nedo_range_fn fn = g_pool.fn;
        nedo_chunk_fn cfn = g_pool.cfn;
        void *ctx = g_pool.ctx;
        pthread_mutex_unlock(&g_pool.mu);

        if (worker_id < chunks) {
            int s = (int)(((int64_t)n_total * (int64_t)worker_id) / chunks);
            int e = (int)(((int64_t)n_total * (int64_t)(worker_id + 1)) / chunks);
            if (s < e) {
                if (cfn) cfn(worker_id, s, e, ctx);
                else if (fn) fn(s, e, ctx);
            }
        }

        pthread_mutex_lock(&g_pool.mu);
        g_pool.remaining--;
        if (g_pool.remaining == 0) {
            pthread_cond_signal(&g_pool.cv_done);
        }
    }
    pthread_mutex_unlock(&g_pool.mu);
    return NULL;
}

static void nedo_pool_init_locked(void) {
    if (g_pool.initialized) return;
    g_pool.initialized = 1;
    g_pool.shutdown = 0;
    int target = nedo_detect_worker_count() - 1;
    if (target > NEDO_MAX_WORKERS - 1) target = NEDO_MAX_WORKERS - 1;
    int created = 0;
    for (int i = 0; i < target; ++i) {
        if (pthread_create(&g_pool.threads[i], NULL, nedo_pool_worker, (void *)(intptr_t)(i + 1)) == 0) {
            created++;
        } else {
            break;
        }
    }
    g_pool.active = created;
}

__attribute__((destructor))
static void nedo_pool_destroy(void) {
    pthread_mutex_lock(&g_pool.mu);
    if (!g_pool.initialized || g_pool.active == 0) {
        g_pool.initialized = 0;
        pthread_mutex_unlock(&g_pool.mu);
        return;
    }
    g_pool.shutdown = 1;
    pthread_cond_broadcast(&g_pool.cv_work);
    int n = g_pool.active;
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 0; i < n; ++i) {
        pthread_join(g_pool.threads[i], NULL);
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.active = 0;
    g_pool.initialized = 0;
    pthread_mutex_unlock(&g_pool.mu);
}

static void nedo_parallel_for(int n_total, int min_par, nedo_range_fn fn, void *ctx) {
    if (n_total <= 0) return;
    if (n_total < min_par) {
        fn(0, n_total, ctx);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    nedo_pool_init_locked();
    if (g_pool.active <= 0 || g_pool.remaining > 0) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(0, n_total, ctx);
        return;
    }
    int chunks = g_pool.active + 1;
    if (chunks > n_total) chunks = n_total;
    g_pool.n_total = n_total;
    g_pool.active_chunks = chunks;
    g_pool.fn = fn;
    g_pool.cfn = NULL;
    g_pool.ctx = ctx;
    g_pool.remaining = g_pool.active;
    g_pool.epoch++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    int e0 = (int)((int64_t)n_total / chunks);
    if (0 < e0) fn(0, e0, ctx);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.remaining > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
}

static int nedo_parallel_chunks(int n_total, int min_par, int max_chunks, nedo_chunk_fn fn, void *ctx) {
    if (n_total <= 0) return 0;
    if (n_total < min_par) {
        fn(0, 0, n_total, ctx);
        return 1;
    }
    pthread_mutex_lock(&g_pool.mu);
    nedo_pool_init_locked();
    if (g_pool.active <= 0 || g_pool.remaining > 0) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(0, 0, n_total, ctx);
        return 1;
    }
    int chunks = g_pool.active + 1;
    if (max_chunks > 0 && chunks > max_chunks) chunks = max_chunks;
    if (chunks > n_total) chunks = n_total;
    if (chunks <= 1) {
        pthread_mutex_unlock(&g_pool.mu);
        fn(0, 0, n_total, ctx);
        return 1;
    }
    g_pool.n_total = n_total;
    g_pool.active_chunks = chunks;
    g_pool.fn = NULL;
    g_pool.cfn = fn;
    g_pool.ctx = ctx;
    g_pool.remaining = g_pool.active;
    g_pool.epoch++;
    pthread_cond_broadcast(&g_pool.cv_work);
    pthread_mutex_unlock(&g_pool.mu);

    int e0 = (int)((int64_t)n_total / chunks);
    if (0 < e0) fn(0, 0, e0, ctx);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.remaining > 0) {
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return chunks;
}

#else

static void nedo_parallel_for(int n_total, int min_par, nedo_range_fn fn, void *ctx) {
    (void)min_par;
    if (n_total > 0) fn(0, n_total, ctx);
}

static int nedo_parallel_chunks(int n_total, int min_par, int max_chunks, nedo_chunk_fn fn, void *ctx) {
    (void)min_par;
    (void)max_chunks;
    if (n_total <= 0) return 0;
    fn(0, 0, n_total, ctx);
    return 1;
}

#endif

static NedoLock g_grad_lock = NEDO_LOCK_INIT;
static float *g_grad_scratch = NULL;
static size_t g_grad_scratch_cap = 0;

static float *ensure_grad_scratch(size_t floats_needed) {
    if (floats_needed > (SIZE_MAX / sizeof(float)) / 2u) return NULL;
    if (floats_needed > g_grad_scratch_cap) {
        size_t new_cap = floats_needed + (floats_needed >> 2) + 4096;
        float *p = (float *)realloc(g_grad_scratch, new_cap * sizeof(float));
        if (!p) return NULL;
        g_grad_scratch = p;
        g_grad_scratch_cap = new_cap;
    }
    return g_grad_scratch;
}

typedef struct {
    int num_verts;
    int used_chunks;
    float *NEDO_RESTRICT grad;
    const float *NEDO_RESTRICT scratch;
} GradReduceCtx;

static void grad_reduce_worker(int s, int e, void *vctx) {
    const GradReduceCtx *ctx = (const GradReduceCtx *)vctx;
    const int n3 = ctx->num_verts * 3;
    float *NEDO_RESTRICT dst = ctx->grad;
    const float *NEDO_RESTRICT src_base = ctx->scratch;
    const int c_end = ctx->used_chunks;
    const int i_s = s * 3;
    const int i_e = e * 3;
    for (int c = 1; c < c_end; ++c) {
        const float *NEDO_RESTRICT sc = src_base + (size_t)(c - 1) * (size_t)n3;
        for (int idx = i_s; idx < i_e; ++idx) {
            dst[idx] += sc[idx];
        }
    }
}

/* =========================================================================
 * 1. Vertex Gradient: Inertia + Gravity + Wind + Body Contact & Friction
 * ========================================================================= */
typedef struct {
    const float *x;
    const float *inertial;
    const float *current;
    const float *mass;
    const float *wind_force;
    int num_colliders;
    const float *body_points;
    const float *body_disp;
    const float *body_normals;
    float inv_dt2;
    float gx, gy, gz;
    float eps, inv_eps;
    float body_radius;
    float k_over_r;
    float friction;
    int do_body;
    float *out_grad;
} VertexGradCtx;

static void vertex_grad_worker(int start, int end, void *vctx) {
    const VertexGradCtx *ctx = (const VertexGradCtx *)vctx;
    const float *x = ctx->x;
    const float *inertial = ctx->inertial;
    const float *current = ctx->current;
    const float *mass = ctx->mass;
    const float *wind_force = ctx->wind_force;
    const int num_colliders = ctx->num_colliders;
    const float *body_points = ctx->body_points;
    const float *body_disp = ctx->body_disp;
    const float *body_normals = ctx->body_normals;
    const float inv_dt2 = ctx->inv_dt2;
    const float gx = ctx->gx, gy = ctx->gy, gz = ctx->gz;
    const float eps = ctx->eps, inv_eps = ctx->inv_eps;
    const float body_radius = ctx->body_radius;
    const float k_over_r = ctx->k_over_r;
    const float friction = ctx->friction;
    const int do_body = ctx->do_body;
    float *out_grad = ctx->out_grad;

    for (int i = start; i < end; ++i) {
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
    if (N <= 0 || !x || !inertial || !current || !mass || !gravity_vec || !out_grad) return;
    const float eps = friction_eps * dt;
    VertexGradCtx ctx;
    ctx.x = x;
    ctx.inertial = inertial;
    ctx.current = current;
    ctx.mass = mass;
    ctx.wind_force = wind_force;
    ctx.num_colliders = num_colliders;
    ctx.body_points = body_points;
    ctx.body_disp = body_disp;
    ctx.body_normals = body_normals;
    ctx.inv_dt2 = 1.0f / (dt * dt);
    ctx.gx = gravity_vec[0];
    ctx.gy = gravity_vec[1];
    ctx.gz = gravity_vec[2];
    ctx.eps = eps;
    ctx.inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    ctx.body_radius = body_radius;
    ctx.k_over_r = body_stiffness / (body_radius > 1e-8f ? body_radius : 1e-8f);
    ctx.friction = friction;
    ctx.do_body = (num_colliders > 0 && body_points != NULL && body_normals != NULL && body_stiffness > 0.0f);
    ctx.out_grad = out_grad;

    nedo_parallel_for(N, 2048, vertex_grad_worker, &ctx);
}

/* =========================================================================
 * 2. Cloth 2D Neo-Hookean Stretching + Dihedral Bending Gradient
 * ========================================================================= */
static void cloth_elasticity_range(
    int num_verts,
    const float *NEDO_RESTRICT x,
    int f_start, int f_end,
    const int32_t *NEDO_RESTRICT faces,
    const float *NEDO_RESTRICT dm_inv,
    const float *NEDO_RESTRICT area,
    int h_start, int h_end,
    const int32_t *NEDO_RESTRICT hinges,
    const float *NEDO_RESTRICT bending_weight,
    float mu,
    float bulk,
    float slope,
    const float *NEDO_RESTRICT face_mu,
    const float *NEDO_RESTRICT face_bulk,
    const float *NEDO_RESTRICT face_slope,
    const float *NEDO_RESTRICT rest_angle,
    float *NEDO_RESTRICT grad
) {
    const float pi_f = 3.14159265358979323846f;
    const float two_pi_f = 6.28318530717958647692f;

    for (int f = f_start; f < f_end; ++f) {
        float ar = area[f];
        if (ar <= 0.0f) continue;

        int i0 = faces[f * 3 + 0];
        int i1 = faces[f * 3 + 1];
        int i2 = faces[f * 3 + 2];
        if (!valid_idx(i0, num_verts) || !valid_idx(i1, num_verts) || !valid_idx(i2, num_verts)) continue;

        float f_mu = face_mu ? face_mu[f] : mu;
        float f_bulk = face_bulk ? face_bulk[f] : bulk;
        float f_slope = face_slope ? face_slope[f] : slope;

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
        float deriv = (det < 1e-20f) ? f_slope : (f_bulk * (ratio - 1.0f) - f_mu) / (2.0f * ratio);
        float d2 = 2.0f * deriv;

        float f1xc[3], cxf0[3];
        cross3(f1, cr, f1xc);
        cross3(cr, f0, cxf0);

        float p0[3] = {
            ar * (f_mu * f0[0] + d2 * f1xc[0]),
            ar * (f_mu * f0[1] + d2 * f1xc[1]),
            ar * (f_mu * f0[2] + d2 * f1xc[2])
        };
        float p1[3] = {
            ar * (f_mu * f1[0] + d2 * cxf0[0]),
            ar * (f_mu * f1[1] + d2 * cxf0[1]),
            ar * (f_mu * f1[2] + d2 * cxf0[2])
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

    for (int h = h_start; h < h_end; ++h) {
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
        float theta0 = rest_angle ? rest_angle[h] : 0.0f;
        float diff = angle - theta0;
        if (diff > pi_f) diff -= two_pi_f;
        else if (diff < -pi_f) diff += two_pi_f;

        float denom = cosine * cosine + sine * sine;
        if (denom < 1e-12f) denom = 1e-12f;
        float scale = w * diff / denom;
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

typedef struct {
    int num_verts;
    const float *x;
    int num_faces;
    const int32_t *faces;
    const float *dm_inv;
    const float *area;
    int num_hinges;
    const int32_t *hinges;
    const float *bending_weight;
    float mu, bulk, slope;
    const float *face_mu, *face_bulk, *face_slope, *rest_angle;
    float *grad;
    float *scratch;
    int total_chunks;
} ClothElastCtx;

static void cloth_elasticity_chunk_worker(int cid, int s, int e, void *vctx) {
    const ClothElastCtx *ctx = (const ClothElastCtx *)vctx;
    const size_t n3 = (size_t)ctx->num_verts * 3;
    float *local_grad = (cid == 0) ? ctx->grad : (ctx->scratch + (size_t)(cid - 1) * n3);
    if (cid > 0) memset(local_grad, 0, n3 * sizeof(float));
    int f_start = (int)(((int64_t)ctx->num_faces * (int64_t)s) / ctx->total_chunks);
    int f_end   = (int)(((int64_t)ctx->num_faces * (int64_t)e) / ctx->total_chunks);
    int h_start = (int)(((int64_t)ctx->num_hinges * (int64_t)s) / ctx->total_chunks);
    int h_end   = (int)(((int64_t)ctx->num_hinges * (int64_t)e) / ctx->total_chunks);
    cloth_elasticity_range(
        ctx->num_verts, ctx->x, f_start, f_end, ctx->faces, ctx->dm_inv, ctx->area,
        h_start, h_end, ctx->hinges, ctx->bending_weight, ctx->mu, ctx->bulk, ctx->slope,
        ctx->face_mu, ctx->face_bulk, ctx->face_slope, ctx->rest_angle, local_grad
    );
}

NEDO_EXPORT void nedo_cloth_elasticity_grad_ex(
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
    const float *face_mu,    /* nullable: per-face tri_ke */
    const float *face_bulk,  /* nullable: per-face bulk */
    const float *face_slope, /* nullable: per-face slope */
    const float *rest_angle, /* nullable: per-hinge rest dihedral angle */
    float *grad
) {
    if (num_verts <= 0 || !x || !grad) return;
    int chunks = nedo_detect_worker_count();
    if (chunks > NEDO_GRAD_MAX_CHUNKS) chunks = NEDO_GRAD_MAX_CHUNKS;
    if (num_faces + num_hinges < 2048 || chunks <= 1) {
        cloth_elasticity_range(
            num_verts, x, 0, num_faces, faces, dm_inv, area,
            0, num_hinges, hinges, bending_weight, mu, bulk, slope,
            face_mu, face_bulk, face_slope, rest_angle, grad
        );
        return;
    }

    NEDO_LOCK(g_grad_lock);
    float *scratch = ensure_grad_scratch((size_t)(chunks - 1) * (size_t)num_verts * 3u);
    if (!scratch) {
        NEDO_UNLOCK(g_grad_lock);
        cloth_elasticity_range(
            num_verts, x, 0, num_faces, faces, dm_inv, area,
            0, num_hinges, hinges, bending_weight, mu, bulk, slope,
            face_mu, face_bulk, face_slope, rest_angle, grad
        );
        return;
    }
    ClothElastCtx ctx = {
        num_verts, x, num_faces, faces, dm_inv, area,
        num_hinges, hinges, bending_weight, mu, bulk, slope,
        face_mu, face_bulk, face_slope, rest_angle, grad, scratch, chunks
    };
    int used = nedo_parallel_chunks(chunks, 1, chunks, cloth_elasticity_chunk_worker, &ctx);
    if (used > 1) {
        GradReduceCtx rctx = { num_verts, used, grad, scratch };
        nedo_parallel_for(num_verts, 1024, grad_reduce_worker, &rctx);
    }
    NEDO_UNLOCK(g_grad_lock);
}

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
    nedo_cloth_elasticity_grad_ex(
        num_verts, x, num_faces, faces, dm_inv, area,
        num_hinges, hinges, bending_weight, mu, bulk, slope,
        NULL, NULL, NULL, NULL, grad
    );
}

/* =========================================================================
 * 3. Volumetric 3D Stable Neo-Hookean Tetrahedral Elasticity Gradient
 * ========================================================================= */
static void tet_elasticity_range(
    int num_verts,
    const float *NEDO_RESTRICT x,
    int t_start, int t_end,
    const int32_t *NEDO_RESTRICT tets,
    const float *NEDO_RESTRICT dm_inv,
    const float *NEDO_RESTRICT volume,
    float mu,
    float lam,
    const float *NEDO_RESTRICT stiffness_scale,
    const float *NEDO_RESTRICT tet_mu,
    const float *NEDO_RESTRICT tet_lam,
    float *NEDO_RESTRICT grad
) {
    for (int t = t_start; t < t_end; ++t) {
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];
        if (!valid_idx(i0, num_verts) || !valid_idx(i1, num_verts) ||
            !valid_idx(i2, num_verts) || !valid_idx(i3, num_verts)) continue;

        float sc = stiffness_scale ? stiffness_scale[t] : 1.0f;
        float mu_t = (tet_mu ? tet_mu[t] : mu) * sc;
        float lam_t = (tet_lam ? tet_lam[t] : lam) * sc;
        float shift = 1.0f + mu_t / (lam_t > 1e-8f ? lam_t : 1e-8f);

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

        float pressure = lam_t * (dot3(f0, c0) - shift);
        float vol = volume[t];

        float s[3][3];
        for (int r = 0; r < 3; ++r) {
            s[r][0] = vol * (mu_t * f0[r] + pressure * c0[r]);
            s[r][1] = vol * (mu_t * f1[r] + pressure * c1[r]);
            s[r][2] = vol * (mu_t * f2[r] + pressure * c2[r]);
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

typedef struct {
    int num_verts;
    const float *x;
    const int32_t *tets;
    const float *dm_inv;
    const float *volume;
    float mu, lam;
    const float *stiffness_scale, *tet_mu, *tet_lam;
    float *grad;
    float *scratch;
} TetElastCtx;

static void tet_elasticity_chunk_worker(int cid, int s, int e, void *vctx) {
    const TetElastCtx *ctx = (const TetElastCtx *)vctx;
    const size_t n3 = (size_t)ctx->num_verts * 3;
    float *local_grad = (cid == 0) ? ctx->grad : (ctx->scratch + (size_t)(cid - 1) * n3);
    if (cid > 0) memset(local_grad, 0, n3 * sizeof(float));
    tet_elasticity_range(
        ctx->num_verts, ctx->x, s, e, ctx->tets, ctx->dm_inv, ctx->volume,
        ctx->mu, ctx->lam, ctx->stiffness_scale, ctx->tet_mu, ctx->tet_lam, local_grad
    );
}

NEDO_EXPORT void nedo_tet_elasticity_grad_ex(
    int num_verts,
    const float *x,
    int num_tets,
    const int32_t *tets,
    const float *dm_inv,
    const float *volume,
    float mu,
    float lam,
    const float *stiffness_scale, /* nullable */
    const float *tet_mu,          /* nullable */
    const float *tet_lam,         /* nullable */
    float *grad
) {
    if (num_verts <= 0 || !x || !grad) return;
    int chunks = nedo_detect_worker_count();
    if (chunks > NEDO_GRAD_MAX_CHUNKS) chunks = NEDO_GRAD_MAX_CHUNKS;
    if (num_tets < 1024 || chunks <= 1) {
        tet_elasticity_range(num_verts, x, 0, num_tets, tets, dm_inv, volume, mu, lam,
                             stiffness_scale, tet_mu, tet_lam, grad);
        return;
    }

    NEDO_LOCK(g_grad_lock);
    float *scratch = ensure_grad_scratch((size_t)(chunks - 1) * (size_t)num_verts * 3u);
    if (!scratch) {
        NEDO_UNLOCK(g_grad_lock);
        tet_elasticity_range(num_verts, x, 0, num_tets, tets, dm_inv, volume, mu, lam,
                             stiffness_scale, tet_mu, tet_lam, grad);
        return;
    }
    TetElastCtx ctx = {
        num_verts, x, tets, dm_inv, volume, mu, lam,
        stiffness_scale, tet_mu, tet_lam, grad, scratch
    };
    int used = nedo_parallel_chunks(num_tets, 1024, chunks, tet_elasticity_chunk_worker, &ctx);
    if (used > 1) {
        GradReduceCtx rctx = { num_verts, used, grad, scratch };
        nedo_parallel_for(num_verts, 1024, grad_reduce_worker, &rctx);
    }
    NEDO_UNLOCK(g_grad_lock);
}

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
    nedo_tet_elasticity_grad_ex(
        num_verts, x, num_tets, tets, dm_inv, volume,
        mu, lam, NULL, NULL, NULL, grad
    );
}

/* =========================================================================
 * 4. Parallel Morton-Sorted BVH Broad-Phase + Contact Gradient + DAT
 * ========================================================================= */
#define NEDO_BVH_LEAF 8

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

static inline int isfinite3(const float p[3]) {
    return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
}

static inline uint32_t expand_bits_10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8))  & 0x0300F00Fu;
    v = (v | (v << 4))  & 0x030C30C3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

static inline uint32_t morton3d_10(float nx, float ny, float nz) {
    uint32_t x = (uint32_t)clampf(nx * 1023.0f, 0.0f, 1023.0f);
    uint32_t y = (uint32_t)clampf(ny * 1023.0f, 0.0f, 1023.0f);
    uint32_t z = (uint32_t)clampf(nz * 1023.0f, 0.0f, 1023.0f);
    return (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z);
}

/* 3-pass 10-bit LSD radix sort on ((uint64_t)morton30 << 32) | (uint32_t)id */
static void radix_sort_morton_items(uint64_t *items, uint64_t *tmp, int n) {
    if (n <= 1) return;
    uint32_t counts[1024];
    uint64_t *src = items;
    uint64_t *dst = tmp;
    for (int pass = 0; pass < 3; ++pass) {
        int shift = 32 + pass * 10;
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < n; ++i) {
            counts[(src[i] >> shift) & 0x3FFu]++;
        }
        uint32_t sum = 0;
        for (int b = 0; b < 1024; ++b) {
            uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (int i = 0; i < n; ++i) {
            uint64_t val = src[i];
            uint32_t b = (uint32_t)((val >> shift) & 0x3FFu);
            dst[counts[b]++] = val;
        }
        uint64_t *swap = src;
        src = dst;
        dst = swap;
    }
    /* After 3 passes (odd), sorted output sits in tmp -> copy back to items */
    if (src != items) {
        memcpy(items, src, (size_t)n * sizeof(uint64_t));
    }
}

typedef struct {
    float mn[3];
    float mx[3];
    int32_t left_or_start;
    int32_t right_or_count; /* <= 0 => leaf (-count items from left_or_start); > 0 => right child */
    int32_t max_id;
} NedoBvhNode;

static inline int bvh_find_split(const uint64_t *items, int lo, int hi) {
    uint32_t first_code = (uint32_t)(items[lo] >> 32);
    uint32_t last_code = (uint32_t)(items[hi - 1] >> 32);
    if (first_code == last_code) return (lo + hi) >> 1;
    uint32_t diff = first_code ^ last_code;
    uint32_t mask = 1u << 29;
    while (mask && !(diff & mask)) mask >>= 1;
    if (mask == 0) return (lo + hi) >> 1;
    int l = lo, r = hi - 1;
    while (l + 1 < r) {
        int m = (l + r) >> 1;
        uint32_t m_code = (uint32_t)(items[m] >> 32);
        if ((m_code ^ first_code) & mask) r = m;
        else l = m;
    }
    return r;
}

static int bvh_build_vert_rec(
    const uint64_t *items, const float *pos,
    int lo, int hi, NedoBvhNode *nodes, int *node_count, int node_cap
) {
    int idx = (*node_count)++;
    NedoBvhNode *nd = &nodes[idx];
    int cnt = hi - lo;
    if (cnt <= NEDO_BVH_LEAF || *node_count + 2 > node_cap) {
        float mn0 = FLT_MAX, mn1 = FLT_MAX, mn2 = FLT_MAX;
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX, mx2 = -FLT_MAX;
        int32_t max_id = -1;
        for (int k = lo; k < hi; ++k) {
            int32_t v = (int32_t)(uint32_t)(items[k] & 0xFFFFFFFFu);
            if (v > max_id) max_id = v;
            const float *p = pos + (size_t)v * 3;
            if (p[0] < mn0) mn0 = p[0]; if (p[0] > mx0) mx0 = p[0];
            if (p[1] < mn1) mn1 = p[1]; if (p[1] > mx1) mx1 = p[1];
            if (p[2] < mn2) mn2 = p[2]; if (p[2] > mx2) mx2 = p[2];
        }
        nd->mn[0] = mn0; nd->mn[1] = mn1; nd->mn[2] = mn2;
        nd->mx[0] = mx0; nd->mx[1] = mx1; nd->mx[2] = mx2;
        nd->left_or_start = lo;
        nd->right_or_count = -cnt;
        nd->max_id = max_id;
        return idx;
    }
    int split = bvh_find_split(items, lo, hi);
    int left = bvh_build_vert_rec(items, pos, lo, split, nodes, node_count, node_cap);
    int right = bvh_build_vert_rec(items, pos, split, hi, nodes, node_count, node_cap);
    nd = &nodes[idx];
    const NedoBvhNode *L = &nodes[left];
    const NedoBvhNode *R = &nodes[right];
    nd->mn[0] = L->mn[0] < R->mn[0] ? L->mn[0] : R->mn[0];
    nd->mn[1] = L->mn[1] < R->mn[1] ? L->mn[1] : R->mn[1];
    nd->mn[2] = L->mn[2] < R->mn[2] ? L->mn[2] : R->mn[2];
    nd->mx[0] = L->mx[0] > R->mx[0] ? L->mx[0] : R->mx[0];
    nd->mx[1] = L->mx[1] > R->mx[1] ? L->mx[1] : R->mx[1];
    nd->mx[2] = L->mx[2] > R->mx[2] ? L->mx[2] : R->mx[2];
    nd->left_or_start = left;
    nd->right_or_count = right;
    nd->max_id = L->max_id > R->max_id ? L->max_id : R->max_id;
    return idx;
}

static int bvh_build_edge_rec(
    const uint64_t *items, const float *e_aabb,
    int lo, int hi, NedoBvhNode *nodes, int *node_count, int node_cap
) {
    int idx = (*node_count)++;
    NedoBvhNode *nd = &nodes[idx];
    int cnt = hi - lo;
    if (cnt <= NEDO_BVH_LEAF || *node_count + 2 > node_cap) {
        float mn0 = FLT_MAX, mn1 = FLT_MAX, mn2 = FLT_MAX;
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX, mx2 = -FLT_MAX;
        int32_t max_id = -1;
        for (int k = lo; k < hi; ++k) {
            int32_t e = (int32_t)(uint32_t)(items[k] & 0xFFFFFFFFu);
            if (e > max_id) max_id = e;
            const float *ab = e_aabb + (size_t)e * 6;
            if (ab[0] < mn0) mn0 = ab[0]; if (ab[3] > mx0) mx0 = ab[3];
            if (ab[1] < mn1) mn1 = ab[1]; if (ab[4] > mx1) mx1 = ab[4];
            if (ab[2] < mn2) mn2 = ab[2]; if (ab[5] > mx2) mx2 = ab[5];
        }
        nd->mn[0] = mn0; nd->mn[1] = mn1; nd->mn[2] = mn2;
        nd->mx[0] = mx0; nd->mx[1] = mx1; nd->mx[2] = mx2;
        nd->left_or_start = lo;
        nd->right_or_count = -cnt;
        nd->max_id = max_id;
        return idx;
    }
    int split = bvh_find_split(items, lo, hi);
    int left = bvh_build_edge_rec(items, e_aabb, lo, split, nodes, node_count, node_cap);
    int right = bvh_build_edge_rec(items, e_aabb, split, hi, nodes, node_count, node_cap);
    nd = &nodes[idx];
    const NedoBvhNode *L = &nodes[left];
    const NedoBvhNode *R = &nodes[right];
    nd->mn[0] = L->mn[0] < R->mn[0] ? L->mn[0] : R->mn[0];
    nd->mn[1] = L->mn[1] < R->mn[1] ? L->mn[1] : R->mn[1];
    nd->mn[2] = L->mn[2] < R->mn[2] ? L->mn[2] : R->mn[2];
    nd->mx[0] = L->mx[0] > R->mx[0] ? L->mx[0] : R->mx[0];
    nd->mx[1] = L->mx[1] > R->mx[1] ? L->mx[1] : R->mx[1];
    nd->mx[2] = L->mx[2] > R->mx[2] ? L->mx[2] : R->mx[2];
    nd->left_or_start = left;
    nd->right_or_count = right;
    nd->max_id = L->max_id > R->max_id ? L->max_id : R->max_id;
    return idx;
}

typedef struct {
    int32_t *a;
    int32_t *b;
    uint8_t *bkt;
    int count;
    int cap;
    int overflow;
} NedoPairBucket;

static inline void bucket_push(NedoPairBucket *bk, int32_t va, int32_t vb, uint8_t bkt, int max_pairs) {
    if (bk->count >= max_pairs) {
        bk->overflow = 1;
        return;
    }
    if (bk->count >= bk->cap) {
        int new_cap = bk->cap > 0 ? bk->cap * 2 : 1024;
        if (new_cap > max_pairs) new_cap = max_pairs;
        if (new_cap < bk->count + 1) new_cap = bk->count + 1;
        int32_t *na = (int32_t *)realloc(bk->a, (size_t)new_cap * sizeof(int32_t));
        int32_t *nb = (int32_t *)realloc(bk->b, (size_t)new_cap * sizeof(int32_t));
        uint8_t *nk = (uint8_t *)realloc(bk->bkt, (size_t)new_cap * sizeof(uint8_t));
        if (!na || !nb || !nk) {
            if (na) bk->a = na;
            if (nb) bk->b = nb;
            if (nk) bk->bkt = nk;
            bk->overflow = 1;
            return;
        }
        bk->a = na;
        bk->b = nb;
        bk->bkt = nk;
        bk->cap = new_cap;
    }
    bk->a[bk->count] = va;
    bk->b[bk->count] = vb;
    bk->bkt[bk->count] = bkt;
    bk->count++;
}

/* Cached per-row 128-bit Bloom + compact CSR topological filter (exact match to binary_search_i64). */
typedef struct {
    int n_filt;
    int num_rows;
    int num_cols;
    int valid;
    int64_t *cached_keys;
    size_t cached_keys_cap;
    int32_t *row_off;
    size_t row_off_cap;
    uint64_t *bloom0;
    uint64_t *bloom1;
    size_t bloom_cap;
    int32_t *cols;
    size_t cols_cap;
} NedoFilterTable;

static int ensure_filter_table(
    NedoFilterTable *ft, const int64_t *filt, int n_filt, int num_rows, int num_cols
) {
    if (!filt || n_filt <= 0 || num_rows <= 0 || num_cols <= 0) {
        return 0;
    }
    if (ft->valid && ft->n_filt == n_filt && ft->num_rows == num_rows &&
        ft->num_cols == num_cols && ft->cached_keys &&
        memcmp(ft->cached_keys, filt, (size_t)n_filt * sizeof(int64_t)) == 0) {
        return 1;
    }
    size_t need_keys = (size_t)n_filt;
    if (need_keys > ft->cached_keys_cap) {
        size_t nc = need_keys + (need_keys >> 2) + 256;
        int64_t *pk = (int64_t *)realloc(ft->cached_keys, nc * sizeof(int64_t));
        if (!pk) { ft->valid = 0; return 0; }
        ft->cached_keys = pk;
        ft->cached_keys_cap = nc;
    }
    size_t need_off = (size_t)num_rows + 1u;
    if (need_off > ft->row_off_cap) {
        size_t nc = need_off + (need_off >> 2) + 64;
        int32_t *p = (int32_t *)realloc(ft->row_off, nc * sizeof(int32_t));
        if (!p) { ft->valid = 0; return 0; }
        ft->row_off = p;
        ft->row_off_cap = nc;
    }
    size_t need_bl = (size_t)num_rows;
    if (need_bl > ft->bloom_cap) {
        size_t nc = need_bl + (need_bl >> 2) + 64;
        uint64_t *p0 = (uint64_t *)realloc(ft->bloom0, nc * sizeof(uint64_t));
        uint64_t *p1 = (uint64_t *)realloc(ft->bloom1, nc * sizeof(uint64_t));
        if (!p0 || !p1) {
            if (p0) ft->bloom0 = p0;
            if (p1) ft->bloom1 = p1;
            ft->valid = 0;
            return 0;
        }
        ft->bloom0 = p0;
        ft->bloom1 = p1;
        ft->bloom_cap = nc;
    }
    size_t need_col = (size_t)n_filt;
    if (need_col > ft->cols_cap) {
        size_t nc = need_col + (need_col >> 2) + 256;
        int32_t *p = (int32_t *)realloc(ft->cols, nc * sizeof(int32_t));
        if (!p) { ft->valid = 0; return 0; }
        ft->cols = p;
        ft->cols_cap = nc;
    }

    memset(ft->row_off, 0, need_off * sizeof(int32_t));
    memset(ft->bloom0, 0, need_bl * sizeof(uint64_t));
    memset(ft->bloom1, 0, need_bl * sizeof(uint64_t));

    int64_t prev_k = -1;
    int64_t max_key = (int64_t)num_rows * (int64_t)num_cols;
    for (int i = 0; i < n_filt; ++i) {
        int64_t k = filt[i];
        if (k < prev_k) {
            ft->valid = 0;
            return 0;
        }
        prev_k = k;
        if (k < 0 || k >= max_key) continue;
        int r = (int)(k / num_cols);
        int c = (int)(k % num_cols);
        ft->row_off[r + 1]++;
        uint32_t u = (uint32_t)c;
        ft->bloom0[r] |= 1ULL << (u & 63u);
        uint32_t h = (u * 2654435761u) >> 26u;
        ft->bloom1[r] |= 1ULL << (h & 63u);
    }
    int32_t acc = 0;
    for (int r = 0; r < num_rows; ++r) {
        int32_t cnt = ft->row_off[r + 1];
        ft->row_off[r] = acc;
        acc += cnt;
    }
    ft->row_off[num_rows] = acc;

    int pos = 0;
    for (int i = 0; i < n_filt; ++i) {
        int64_t k = filt[i];
        if (k < 0 || k >= max_key) continue;
        ft->cols[pos++] = (int32_t)(k % num_cols);
    }
    memcpy(ft->cached_keys, filt, (size_t)n_filt * sizeof(int64_t));
    ft->n_filt = n_filt;
    ft->num_rows = num_rows;
    ft->num_cols = num_cols;
    ft->valid = 1;
    return 1;
}

static void filter_table_free(NedoFilterTable *ft) {
    if (!ft) return;
    free(ft->cached_keys);
    free(ft->row_off);
    free(ft->bloom0);
    free(ft->bloom1);
    free(ft->cols);
    memset(ft, 0, sizeof(*ft));
}

static inline int filter_table_contains(const NedoFilterTable *ft, int r, int c) {
    if (!ft || !ft->valid || (unsigned)r >= (unsigned)ft->num_rows || (unsigned)c >= (unsigned)ft->num_cols) {
        return 0;
    }
    uint32_t u = (uint32_t)c;
    if ((ft->bloom0[r] & (1ULL << (u & 63u))) == 0ULL) return 0;
    uint32_t h = (u * 2654435761u) >> 26u;
    if ((ft->bloom1[r] & (1ULL << (h & 63u))) == 0ULL) return 0;
    int lo = ft->row_off[r];
    int hi = ft->row_off[r + 1];
    const int32_t *NEDO_RESTRICT cols = ft->cols;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        int val = cols[mid];
        if (val < c) lo = mid + 1;
        else if (val > c) hi = mid;
        else return 1;
    }
    return 0;
}

static const float NEDO_BUCKET_FRACS[16] = {
    0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
    0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
};

static inline uint8_t nedo_dist_bucket17(float d2, float radius) {
    float d = sqrtf(d2 > 0.0f ? d2 : 0.0f);
    float r = radius * 1.002f;
    if (d >= r + 2.0e-5f) return 16u;
    int b = 0;
    if (d >= NEDO_BUCKET_FRACS[b + 8] * r + 2.0e-5f) b += 8;
    if (d >= NEDO_BUCKET_FRACS[b + 4] * r + 2.0e-5f) b += 4;
    if (d >= NEDO_BUCKET_FRACS[b + 2] * r + 2.0e-5f) b += 2;
    if (d >= NEDO_BUCKET_FRACS[b + 1] * r + 2.0e-5f) b += 1;
    return (uint8_t)b;
}

static inline int nedo_bucket_limit(
    const int32_t *bucket_ends, float bucket_radius, int is_ee, int total, float cutoff
) {
    if (!bucket_ends || bucket_radius <= 0.0f || !isfinite(cutoff)) return total;
    if (cutoff >= bucket_radius) return total;
    if (cutoff < 0.0f) cutoff = 0.0f;
    int k = 0;
    if (NEDO_BUCKET_FRACS[k + 8] * bucket_radius <= cutoff) k += 8;
    if (NEDO_BUCKET_FRACS[k + 4] * bucket_radius <= cutoff) k += 4;
    if (NEDO_BUCKET_FRACS[k + 2] * bucket_radius <= cutoff) k += 2;
    if (NEDO_BUCKET_FRACS[k + 1] * bucket_radius <= cutoff) k += 1;
    int lim = bucket_ends[(is_ee ? 16 : 0) + k];
    if (lim < 0) lim = 0;
    return lim < total ? lim : total;
}

static inline int tri_closest_voronoi(
    const float a[3], const float b[3], const float c[3], const float p[3],
    float closest[3], float bary[3]
) {
    double ax = (double)a[0], ay = (double)a[1], az = (double)a[2];
    double bx = (double)b[0], by = (double)b[1], bz = (double)b[2];
    double cx = (double)c[0], cy = (double)c[1], cz = (double)c[2];
    double px = (double)p[0], py = (double)p[1], pz = (double)p[2];

    double abx = bx - ax, aby = by - ay, abz = bz - az;
    double acx = cx - ax, acy = cy - ay, acz = cz - az;
    double apx = px - ax, apy = py - ay, apz = pz - az;
    double d1 = abx * apx + aby * apy + abz * apz;
    double d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0 && d2 <= 0.0) {
        closest[0] = a[0]; closest[1] = a[1]; closest[2] = a[2];
        bary[0] = 1.0f; bary[1] = 0.0f; bary[2] = 0.0f;
        return 0;
    }

    double bpx = px - bx, bpy = py - by, bpz = pz - bz;
    double d3 = abx * bpx + aby * bpy + abz * bpz;
    double d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0 && d4 <= d3) {
        closest[0] = b[0]; closest[1] = b[1]; closest[2] = b[2];
        bary[0] = 0.0f; bary[1] = 1.0f; bary[2] = 0.0f;
        return 1;
    }

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double e_den = d1 - d3;
        double v = e_den > 0.0 ? clampd(d1 / e_den, 0.0, 1.0) : 0.0;
        closest[0] = (float)(ax + v * abx);
        closest[1] = (float)(ay + v * aby);
        closest[2] = (float)(az + v * abz);
        bary[0] = (float)(1.0 - v); bary[1] = (float)v; bary[2] = 0.0f;
        return 3;
    }

    double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    double d5 = abx * cpx + aby * cpy + abz * cpz;
    double d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0 && d5 <= d6) {
        closest[0] = c[0]; closest[1] = c[1]; closest[2] = c[2];
        bary[0] = 0.0f; bary[1] = 0.0f; bary[2] = 1.0f;
        return 2;
    }

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double e_den = d2 - d6;
        double w = e_den > 0.0 ? clampd(d2 / e_den, 0.0, 1.0) : 0.0;
        closest[0] = (float)(ax + w * acx);
        closest[1] = (float)(ay + w * acy);
        closest[2] = (float)(az + w * acz);
        bary[0] = (float)(1.0 - w); bary[1] = 0.0f; bary[2] = (float)w;
        return 5;
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double e_den = (d4 - d3) + (d5 - d6);
        double w = e_den > 0.0 ? clampd((d4 - d3) / e_den, 0.0, 1.0) : 0.0;
        closest[0] = (float)(bx + w * (cx - bx));
        closest[1] = (float)(by + w * (cy - by));
        closest[2] = (float)(bz + w * (cz - bz));
        bary[0] = 0.0f; bary[1] = (float)(1.0 - w); bary[2] = (float)w;
        return 4;
    }

    double ab2 = abx * abx + aby * aby + abz * abz;
    double ac2 = acx * acx + acy * acy + acz * acz;
    double e_scale = ab2 + ac2;
    double denom = va + vb + vc;
    if (denom > 1.0e-24 * e_scale * e_scale && denom > 1.0e-300) {
        double inv_d = 1.0 / denom;
        double v = vb * inv_d, w = vc * inv_d, u = 1.0 - v - w;
        closest[0] = (float)(u * ax + v * bx + w * cx);
        closest[1] = (float)(u * ay + v * by + w * cy);
        closest[2] = (float)(u * az + v * bz + w * cz);
        bary[0] = (float)u; bary[1] = (float)v; bary[2] = (float)w;
        return 6;
    }

    /* Degenerate/collinear triangle fallback: pick closest point across the 3 edges. */
    double best_d2 = apx * apx + apy * apy + apz * apz;
    double best_p[3] = { ax, ay, az };
    double best_b[3] = { 1.0, 0.0, 0.0 };
    int best_reg = 0;

    if (ab2 > 0.0) {
        double t = clampd(d1 / ab2, 0.0, 1.0);
        double qx = ax + t * abx, qy = ay + t * aby, qz = az + t * abz;
        double d2_e = (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz);
        if (d2_e < best_d2) {
            best_d2 = d2_e;
            best_p[0] = qx; best_p[1] = qy; best_p[2] = qz;
            best_b[0] = 1.0 - t; best_b[1] = t; best_b[2] = 0.0;
            best_reg = (t <= 0.0) ? 0 : (t >= 1.0 ? 1 : 3);
        }
    }
    if (ac2 > 0.0) {
        double t = clampd(d2 / ac2, 0.0, 1.0);
        double qx = ax + t * acx, qy = ay + t * acy, qz = az + t * acz;
        double d2_e = (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz);
        if (d2_e < best_d2) {
            best_d2 = d2_e;
            best_p[0] = qx; best_p[1] = qy; best_p[2] = qz;
            best_b[0] = 1.0 - t; best_b[1] = 0.0; best_b[2] = t;
            best_reg = (t <= 0.0) ? 0 : (t >= 1.0 ? 2 : 5);
        }
    }
    double bcx = cx - bx, bcy = cy - by, bcz = cz - bz;
    double bc2 = bcx * bcx + bcy * bcy + bcz * bcz;
    if (bc2 > 0.0) {
        double t = clampd((bpx * bcx + bpy * bcy + bpz * bcz) / bc2, 0.0, 1.0);
        double qx = bx + t * bcx, qy = by + t * bcy, qz = bz + t * bcz;
        double d2_e = (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz);
        if (d2_e < best_d2) {
            best_d2 = d2_e;
            best_p[0] = qx; best_p[1] = qy; best_p[2] = qz;
            best_b[0] = 0.0; best_b[1] = 1.0 - t; best_b[2] = t;
            best_reg = (t <= 0.0) ? 1 : (t >= 1.0 ? 2 : 4);
        }
    }
    closest[0] = (float)best_p[0]; closest[1] = (float)best_p[1]; closest[2] = (float)best_p[2];
    bary[0] = (float)best_b[0]; bary[1] = (float)best_b[1]; bary[2] = (float)best_b[2];
    return best_reg;
}

static inline void tri_closest_point(
    const float a[3], const float b[3], const float c[3], const float p[3],
    float closest[3], float bary[3]
) {
    (void)tri_closest_voronoi(a, b, c, p, closest, bary);
}

static inline void edge_edge_closest_st(
    const float a0[3], const float a1[3], const float b0[3], const float b1[3],
    float eps, float *out_s, float *out_t
) {
    double d1x = (double)a1[0] - (double)a0[0];
    double d1y = (double)a1[1] - (double)a0[1];
    double d1z = (double)a1[2] - (double)a0[2];
    double d2x = (double)b1[0] - (double)b0[0];
    double d2y = (double)b1[1] - (double)b0[1];
    double d2z = (double)b1[2] - (double)b0[2];
    double rx  = (double)a0[0] - (double)b0[0];
    double ry  = (double)a0[1] - (double)b0[1];
    double rz  = (double)a0[2] - (double)b0[2];

    double a = d1x * d1x + d1y * d1y + d1z * d1z;
    double e = d2x * d2x + d2y * d2y + d2z * d2z;
    double f = d2x * rx + d2y * ry + d2z * rz;
    double c = d1x * rx + d1y * ry + d1z * rz;
    double b = d1x * d2x + d1y * d2y + d1z * d2z;

    if (a <= 1e-24 && e <= 1e-24) {
        *out_s = 0.0f;
        *out_t = 0.0f;
        return;
    }
    if (a <= 1e-24) {
        *out_s = 0.0f;
        *out_t = (float)clampd(f / e, 0.0, 1.0);
        return;
    }
    if (e <= 1e-24) {
        *out_s = (float)clampd(-c / a, 0.0, 1.0);
        *out_t = 0.0f;
        return;
    }

    double ae = a * e;
    double denom = ae - b * b;
    double s = (denom > (double)eps * ae && denom > 1e-30)
        ? clampd((b * f - c * e) / denom, 0.0, 1.0)
        : 0.0;
    double t = (b * s + f) / e;
    if (t < 0.0) {
        t = 0.0;
        s = clampd(-c / a, 0.0, 1.0);
    } else if (t > 1.0) {
        t = 1.0;
        s = clampd((b - c) / a, 0.0, 1.0);
    }
    *out_s = (float)s;
    *out_t = (float)t;
}

typedef struct {
    uint64_t *items;
    uint64_t *sort_tmp;
    size_t items_cap;
    NedoBvhNode *nodes;
    size_t nodes_cap;
    float *e_aabb;
    size_t e_aabb_cap;
    NedoPairBucket buckets[NEDO_GRAD_MAX_CHUNKS];
    NedoFilterTable vt_ft;
    NedoFilterTable ee_ft;
} NedoBvhScratch;

static NedoLock g_bvh_lock = NEDO_LOCK_INIT;
static NedoBvhScratch g_bvh = {0};

static int ensure_bvh_scratch(int max_prims, int num_edges) {
    size_t need_items = (size_t)(max_prims > 16 ? max_prims : 16);
    if (need_items > g_bvh.items_cap) {
        size_t nc = need_items + (need_items >> 2) + 256;
        uint64_t *p1 = (uint64_t *)realloc(g_bvh.items, nc * sizeof(uint64_t));
        uint64_t *p2 = (uint64_t *)realloc(g_bvh.sort_tmp, nc * sizeof(uint64_t));
        if (!p1 || !p2) {
            if (p1) g_bvh.items = p1;
            if (p2) g_bvh.sort_tmp = p2;
            return 0;
        }
        g_bvh.items = p1;
        g_bvh.sort_tmp = p2;
        g_bvh.items_cap = nc;
    }
    size_t need_nodes = (size_t)(max_prims * 2 + 16);
    if (need_nodes > g_bvh.nodes_cap) {
        size_t nc = need_nodes + (need_nodes >> 2) + 256;
        NedoBvhNode *pn = (NedoBvhNode *)realloc(g_bvh.nodes, nc * sizeof(NedoBvhNode));
        if (!pn) return 0;
        g_bvh.nodes = pn;
        g_bvh.nodes_cap = nc;
    }
    if (num_edges > 0) {
        size_t need_ea = (size_t)num_edges * 6u;
        if (need_ea > g_bvh.e_aabb_cap) {
            size_t nc = need_ea + (need_ea >> 2) + 256;
            float *pe = (float *)realloc(g_bvh.e_aabb, nc * sizeof(float));
            if (!pe) return 0;
            g_bvh.e_aabb = pe;
            g_bvh.e_aabb_cap = nc;
        }
    }
    return 1;
}

typedef struct {
    int num_verts;
    const float *pos;
    int num_faces;
    const int32_t *faces;
    int num_vt_filter;
    const int64_t *vt_filter;
    const NedoFilterTable *vt_ft;
    float query_radius;
    float r2_pad;
    float r2_bkt16;
    int compute_buckets;
    int max_pairs;
    const uint64_t *v_items;
    const NedoBvhNode *v_nodes;
    NedoPairBucket *buckets;
    int deform_verts;
    int deform_faces;
    int include_self;
} VtBvhQueryCtx;

static void vt_bvh_query_chunk(int cid, int s, int e, void *vctx) {
    const VtBvhQueryCtx *ctx = (const VtBvhQueryCtx *)vctx;
    const float *NEDO_RESTRICT pos = ctx->pos;
    const int32_t *NEDO_RESTRICT faces = ctx->faces;
    const uint64_t *NEDO_RESTRICT v_items = ctx->v_items;
    const NedoBvhNode *NEDO_RESTRICT nodes = ctx->v_nodes;
    NedoPairBucket *bk = &ctx->buckets[cid];
    const float r = ctx->query_radius;
    const float r2 = ctx->r2_pad;
    const float r2_b16 = ctx->r2_bkt16;
    const int compute_buckets = ctx->compute_buckets;
    const int num_verts = ctx->num_verts;
    const int num_faces = ctx->num_faces;
    const int n_filt = ctx->num_vt_filter;
    const int64_t *NEDO_RESTRICT filt = ctx->vt_filter;
    const NedoFilterTable *ft = ctx->vt_ft;
    const int max_pairs = ctx->max_pairs;

    int stack[96];
    for (int f = s; f < e; ++f) {
        if (bk->overflow) break;
        int fi0 = faces[f * 3 + 0], fi1 = faces[f * 3 + 1], fi2 = faces[f * 3 + 2];
        if (!valid_idx(fi0, num_verts) || !valid_idx(fi1, num_verts) || !valid_idx(fi2, num_verts)) continue;
        const float *p0 = pos + (size_t)fi0 * 3;
        const float *p1 = pos + (size_t)fi1 * 3;
        const float *p2 = pos + (size_t)fi2 * 3;
        if (!isfinite3(p0) || !isfinite3(p1) || !isfinite3(p2)) continue;

        float mn0 = p0[0] < p1[0] ? p0[0] : p1[0]; if (p2[0] < mn0) mn0 = p2[0];
        float mn1 = p0[1] < p1[1] ? p0[1] : p1[1]; if (p2[1] < mn1) mn1 = p2[1];
        float mn2 = p0[2] < p1[2] ? p0[2] : p1[2]; if (p2[2] < mn2) mn2 = p2[2];
        float mx0 = p0[0] > p1[0] ? p0[0] : p1[0]; if (p2[0] > mx0) mx0 = p2[0];
        float mx1 = p0[1] > p1[1] ? p0[1] : p1[1]; if (p2[1] > mx1) mx1 = p2[1];
        float mx2 = p0[2] > p1[2] ? p0[2] : p1[2]; if (p2[2] > mx2) mx2 = p2[2];
        float qlo0 = mn0 - r, qlo1 = mn1 - r, qlo2 = mn2 - r;
        float qhi0 = mx0 + r, qhi1 = mx1 + r, qhi2 = mx2 + r;

        double fn[3] = { 0.0, 0.0, 0.0 };
        double nn = 0.0;
        if (compute_buckets) {
            double ab0 = (double)p1[0] - (double)p0[0];
            double ab1 = (double)p1[1] - (double)p0[1];
            double ab2 = (double)p1[2] - (double)p0[2];
            double ac0 = (double)p2[0] - (double)p0[0];
            double ac1 = (double)p2[1] - (double)p0[1];
            double ac2 = (double)p2[2] - (double)p0[2];
            fn[0] = ab1 * ac2 - ab2 * ac1;
            fn[1] = ab2 * ac0 - ab0 * ac2;
            fn[2] = ab0 * ac1 - ab1 * ac0;
            nn = fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2];
        }

        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int ni = stack[--sp];
            const NedoBvhNode *nd = &nodes[ni];
            if (nd->mx[0] < qlo0 || nd->mn[0] > qhi0 ||
                nd->mx[1] < qlo1 || nd->mn[1] > qhi1 ||
                nd->mx[2] < qlo2 || nd->mn[2] > qhi2) {
                continue;
            }
            if (nd->right_or_count <= 0) {
                int start = nd->left_or_start;
                int cnt = -nd->right_or_count;
                for (int k = 0; k < cnt; ++k) {
                    int v = (int)(uint32_t)(v_items[start + k] & 0xFFFFFFFFu);
                    int deform_vertex = v < ctx->deform_verts;
                    int deform_face = f < ctx->deform_faces;
                    if (deform_vertex == deform_face && !(deform_vertex && ctx->include_self)) continue;
                    const float *pv = pos + (size_t)v * 3;
                    float gx = pv[0] < mn0 ? (mn0 - pv[0]) : (pv[0] > mx0 ? (pv[0] - mx0) : 0.0f);
                    float gy = pv[1] < mn1 ? (mn1 - pv[1]) : (pv[1] > mx1 ? (pv[1] - mx1) : 0.0f);
                    float gz = pv[2] < mn2 ? (mn2 - pv[2]) : (pv[2] > mx2 ? (pv[2] - mx2) : 0.0f);
                    if (gx * gx + gy * gy + gz * gz > r2) continue;
                    if (ft) {
                        if (filter_table_contains(ft, v, f)) continue;
                    } else if (n_filt > 0) {
                        int64_t key = (int64_t)v * (int64_t)num_faces + (int64_t)f;
                        if (binary_search_i64(filt, n_filt, key)) continue;
                    }
                    uint8_t bkt = 0u;
                    if (compute_buckets) {
                        double dp = ((double)pv[0] - (double)p0[0]) * fn[0]
                                  + ((double)pv[1] - (double)p0[1]) * fn[1]
                                  + ((double)pv[2] - (double)p0[2]) * fn[2];
                        if (nn > 1.0e-300 && dp * dp >= (double)r2_b16 * nn) {
                            bkt = 16u;
                        } else {
                            float cl[3], bary[3];
                            tri_closest_point(p0, p1, p2, pv, cl, bary);
                            float dx = pv[0] - cl[0], dy = pv[1] - cl[1], dz = pv[2] - cl[2];
                            bkt = nedo_dist_bucket17(dx * dx + dy * dy + dz * dz, r);
                        }
                    }
                    bucket_push(bk, v, f, bkt, max_pairs);
                    if (bk->overflow) { sp = 0; break; }
                }
            } else {
                if (sp + 2 <= 96) {
                    stack[sp++] = nd->left_or_start;
                    stack[sp++] = nd->right_or_count;
                }
            }
        }
    }
}

typedef struct {
    int num_verts;
    const float *pos;
    int num_edges;
    const int32_t *edges;
    const float *e_aabb;
    int num_ee_filter;
    const int64_t *ee_filter;
    const NedoFilterTable *ee_ft;
    float query_radius;
    float r2_pad;
    int compute_buckets;
    int max_pairs;
    int total_chunks;
    const uint64_t *e_items;
    const NedoBvhNode *e_nodes;
    NedoPairBucket *buckets;
    int deform_edges;
    int include_self;
} EeBvhQueryCtx;

static void ee_bvh_query_chunk(int cid, int s, int e_sub, void *vctx) {
    const EeBvhQueryCtx *ctx = (const EeBvhQueryCtx *)vctx;
    const float *NEDO_RESTRICT pos = ctx->pos;
    const int32_t *NEDO_RESTRICT edges = ctx->edges;
    const float *NEDO_RESTRICT e_aabb = ctx->e_aabb;
    const uint64_t *NEDO_RESTRICT e_items = ctx->e_items;
    const NedoBvhNode *NEDO_RESTRICT nodes = ctx->e_nodes;
    NedoPairBucket *bk = &ctx->buckets[cid];
    const float r = ctx->query_radius;
    const float r2 = ctx->r2_pad;
    const int compute_buckets = ctx->compute_buckets;
    const int num_edges = ctx->num_edges;
    const int total_chunks = ctx->total_chunks;
    const int n_filt = ctx->num_ee_filter;
    const int64_t *NEDO_RESTRICT filt = ctx->ee_filter;
    const NedoFilterTable *ft = ctx->ee_ft;
    const int32_t *NEDO_RESTRICT ft_cols = ft ? ft->cols : NULL;
    const int max_pairs = ctx->max_pairs;

    int stack[96];
    for (int sub = s; sub < e_sub; ++sub) {
        for (int e = sub; e < ctx->deform_edges; e += total_chunks) {
            if (bk->overflow) return;
            const float *ea = e_aabb + (size_t)e * 6;
            if (ea[0] > ea[3]) continue; /* marked invalid */
            float mn0 = ea[0], mn1 = ea[1], mn2 = ea[2];
            float mx0 = ea[3], mx1 = ea[4], mx2 = ea[5];
            float qlo0 = mn0 - r, qlo1 = mn1 - r, qlo2 = mn2 - r;
            float qhi0 = mx0 + r, qhi1 = mx1 + r, qhi2 = mx2 + r;

            uint64_t b0 = 0ULL, b1 = 0ULL;
            int rlo = 0, rhi = 0;
            if (ft) {
                b0 = ft->bloom0[e];
                b1 = ft->bloom1[e];
                rlo = ft->row_off[e];
                rhi = ft->row_off[e + 1];
            }
            const float *pa0 = NULL, *pa1 = NULL;
            if (compute_buckets) {
                pa0 = pos + (size_t)edges[e * 2 + 0] * 3;
                pa1 = pos + (size_t)edges[e * 2 + 1] * 3;
            }

            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                int ni = stack[--sp];
                const NedoBvhNode *nd = &nodes[ni];
                if (nd->max_id <= e) continue;
                if (!ctx->include_self && nd->max_id < ctx->deform_edges) continue;
                if (nd->mx[0] < qlo0 || nd->mn[0] > qhi0 ||
                    nd->mx[1] < qlo1 || nd->mn[1] > qhi1 ||
                    nd->mx[2] < qlo2 || nd->mn[2] > qhi2) {
                    continue;
                }
                if (nd->right_or_count <= 0) {
                    int start = nd->left_or_start;
                    int cnt = -nd->right_or_count;
                    for (int k = 0; k < cnt; ++k) {
                        int o = (int)(uint32_t)(e_items[start + k] & 0xFFFFFFFFu);
                        if (o <= e || (!ctx->include_self && o < ctx->deform_edges)) continue;
                        const float *eb = e_aabb + (size_t)o * 6;
                        float gx = mn0 > eb[3] ? (mn0 - eb[3]) : (eb[0] > mx0 ? (eb[0] - mx0) : 0.0f);
                        float gy = mn1 > eb[4] ? (mn1 - eb[4]) : (eb[1] > mx1 ? (eb[1] - mx1) : 0.0f);
                        float gz = mn2 > eb[5] ? (mn2 - eb[5]) : (eb[2] > mx2 ? (eb[2] - mx2) : 0.0f);
                        if (gx * gx + gy * gy + gz * gz > r2) continue;
                        if (ft) {
                            uint32_t u = (uint32_t)o;
                            if ((b0 & (1ULL << (u & 63u))) != 0ULL) {
                                uint32_t h = (u * 2654435761u) >> 26u;
                                if ((b1 & (1ULL << (h & 63u))) != 0ULL) {
                                    int lo = rlo, hi = rhi;
                                    int found = 0;
                                    while (lo < hi) {
                                        int mid = lo + ((hi - lo) >> 1);
                                        int val = ft_cols[mid];
                                        if (val < o) lo = mid + 1;
                                        else if (val > o) hi = mid;
                                        else { found = 1; break; }
                                    }
                                    if (found) continue;
                                }
                            }
                        } else if (n_filt > 0) {
                            int64_t key = (int64_t)e * (int64_t)num_edges + (int64_t)o;
                            if (binary_search_i64(filt, n_filt, key)) continue;
                        }
                        uint8_t bkt = 0u;
                        if (compute_buckets) {
                            const float *pb0 = pos + (size_t)edges[o * 2 + 0] * 3;
                            const float *pb1 = pos + (size_t)edges[o * 2 + 1] * 3;
                            float s_p, t_p;
                            edge_edge_closest_st(pa0, pa1, pb0, pb1, 1.0e-12f, &s_p, &t_p);
                            float dx = (pa0[0] + s_p * (pa1[0] - pa0[0])) - (pb0[0] + t_p * (pb1[0] - pb0[0]));
                            float dy = (pa0[1] + s_p * (pa1[1] - pa0[1])) - (pb0[1] + t_p * (pb1[1] - pb0[1]));
                            float dz = (pa0[2] + s_p * (pa1[2] - pa0[2])) - (pb0[2] + t_p * (pb1[2] - pb0[2]));
                            bkt = nedo_dist_bucket17(dx * dx + dy * dy + dz * dz, r);
                        }
                        bucket_push(bk, e, o, bkt, max_pairs);
                        if (bk->overflow) { sp = 0; break; }
                    }
                } else {
                    if (sp + 2 <= 96) {
                        stack[sp++] = nd->left_or_start;
                        stack[sp++] = nd->right_or_count;
                    }
                }
            }
        }
    }
}

static void merge_pair_buckets(
    const NedoPairBucket *buckets, int used_chunks, int max_pairs, int compute_buckets,
    int32_t *out_a, int32_t *out_b, int32_t *out_bends_16,
    int *out_count, int *out_overflow
) {
    int total = 0;
    int overflow = 0;
    int b_cnt[17] = {0};
    for (int c = 0; c < used_chunks; ++c) {
        const NedoPairBucket *bk = &buckets[c];
        if (bk->overflow) overflow = 1;
        if (total + bk->count > max_pairs) {
            overflow = 1;
        }
        total += bk->count;
    }
    if (overflow || !compute_buckets) {
        int n = 0;
        for (int c = 0; c < used_chunks; ++c) {
            const NedoPairBucket *bk = &buckets[c];
            int copy_n = bk->count;
            if (n + copy_n > max_pairs) {
                copy_n = max_pairs - n;
                overflow = 1;
            }
            if (copy_n > 0 && out_a && out_b) {
                memcpy(out_a + n, bk->a, (size_t)copy_n * sizeof(int32_t));
                memcpy(out_b + n, bk->b, (size_t)copy_n * sizeof(int32_t));
            }
            n += copy_n;
        }
        *out_count = n;
        *out_overflow = overflow;
        if (out_bends_16) {
            for (int b = 0; b < 16; ++b) out_bends_16[b] = n;
        }
        return;
    }

    for (int c = 0; c < used_chunks; ++c) {
        const NedoPairBucket *bk = &buckets[c];
        const uint8_t *bkt = bk->bkt;
        for (int i = 0; i < bk->count; ++i) {
            uint8_t k = bkt[i];
            b_cnt[k < 17u ? k : 16u]++;
        }
    }
    int b_off[18];
    b_off[0] = 0;
    for (int b = 0; b < 17; ++b) b_off[b + 1] = b_off[b] + b_cnt[b];
    if (out_bends_16) {
        for (int b = 0; b < 16; ++b) out_bends_16[b] = b_off[b + 1];
    }
    int cursor[17];
    for (int b = 0; b < 17; ++b) cursor[b] = b_off[b];
    if (out_a && out_b) {
        for (int c = 0; c < used_chunks; ++c) {
            const NedoPairBucket *bk = &buckets[c];
            const int32_t *sa = bk->a;
            const int32_t *sb = bk->b;
            const uint8_t *sk = bk->bkt;
            for (int i = 0; i < bk->count; ++i) {
                uint8_t k = sk[i] < 17u ? sk[i] : 16u;
                int dst = cursor[k]++;
                out_a[dst] = sa[i];
                out_b[dst] = sb[i];
            }
        }
    }
    *out_count = total;
    *out_overflow = 0;
}

NEDO_EXPORT void nedo_detect_surface_contacts_bucketed(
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
    int32_t *out_counts, /* [vt_count, ee_count, vt_overflow, ee_overflow] */
    int32_t *out_bucket_ends, /* nullable: [16 VT cumulative ends, 16 EE cumulative ends] */
    int deform_verts,
    int deform_faces,
    int deform_edges,
    int include_self
) {
    out_counts[0] = 0;
    out_counts[1] = 0;
    out_counts[2] = 0;
    out_counts[3] = 0;
    if (out_bucket_ends) memset(out_bucket_ends, 0, 32 * sizeof(int32_t));
    if (num_verts <= 0 || num_faces <= 0 || !pos || !faces || query_radius <= 0.0f || max_pairs <= 0) return;
    if (deform_verts < 0) deform_verts = 0;
    if (deform_verts > num_verts) deform_verts = num_verts;
    if (deform_faces < 0) deform_faces = 0;
    if (deform_faces > num_faces) deform_faces = num_faces;
    if (deform_edges < 0) deform_edges = 0;
    if (deform_edges > num_edges) deform_edges = num_edges;

    NEDO_LOCK(g_bvh_lock);
    int max_prims = num_verts > num_edges ? num_verts : num_edges;
    if (!ensure_bvh_scratch(max_prims, num_edges)) {
        NEDO_UNLOCK(g_bvh_lock);
        return;
    }

    const int compute_buckets = (out_bucket_ends != NULL);
    const float r2_pad = query_radius * query_radius;
    const float r_b16 = query_radius * 1.002f + 2.0e-5f;
    const float r2_bkt16 = r_b16 * r_b16;

    const NedoFilterTable *vt_ft = ensure_filter_table(
        &g_bvh.vt_ft, vt_filter, num_vt_filter, num_verts, num_faces
    ) ? &g_bvh.vt_ft : NULL;
    const NedoFilterTable *ee_ft = (num_edges > 0) ? (ensure_filter_table(
        &g_bvh.ee_ft, ee_filter, num_ee_filter, num_edges, num_edges
    ) ? &g_bvh.ee_ft : NULL) : NULL;

    /* --- 1. Build Vertex Morton-BVH & Parallel VT Query --- */
    float bb_mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
    float bb_mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    int valid_verts = 0;
    for (int v = 0; v < num_verts; ++v) {
        const float *p = pos + (size_t)v * 3;
        if (!isfinite3(p)) continue;
        if (p[0] < bb_mn[0]) bb_mn[0] = p[0]; if (p[0] > bb_mx[0]) bb_mx[0] = p[0];
        if (p[1] < bb_mn[1]) bb_mn[1] = p[1]; if (p[1] > bb_mx[1]) bb_mx[1] = p[1];
        if (p[2] < bb_mn[2]) bb_mn[2] = p[2]; if (p[2] > bb_mx[2]) bb_mx[2] = p[2];
        valid_verts++;
    }
    if (valid_verts == 0) {
        NEDO_UNLOCK(g_bvh_lock);
        return;
    }

    float inv_s[3];
    for (int k = 0; k < 3; ++k) {
        float sp = bb_mx[k] - bb_mn[k];
        inv_s[k] = sp > 1e-12f ? (1.0f / sp) : 0.0f;
    }
    int vv = 0;
    for (int v = 0; v < num_verts; ++v) {
        const float *p = pos + (size_t)v * 3;
        if (!isfinite3(p)) continue;
        uint32_t code = morton3d_10((p[0] - bb_mn[0]) * inv_s[0],
                                    (p[1] - bb_mn[1]) * inv_s[1],
                                    (p[2] - bb_mn[2]) * inv_s[2]);
        g_bvh.items[vv++] = ((uint64_t)code << 32) | (uint32_t)v;
    }
    radix_sort_morton_items(g_bvh.items, g_bvh.sort_tmp, valid_verts);
    int v_node_count = 0;
    bvh_build_vert_rec(g_bvh.items, pos, 0, valid_verts, g_bvh.nodes, &v_node_count, (int)g_bvh.nodes_cap);

    int max_bvh_chunks = nedo_detect_worker_count();
    if (max_bvh_chunks > NEDO_GRAD_MAX_CHUNKS) max_bvh_chunks = NEDO_GRAD_MAX_CHUNKS;
    for (int c = 0; c < max_bvh_chunks; ++c) {
        g_bvh.buckets[c].count = 0;
        g_bvh.buckets[c].overflow = 0;
    }

    VtBvhQueryCtx vt_ctx = {
        num_verts, pos, num_faces, faces, num_vt_filter, vt_filter, vt_ft,
        query_radius, r2_pad, r2_bkt16, compute_buckets, max_pairs,
        g_bvh.items, g_bvh.nodes, g_bvh.buckets,
        deform_verts, deform_faces, include_self
    };
    int used_vt = nedo_parallel_chunks(num_faces, 256, max_bvh_chunks, vt_bvh_query_chunk, &vt_ctx);
    int vt_n = 0, vt_overflow = 0;
    merge_pair_buckets(
        g_bvh.buckets, used_vt, max_pairs, compute_buckets,
        out_vt_v, out_vt_f, out_bucket_ends ? out_bucket_ends : NULL,
        &vt_n, &vt_overflow
    );
    out_counts[0] = vt_n;
    out_counts[2] = vt_overflow;

    /* --- 2. Build Edge Morton-BVH & Parallel Strided EE Query --- */
    if (num_edges > 0 && edges != NULL) {
        float eb_mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        float eb_mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
        int valid_edges = 0;
        for (int e = 0; e < num_edges; ++e) {
            float *ab = g_bvh.e_aabb + (size_t)e * 6;
            int ea0 = edges[e * 2 + 0], ea1 = edges[e * 2 + 1];
            if (!valid_idx(ea0, num_verts) || !valid_idx(ea1, num_verts)) {
                ab[0] = 1.0f; ab[3] = -1.0f;
                continue;
            }
            const float *p0 = pos + (size_t)ea0 * 3;
            const float *p1 = pos + (size_t)ea1 * 3;
            if (!isfinite3(p0) || !isfinite3(p1)) {
                ab[0] = 1.0f; ab[3] = -1.0f;
                continue;
            }
            ab[0] = p0[0] < p1[0] ? p0[0] : p1[0]; ab[3] = p0[0] > p1[0] ? p0[0] : p1[0];
            ab[1] = p0[1] < p1[1] ? p0[1] : p1[1]; ab[4] = p0[1] > p1[1] ? p0[1] : p1[1];
            ab[2] = p0[2] < p1[2] ? p0[2] : p1[2]; ab[5] = p0[2] > p1[2] ? p0[2] : p1[2];
            float mx = 0.5f * (ab[0] + ab[3]);
            float my = 0.5f * (ab[1] + ab[4]);
            float mz = 0.5f * (ab[2] + ab[5]);
            if (mx < eb_mn[0]) eb_mn[0] = mx; if (mx > eb_mx[0]) eb_mx[0] = mx;
            if (my < eb_mn[1]) eb_mn[1] = my; if (my > eb_mx[1]) eb_mx[1] = my;
            if (mz < eb_mn[2]) eb_mn[2] = mz; if (mz > eb_mx[2]) eb_mx[2] = mz;
            valid_edges++;
        }

        if (valid_edges > 0) {
            float einv[3];
            for (int k = 0; k < 3; ++k) {
                float sp = eb_mx[k] - eb_mn[k];
                einv[k] = sp > 1e-12f ? (1.0f / sp) : 0.0f;
            }
            int ve = 0;
            for (int e = 0; e < num_edges; ++e) {
                const float *ab = g_bvh.e_aabb + (size_t)e * 6;
                if (ab[0] > ab[3]) continue;
                float mx = 0.5f * (ab[0] + ab[3]);
                float my = 0.5f * (ab[1] + ab[4]);
                float mz = 0.5f * (ab[2] + ab[5]);
                uint32_t code = morton3d_10((mx - eb_mn[0]) * einv[0],
                                            (my - eb_mn[1]) * einv[1],
                                            (mz - eb_mn[2]) * einv[2]);
                g_bvh.items[ve++] = ((uint64_t)code << 32) | (uint32_t)e;
            }
            radix_sort_morton_items(g_bvh.items, g_bvh.sort_tmp, valid_edges);
            int e_node_count = 0;
            bvh_build_edge_rec(g_bvh.items, g_bvh.e_aabb, 0, valid_edges, g_bvh.nodes, &e_node_count, (int)g_bvh.nodes_cap);

            int ee_chunks = (num_edges >= 256) ? max_bvh_chunks : 1;
            for (int c = 0; c < ee_chunks; ++c) {
                g_bvh.buckets[c].count = 0;
                g_bvh.buckets[c].overflow = 0;
            }
            EeBvhQueryCtx ee_ctx = {
                num_verts, pos, num_edges, edges, g_bvh.e_aabb,
                num_ee_filter, ee_filter, ee_ft,
                query_radius, r2_pad, compute_buckets, max_pairs, ee_chunks,
                g_bvh.items, g_bvh.nodes, g_bvh.buckets, deform_edges, include_self
            };
            int used_ee = nedo_parallel_chunks(ee_chunks, 1, ee_chunks, ee_bvh_query_chunk, &ee_ctx);
            int ee_n = 0, ee_overflow = 0;
            merge_pair_buckets(
                g_bvh.buckets, used_ee, max_pairs, compute_buckets,
                out_ee_a, out_ee_b, out_bucket_ends ? (out_bucket_ends + 16) : NULL,
                &ee_n, &ee_overflow
            );
            out_counts[1] = ee_n;
            out_counts[3] = ee_overflow;
        }
    }

    NEDO_UNLOCK(g_bvh_lock);
}

NEDO_EXPORT void nedo_detect_surface_contacts(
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
    int32_t *out_counts, /* [vt_count, ee_count, vt_overflow, ee_overflow] */
    int deform_verts,
    int deform_faces,
    int deform_edges,
    int include_self
) {
    nedo_detect_surface_contacts_bucketed(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        query_radius, max_pairs, out_vt_v, out_vt_f, out_ee_a, out_ee_b,
        out_counts, NULL, deform_verts, deform_faces, deform_edges, include_self
    );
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
    int32_t *out_counts
) {
    nedo_detect_surface_contacts(
        num_verts, pos, num_faces, faces, num_edges, edges,
        num_vt_filter, vt_filter, num_ee_filter, ee_filter,
        query_radius, max_pairs, out_vt_v, out_vt_f, out_ee_a, out_ee_b, out_counts,
        num_verts, num_faces, num_edges, 1
    );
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

static void cloth_contact_range(
    int num_verts, int num_faces, int num_edges,
    const float *NEDO_RESTRICT x, const float *NEDO_RESTRICT current,
    const int32_t *NEDO_RESTRICT faces, const int32_t *NEDO_RESTRICT edges,
    int vt_start, int vt_end, const int32_t *NEDO_RESTRICT vt_v, const int32_t *NEDO_RESTRICT vt_f,
    int ee_start, int ee_end, const int32_t *NEDO_RESTRICT ee_a, const int32_t *NEDO_RESTRICT ee_b,
    float radius, float r2, float k_over_r, float friction, float eps, float inv_eps, float edge_eps,
    float *NEDO_RESTRICT grad
) {
    for (int p = vt_start; p < vt_end; ++p) {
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

    for (int p = ee_start; p < ee_end; ++p) {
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

typedef struct {
    int num_verts, num_faces, num_edges;
    const float *x, *current;
    const int32_t *faces, *edges;
    int vt_count;
    const int32_t *vt_v, *vt_f;
    int ee_count;
    const int32_t *ee_a, *ee_b;
    float radius, r2, k_over_r, friction, eps, inv_eps, edge_eps;
    float *grad;
    float *scratch;
    int total_chunks;
} ClothContactCtx;

static void cloth_contact_chunk_worker(int cid, int s, int e, void *vctx) {
    const ClothContactCtx *ctx = (const ClothContactCtx *)vctx;
    const size_t n3 = (size_t)ctx->num_verts * 3;
    float *local_grad = (cid == 0) ? ctx->grad : (ctx->scratch + (size_t)(cid - 1) * n3);
    if (cid > 0) memset(local_grad, 0, n3 * sizeof(float));
    int vt_s = (int)(((int64_t)ctx->vt_count * (int64_t)s) / ctx->total_chunks);
    int vt_e = (int)(((int64_t)ctx->vt_count * (int64_t)e) / ctx->total_chunks);
    int ee_s = (int)(((int64_t)ctx->ee_count * (int64_t)s) / ctx->total_chunks);
    int ee_e = (int)(((int64_t)ctx->ee_count * (int64_t)e) / ctx->total_chunks);
    cloth_contact_range(
        ctx->num_verts, ctx->num_faces, ctx->num_edges,
        ctx->x, ctx->current, ctx->faces, ctx->edges,
        vt_s, vt_e, ctx->vt_v, ctx->vt_f,
        ee_s, ee_e, ctx->ee_a, ctx->ee_b,
        ctx->radius, ctx->r2, ctx->k_over_r, ctx->friction, ctx->eps, ctx->inv_eps, ctx->edge_eps,
        local_grad
    );
}

NEDO_EXPORT void nedo_cloth_contact_grad_bucketed(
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
    const float *reference,       /* nullable: snapshot reference for drift-bounded cutoff */
    const int32_t *bucket_ends,   /* nullable: [16 VT, 16 EE] */
    float bucket_radius,
    float *grad
) {
    if (num_verts <= 0 || !x || !current || !grad || stiffness <= 0.0f || radius <= 0.0f) return;

    int vt_lim = vt_count;
    int ee_lim = ee_count;
    if (reference && bucket_ends && bucket_radius > 0.0f && (vt_count + ee_count) > 64) {
        float max_d2 = 0.0f;
        float max_sc = 1.0f;
        float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX;
        float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX;
        int all_fin = 1;
        for (int i = 0; i < num_verts; ++i) {
            const float *xi = x + (size_t)i * 3;
            const float *ri = reference + (size_t)i * 3;
            float rx = xi[0] - ri[0], ry = xi[1] - ri[1], rz = xi[2] - ri[2];
            float d2 = rx * rx + ry * ry + rz * rz;
            float sc = fabsf(xi[0]);
            float ay = fabsf(xi[1]), az = fabsf(xi[2]);
            if (ay > sc) sc = ay;
            if (az > sc) sc = az;
            float sr = fabsf(ri[0]);
            float ry_a = fabsf(ri[1]), rz_a = fabsf(ri[2]);
            if (ry_a > sr) sr = ry_a;
            if (rz_a > sr) sr = rz_a;
            if (!isfinite(d2) || !isfinite(sc) || !isfinite(sr)) { all_fin = 0; break; }
            if (sr > sc) sc = sr;
            if (d2 > max_d2) max_d2 = d2;
            if (sc > max_sc) max_sc = sc;
            if (rx < lo0) lo0 = rx; if (rx > hi0) hi0 = rx;
            if (ry < lo1) lo1 = ry; if (ry > hi1) hi1 = ry;
            if (rz < lo2) lo2 = rz; if (rz > hi2) hi2 = rz;
        }
        if (all_fin) {
            float wx = hi0 - lo0, wy = hi1 - lo1, wz = hi2 - lo2;
            float w_rel = sqrtf(wx * wx + wy * wy + wz * wz);
            float d_bound = 2.0f * sqrtf(max_d2);
            if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
            float c_eps = 4.0f * 1.1920929e-7f * max_sc;
            if (c_eps < 1.0e-6f) c_eps = 1.0e-6f;
            float cutoff = (radius + d_bound) * 1.001f + 48.0f * c_eps + 1.0e-5f * max_sc;
            vt_lim = nedo_bucket_limit(bucket_ends, bucket_radius, 0, vt_count, cutoff);
            ee_lim = nedo_bucket_limit(bucket_ends, bucket_radius, 1, ee_count, cutoff);
        }
    }
    if (vt_lim <= 0 && ee_lim <= 0) return;

    float eps = friction_eps * dt;
    float inv_eps = 1.0f / (eps > 1e-12f ? eps : 1e-12f);
    float k_over_r = stiffness / (radius > 1e-8f ? radius : 1e-8f);
    float r2 = radius * radius;

    int chunks = nedo_detect_worker_count();
    if (chunks > NEDO_GRAD_MAX_CHUNKS) chunks = NEDO_GRAD_MAX_CHUNKS;
    if (vt_lim + ee_lim < 1024 || chunks <= 1) {
        cloth_contact_range(
            num_verts, num_faces, num_edges, x, current, faces, edges,
            0, vt_lim, vt_v, vt_f, 0, ee_lim, ee_a, ee_b,
            radius, r2, k_over_r, friction, eps, inv_eps, edge_eps, grad
        );
        return;
    }

    NEDO_LOCK(g_grad_lock);
    float *scratch = ensure_grad_scratch((size_t)(chunks - 1) * (size_t)num_verts * 3u);
    if (!scratch) {
        NEDO_UNLOCK(g_grad_lock);
        cloth_contact_range(
            num_verts, num_faces, num_edges, x, current, faces, edges,
            0, vt_lim, vt_v, vt_f, 0, ee_lim, ee_a, ee_b,
            radius, r2, k_over_r, friction, eps, inv_eps, edge_eps, grad
        );
        return;
    }
    ClothContactCtx ctx = {
        num_verts, num_faces, num_edges, x, current, faces, edges,
        vt_lim, vt_v, vt_f, ee_lim, ee_a, ee_b,
        radius, r2, k_over_r, friction, eps, inv_eps, edge_eps, grad, scratch, chunks
    };
    int used = nedo_parallel_chunks(chunks, 1, chunks, cloth_contact_chunk_worker, &ctx);
    if (used > 1) {
        GradReduceCtx rctx = { num_verts, used, grad, scratch };
        nedo_parallel_for(num_verts, 1024, grad_reduce_worker, &rctx);
    }
    NEDO_UNLOCK(g_grad_lock);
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
    nedo_cloth_contact_grad_bucketed(
        num_verts, num_faces, num_edges, x, current, faces, edges,
        vt_count, vt_v, vt_f, ee_count, ee_a, ee_b,
        radius, stiffness, friction, friction_eps, dt, edge_eps,
        NULL, NULL, 0.0f, grad
    );
}

#define DAT_SMALL_LEN_EPS 1.0e-9f
#define DAT_SEPARATION_EPS 1.0e-6f
#define DAT_FP32_EPS 1.1920929e-7f
#define DAT_ULP_FACTOR 4.0f
#define DAT_MARGIN_SCALE (1.0f / 0.94f)

static inline float dat_separation_eps(float scale) {
    float ulp = DAT_ULP_FACTOR * DAT_FP32_EPS * scale;
    return ulp > DAT_SEPARATION_EPS ? ulp : DAT_SEPARATION_EPS;
}

static inline float max_abs3(const float v[3]) {
    float ax = fabsf(v[0]), ay = fabsf(v[1]), az = fabsf(v[2]);
    float m = ax > ay ? ax : ay;
    return az > m ? az : m;
}

static inline float dat_pair_eps(
    const float a[3], const float b[3], const float c[3], const float d[3]
) {
    float s0 = max_abs3(a), s1 = max_abs3(b), s2 = max_abs3(c), s3 = max_abs3(d);
    float scale = 1.0f;
    if (s0 > scale) scale = s0;
    if (s1 > scale) scale = s1;
    if (s2 > scale) scale = s2;
    if (s3 > scale) scale = s3;
    return dat_separation_eps(scale);
}

static inline void dat_expand_box(
    const float lo[3], const float hi[3], float motion, float out_box[6]
) {
    float mlo = max_abs3(lo), mhi = max_abs3(hi);
    float scale = 1.0f;
    if (mlo > scale) scale = mlo;
    if (mhi > scale) scale = mhi;
    float ex = hi[0] - lo[0], ey = hi[1] - lo[1], ez = hi[2] - lo[2];
    float extent = ex > ey ? ex : ey;
    if (ez > extent) extent = ez;
    float pad = (motion + 24.0f * dat_separation_eps(scale) + 0.01f * extent) * DAT_MARGIN_SCALE
                + 1.0e-5f * scale;
    out_box[0] = lo[0] - pad; out_box[1] = lo[1] - pad; out_box[2] = lo[2] - pad;
    out_box[3] = hi[0] + pad; out_box[4] = hi[1] + pad; out_box[5] = hi[2] + pad;
}

static inline int dat_aabbs_separated(const float a[6], const float b[6]) {
    return (a[3] < b[0] || b[3] < a[0]
         || a[4] < b[1] || b[4] < a[1]
         || a[5] < b[2] || b[5] < a[2]);
}

static inline int dat_certify_separator(
    const float raw_n[3],
    const float *pos_verts[3], int pos_n,
    const float *neg_verts[3], int neg_n,
    float out_n[3], float out_support[3], float *out_gap
) {
    float len = sqrtf(dot3(raw_n, raw_n));
    if (len <= DAT_SMALL_LEN_EPS) {
        out_n[0] = 0.0f; out_n[1] = 0.0f; out_n[2] = 0.0f;
        out_support[0] = neg_verts[0][0]; out_support[1] = neg_verts[0][1]; out_support[2] = neg_verts[0][2];
        *out_gap = 0.0f;
        return 0;
    }
    float inv_len = 1.0f / len;
    float n[3] = { raw_n[0] * inv_len, raw_n[1] * inv_len, raw_n[2] * inv_len };
    const float *origin = neg_verts[0];

    float rel0[3] = {
        pos_verts[0][0] - origin[0],
        pos_verts[0][1] - origin[1],
        pos_verts[0][2] - origin[2]
    };
    float pos_min = dot3(n, rel0);
    for (int i = 1; i < pos_n; ++i) {
        float rel[3] = {
            pos_verts[i][0] - origin[0],
            pos_verts[i][1] - origin[1],
            pos_verts[i][2] - origin[2]
        };
        float proj = dot3(n, rel);
        if (proj < pos_min) pos_min = proj;
    }

    const float *neg_support = neg_verts[0];
    float neg_max = 0.0f;
    for (int i = 1; i < neg_n; ++i) {
        const float *v = neg_verts[i];
        float rel[3] = { v[0] - origin[0], v[1] - origin[1], v[2] - origin[2] };
        float proj = dot3(n, rel);
        if (proj > neg_max) {
            neg_max = proj;
            neg_support = v;
        }
    }

    float gap = pos_min - neg_max;
    out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
    out_support[0] = neg_support[0]; out_support[1] = neg_support[1]; out_support[2] = neg_support[2];
    *out_gap = gap;
    return gap > 0.0f;
}

static inline int dat_certify_unoriented(
    const float axis[3],
    const float *pos_verts[3], int pos_n,
    const float *neg_verts[3], int neg_n,
    float out_n[3], float out_support[3], float *out_gap
) {
    if (dat_certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n, out_n, out_support, out_gap)) {
        return 1;
    }
    float neg_axis[3] = { -axis[0], -axis[1], -axis[2] };
    return dat_certify_separator(neg_axis, pos_verts, pos_n, neg_verts, neg_n, out_n, out_support, out_gap);
}

static inline void dat_feature_cross(const float u[3], const float v[3], float out[3]) {
    float u2 = dot3(u, u), v2 = dot3(v, v);
    if (u2 <= DAT_SMALL_LEN_EPS * DAT_SMALL_LEN_EPS || v2 <= DAT_SMALL_LEN_EPS * DAT_SMALL_LEN_EPS) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        return;
    }
    float c[3];
    cross3(u, v, c);
    float c2 = dot3(c, c);
    if (c2 <= 1.0e-8f * u2 * v2) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        return;
    }
    float inv = 1.0f / sqrtf(c2);
    out[0] = c[0] * inv; out[1] = c[1] * inv; out[2] = c[2] * inv;
}

static inline void dat_closest_on_segment(
    const float p[3], const float a[3], const float b[3], float out[3]
) {
    float d[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float d2 = dot3(d, d);
    if (d2 <= DAT_SMALL_LEN_EPS * DAT_SMALL_LEN_EPS) {
        out[0] = a[0]; out[1] = a[1]; out[2] = a[2];
        return;
    }
    float pa[3] = { p[0] - a[0], p[1] - a[1], p[2] - a[2] };
    float pb[3] = { p[0] - b[0], p[1] - b[1], p[2] - b[2] };
    if (dot3(pa, pa) <= dot3(pb, pb)) {
        float t = clampf(dot3(pa, d) / d2, 0.0f, 1.0f);
        out[0] = a[0] + t * d[0];
        out[1] = a[1] + t * d[1];
        out[2] = a[2] + t * d[2];
    } else {
        float neg_d[3] = { -d[0], -d[1], -d[2] };
        float t = clampf(dot3(pb, neg_d) / d2, 0.0f, 1.0f);
        out[0] = b[0] - t * d[0];
        out[1] = b[1] - t * d[1];
        out[2] = b[2] - t * d[2];
    }
}

static inline float dat_vt_separator(
    const float v[3], const float a[3], const float b[3], const float c[3], float eps,
    float out_n[3], float out_support[3]
) {
    const float *pos_verts[3] = { v, v, v };
    const float *neg_verts[3] = { a, b, c };
    float cl[3], bary[3];
    tri_closest_point(a, b, c, v, cl, bary);
    float axis0[3] = { v[0] - cl[0], v[1] - cl[1], v[2] - cl[2] };

    float best_n[3], best_support[3], best_gap = 0.0f;
    int valid = dat_certify_unoriented(axis0, pos_verts, 1, neg_verts, 3, best_n, best_support, &best_gap);
    if (valid && best_gap >= 2.0f * eps) {
        out_n[0] = best_n[0]; out_n[1] = best_n[1]; out_n[2] = best_n[2];
        out_support[0] = best_support[0]; out_support[1] = best_support[1]; out_support[2] = best_support[2];
        return best_gap;
    }
    if (!valid) {
        best_n[0] = 0.0f; best_n[1] = 0.0f; best_n[2] = 0.0f;
        best_support[0] = a[0]; best_support[1] = a[1]; best_support[2] = a[2];
        best_gap = 0.0f;
    }

    float ba[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float ca[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float cb[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
    float face_n[3];
    dat_feature_cross(ba, ca, face_n);
    for (int i = 0; i < 4; ++i) {
        float axis[3];
        if (i == 0) {
            axis[0] = face_n[0]; axis[1] = face_n[1]; axis[2] = face_n[2];
        } else if (i == 1) {
            cross3(face_n, ba, axis);
        } else if (i == 2) {
            cross3(face_n, ca, axis);
        } else {
            cross3(face_n, cb, axis);
        }
        float n[3], sup[3], gap = 0.0f;
        if (dat_certify_unoriented(axis, pos_verts, 1, neg_verts, 3, n, sup, &gap) && gap > best_gap) {
            best_n[0] = n[0]; best_n[1] = n[1]; best_n[2] = n[2];
            best_support[0] = sup[0]; best_support[1] = sup[1]; best_support[2] = sup[2];
            best_gap = gap;
        }
    }
    out_n[0] = best_n[0]; out_n[1] = best_n[1]; out_n[2] = best_n[2];
    out_support[0] = best_support[0]; out_support[1] = best_support[1]; out_support[2] = best_support[2];
    return best_gap;
}

static inline float dat_ee_separator(
    const float a0[3], const float a1[3], const float b0[3], const float b1[3], float eps,
    float out_n[3], float out_support[3]
) {
    const float *pos_verts[3] = { a0, a1, a0 };
    const float *neg_verts[3] = { b0, b1, b0 };
    float da[3] = { a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2] };
    float db[3] = { b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2] };
    float s, t;
    edge_edge_closest_st(a0, a1, b0, b1, 1.0e-12f, &s, &t);
    float axis0[3] = {
        (a0[0] + s * da[0]) - (b0[0] + t * db[0]),
        (a0[1] + s * da[1]) - (b0[1] + t * db[1]),
        (a0[2] + s * da[2]) - (b0[2] + t * db[2])
    };

    float best_n[3], best_support[3], best_gap = 0.0f;
    int valid = dat_certify_unoriented(axis0, pos_verts, 2, neg_verts, 2, best_n, best_support, &best_gap);
    if (valid && best_gap >= 2.0f * eps) {
        out_n[0] = best_n[0]; out_n[1] = best_n[1]; out_n[2] = best_n[2];
        out_support[0] = best_support[0]; out_support[1] = best_support[1]; out_support[2] = best_support[2];
        return best_gap;
    }
    if (!valid) {
        best_n[0] = 0.0f; best_n[1] = 0.0f; best_n[2] = 0.0f;
        best_support[0] = b0[0]; best_support[1] = b0[1]; best_support[2] = b0[2];
        best_gap = 0.0f;
    }

    float da2 = dot3(da, da), db2 = dot3(db, db);
    float cross_axis[3];
    dat_feature_cross(db, da, cross_axis);
    for (int i = 1; i < 8; ++i) {
        float axis[3] = { cross_axis[0], cross_axis[1], cross_axis[2] };
        float cl[3];
        if (i == 2) {
            dat_closest_on_segment(a0, b0, b1, cl);
            axis[0] = a0[0] - cl[0]; axis[1] = a0[1] - cl[1]; axis[2] = a0[2] - cl[2];
        } else if (i == 3) {
            dat_closest_on_segment(a1, b0, b1, cl);
            axis[0] = a1[0] - cl[0]; axis[1] = a1[1] - cl[1]; axis[2] = a1[2] - cl[2];
        } else if (i == 4) {
            dat_closest_on_segment(b0, a0, a1, cl);
            axis[0] = cl[0] - b0[0]; axis[1] = cl[1] - b0[1]; axis[2] = cl[2] - b0[2];
        } else if (i == 5) {
            dat_closest_on_segment(b1, a0, a1, cl);
            axis[0] = cl[0] - b1[0]; axis[1] = cl[1] - b1[1]; axis[2] = cl[2] - b1[2];
        } else if (i == 6) {
            if (da2 > DAT_SMALL_LEN_EPS * DAT_SMALL_LEN_EPS) {
                float proj = dot3(axis0, da) / da2;
                axis[0] = axis0[0] - proj * da[0];
                axis[1] = axis0[1] - proj * da[1];
                axis[2] = axis0[2] - proj * da[2];
            } else {
                axis[0] = 0.0f; axis[1] = 0.0f; axis[2] = 0.0f;
            }
        } else if (i == 7) {
            if (db2 > DAT_SMALL_LEN_EPS * DAT_SMALL_LEN_EPS) {
                float proj = dot3(axis0, db) / db2;
                axis[0] = axis0[0] - proj * db[0];
                axis[1] = axis0[1] - proj * db[1];
                axis[2] = axis0[2] - proj * db[2];
            } else {
                axis[0] = 0.0f; axis[1] = 0.0f; axis[2] = 0.0f;
            }
        }
        float n[3], sup[3], gap = 0.0f;
        if (dat_certify_unoriented(axis, pos_verts, 2, neg_verts, 2, n, sup, &gap) && gap > best_gap) {
            best_n[0] = n[0]; best_n[1] = n[1]; best_n[2] = n[2];
            best_support[0] = sup[0]; best_support[1] = sup[1]; best_support[2] = sup[2];
            best_gap = gap;
        }
    }
    out_n[0] = best_n[0]; out_n[1] = best_n[1]; out_n[2] = best_n[2];
    out_support[0] = best_support[0]; out_support[1] = best_support[1]; out_support[2] = best_support[2];
    return best_gap;
}

static inline void dat_division_plane(
    const float n[3], const float neg_support[3], float gap,
    float pos_app, float neg_app, float eps, float out_plane[3]
) {
    float ratio = 0.5f;
    if (gap >= 2.0f * eps) {
        float total = pos_app + neg_app;
        if (total > 0.0f) ratio = neg_app / total;
        float lo = eps / gap;
        if (lo < 0.05f) lo = 0.05f;
        ratio = clampf(ratio, lo, 1.0f - lo);
    }
    float off = ratio * gap;
    out_plane[0] = neg_support[0] + off * n[0];
    out_plane[1] = neg_support[1] + off * n[1];
    out_plane[2] = neg_support[2] + off * n[2];
}

static inline void dat_clip_vertex(
    int id, const float pos[3], const float dvec[3],
    const float n[3], const float plane[3], float sign,
    float gamma, float eps, float *fractions
) {
    float nn[3] = { sign * n[0], sign * n[1], sign * n[2] };
    float rel[3] = { pos[0] - plane[0], pos[1] - plane[1], pos[2] - plane[2] };
    float s0 = dot3(nn, rel) - eps;
    float s1 = s0 + dot3(nn, dvec);
    if (s0 < 0.0f) {
        if (s1 < s0) fractions[id] = 0.0f;
        return;
    }
    if (s1 >= 0.0f) return;
    float denom = s0 - s1;
    float t = clampf(s0 / (denom > 1e-30f ? denom : 1e-30f) * gamma, 0.0f, 1.0f);
    if (t < fractions[id]) fractions[id] = t;
}

static NedoLock g_dat_lock = NEDO_LOCK_INIT;
static float *g_dat_scratch = NULL;
static size_t g_dat_scratch_cap = 0;

static float *ensure_dat_scratch(size_t floats_needed) {
    if (floats_needed > (SIZE_MAX / sizeof(float)) / 2u) return NULL;
    if (floats_needed > g_dat_scratch_cap) {
        size_t new_cap = floats_needed + (floats_needed >> 2) + 4096;
        float *p = (float *)realloc(g_dat_scratch, new_cap * sizeof(float));
        if (!p) return NULL;
        g_dat_scratch = p;
        g_dat_scratch_cap = new_cap;
    }
    return g_dat_scratch;
}

typedef struct {
    float max_d2;
    float max_s2;
    float max_sc;
    float lo[3];
    float hi[3];
    int all_fin;
} DatStatsChunk;

typedef struct {
    const float *NEDO_RESTRICT reference;
    const float *NEDO_RESTRICT proposed;
    const float *NEDO_RESTRICT current;
    float *NEDO_RESTRICT disp;
    float *NEDO_RESTRICT frac0;
    float *NEDO_RESTRICT v_bounds;
    DatStatsChunk stats[NEDO_GRAD_MAX_CHUNKS];
} DatInitCtx;

static void dat_init_chunk_worker(int cid, int s, int e, void *vctx) {
    DatInitCtx *ctx = (DatInitCtx *)vctx;
    const float *NEDO_RESTRICT reference = ctx->reference;
    const float *NEDO_RESTRICT proposed = ctx->proposed;
    const float *NEDO_RESTRICT current = ctx->current;
    float *NEDO_RESTRICT disp = ctx->disp;
    float *NEDO_RESTRICT frac0 = ctx->frac0;
    float *NEDO_RESTRICT v_bounds = ctx->v_bounds;
    float max_d2 = 0.0f, max_s2 = 0.0f, max_sc = 1.0f;
    float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX;
    int all_fin = 1;
    for (int i = s; i < e; ++i) {
        const float *p = current + (size_t)i * 3;
        const float *q = proposed + (size_t)i * 3;
        const float *r = reference + (size_t)i * 3;
        float d[3] = { q[0] - p[0], q[1] - p[1], q[2] - p[2] };
        disp[i * 3 + 0] = d[0];
        disp[i * 3 + 1] = d[1];
        disp[i * 3 + 2] = d[2];
        frac0[i] = 1.0f;
        float s2 = dot3(d, d);
        dat_expand_box(p, p, sqrtf(s2), v_bounds + (size_t)i * 6);
        float rx = p[0] - r[0], ry = p[1] - r[1], rz = p[2] - r[2];
        float d2 = rx * rx + ry * ry + rz * rz;
        float sc = max_abs3(p);
        float sr = max_abs3(r);
        float sq = max_abs3(q);
        if (!isfinite(s2) || !isfinite(d2) || !isfinite(sc) || !isfinite(sr) || !isfinite(sq)) {
            all_fin = 0;
        } else {
            if (sr > sc) sc = sr;
            if (sq > sc) sc = sq;
            if (d2 > max_d2) max_d2 = d2;
            if (s2 > max_s2) max_s2 = s2;
            if (sc > max_sc) max_sc = sc;
            if (rx < lo0) lo0 = rx; if (rx > hi0) hi0 = rx;
            if (ry < lo1) lo1 = ry; if (ry > hi1) hi1 = ry;
            if (rz < lo2) lo2 = rz; if (rz > hi2) hi2 = rz;
        }
    }
    DatStatsChunk *st = &ctx->stats[cid];
    st->max_d2 = max_d2;
    st->max_s2 = max_s2;
    st->max_sc = max_sc;
    st->lo[0] = lo0; st->lo[1] = lo1; st->lo[2] = lo2;
    st->hi[0] = hi0; st->hi[1] = hi1; st->hi[2] = hi2;
    st->all_fin = all_fin;
}

typedef struct {
    int N;
    int num_faces;
    int num_edges;
    const float *NEDO_RESTRICT current;
    const float *NEDO_RESTRICT disp;
    const int32_t *NEDO_RESTRICT faces;
    const int32_t *NEDO_RESTRICT edges;
    float *NEDO_RESTRICT f_bounds;
    float *NEDO_RESTRICT e_bounds;
} DatPrimBoundsCtx;

static void dat_prim_bounds_worker(int s, int e, void *vctx) {
    const DatPrimBoundsCtx *ctx = (const DatPrimBoundsCtx *)vctx;
    const int N = ctx->N;
    const int num_faces = ctx->num_faces;
    const int num_edges = ctx->num_edges;
    const float *NEDO_RESTRICT current = ctx->current;
    const float *NEDO_RESTRICT disp = ctx->disp;
    const int32_t *NEDO_RESTRICT faces = ctx->faces;
    const int32_t *NEDO_RESTRICT edges = ctx->edges;
    float *NEDO_RESTRICT f_bounds = ctx->f_bounds;
    float *NEDO_RESTRICT e_bounds = ctx->e_bounds;

    for (int idx = s; idx < e; ++idx) {
        if (f_bounds && idx < num_faces) {
            float *out = f_bounds + (size_t)idx * 6;
            int a = faces[idx * 3 + 0], b = faces[idx * 3 + 1], c = faces[idx * 3 + 2];
            if (valid_idx(a, N) && valid_idx(b, N) && valid_idx(c, N)) {
                const float *pa = current + (size_t)a * 3;
                const float *pb = current + (size_t)b * 3;
                const float *pc = current + (size_t)c * 3;
                float lo[3] = {
                    pa[0] < pb[0] ? (pa[0] < pc[0] ? pa[0] : pc[0]) : (pb[0] < pc[0] ? pb[0] : pc[0]),
                    pa[1] < pb[1] ? (pa[1] < pc[1] ? pa[1] : pc[1]) : (pb[1] < pc[1] ? pb[1] : pc[1]),
                    pa[2] < pb[2] ? (pa[2] < pc[2] ? pa[2] : pc[2]) : (pb[2] < pc[2] ? pb[2] : pc[2])
                };
                float hi[3] = {
                    pa[0] > pb[0] ? (pa[0] > pc[0] ? pa[0] : pc[0]) : (pb[0] > pc[0] ? pb[0] : pc[0]),
                    pa[1] > pb[1] ? (pa[1] > pc[1] ? pa[1] : pc[1]) : (pb[1] > pc[1] ? pb[1] : pc[1]),
                    pa[2] > pb[2] ? (pa[2] > pc[2] ? pa[2] : pc[2]) : (pb[2] > pc[2] ? pb[2] : pc[2])
                };
                float m2a = dot3(disp + (size_t)a * 3, disp + (size_t)a * 3);
                float m2b = dot3(disp + (size_t)b * 3, disp + (size_t)b * 3);
                float m2c = dot3(disp + (size_t)c * 3, disp + (size_t)c * 3);
                float m2 = m2a > m2b ? m2a : m2b;
                if (m2c > m2) m2 = m2c;
                dat_expand_box(lo, hi, sqrtf(m2), out);
            } else {
                out[0] = 1.0f; out[1] = 1.0f; out[2] = 1.0f;
                out[3] = -1.0f; out[4] = -1.0f; out[5] = -1.0f;
            }
        }
        if (e_bounds && idx < num_edges) {
            float *out = e_bounds + (size_t)idx * 6;
            int ea = edges[idx * 2 + 0], eb = edges[idx * 2 + 1];
            if (valid_idx(ea, N) && valid_idx(eb, N)) {
                const float *pa = current + (size_t)ea * 3;
                const float *pb = current + (size_t)eb * 3;
                float lo[3] = {
                    pa[0] < pb[0] ? pa[0] : pb[0],
                    pa[1] < pb[1] ? pa[1] : pb[1],
                    pa[2] < pb[2] ? pa[2] : pb[2]
                };
                float hi[3] = {
                    pa[0] > pb[0] ? pa[0] : pb[0],
                    pa[1] > pb[1] ? pa[1] : pb[1],
                    pa[2] > pb[2] ? pa[2] : pb[2]
                };
                float m2a = dot3(disp + (size_t)ea * 3, disp + (size_t)ea * 3);
                float m2b = dot3(disp + (size_t)eb * 3, disp + (size_t)eb * 3);
                float m2 = m2a > m2b ? m2a : m2b;
                dat_expand_box(lo, hi, sqrtf(m2), out);
            } else {
                out[0] = 1.0f; out[1] = 1.0f; out[2] = 1.0f;
                out[3] = -1.0f; out[4] = -1.0f; out[5] = -1.0f;
            }
        }
    }
}

static void dat_clip_range(
    int N, int num_faces, int num_edges,
    const float *NEDO_RESTRICT current, const float *NEDO_RESTRICT disp,
    const float *NEDO_RESTRICT v_bounds, const float *NEDO_RESTRICT f_bounds, const float *NEDO_RESTRICT e_bounds,
    const int32_t *NEDO_RESTRICT faces, const int32_t *NEDO_RESTRICT edges,
    int vt_s, int vt_e, const int32_t *NEDO_RESTRICT vt_v, const int32_t *NEDO_RESTRICT vt_f,
    int ee_s, int ee_e, const int32_t *NEDO_RESTRICT ee_a, const int32_t *NEDO_RESTRICT ee_b,
    float gamma, float *NEDO_RESTRICT frac
) {
    if (f_bounds && faces && vt_v && vt_f) {
        for (int p = vt_s; p < vt_e; ++p) {
            int v = vt_v[p], f = vt_f[p];
            if (!valid_idx(v, N) || !valid_idx(f, num_faces)) continue;
            if (dat_aabbs_separated(v_bounds + (size_t)v * 6, f_bounds + (size_t)f * 6)) continue;
            int f0 = faces[f * 3 + 0], f1 = faces[f * 3 + 1], f2 = faces[f * 3 + 2];
            if (!valid_idx(f0, N) || !valid_idx(f1, N) || !valid_idx(f2, N)) continue;
            const float *dv = disp + (size_t)v * 3;
            const float *d0 = disp + (size_t)f0 * 3, *d1 = disp + (size_t)f1 * 3, *d2 = disp + (size_t)f2 * 3;
            if (dot3(dv, dv) == 0.0f && dot3(d0, d0) == 0.0f &&
                dot3(d1, d1) == 0.0f && dot3(d2, d2) == 0.0f) continue;

            const float *pv = current + (size_t)v * 3;
            const float *p0 = current + (size_t)f0 * 3, *p1 = current + (size_t)f1 * 3, *p2 = current + (size_t)f2 * 3;
            float eps = dat_pair_eps(pv, p0, p1, p2);
            float n[3], support[3];
            float gap = dat_vt_separator(pv, p0, p1, p2, eps, n, support);
            if (gap <= 0.0f) continue;

            float v_app = -dot3(n, dv); if (v_app < 0.0f) v_app = 0.0f;
            float t0 = dot3(n, d0), t1 = dot3(n, d1), t2 = dot3(n, d2);
            float t_app = t0 > t1 ? t0 : t1; if (t2 > t_app) t_app = t2; if (t_app < 0.0f) t_app = 0.0f;
            float plane[3];
            dat_division_plane(n, support, gap, v_app, t_app, eps, plane);

            dat_clip_vertex(v,  pv, dv, n, plane,  1.0f, gamma, eps, frac);
            dat_clip_vertex(f0, p0, d0, n, plane, -1.0f, gamma, eps, frac);
            dat_clip_vertex(f1, p1, d1, n, plane, -1.0f, gamma, eps, frac);
            dat_clip_vertex(f2, p2, d2, n, plane, -1.0f, gamma, eps, frac);
        }
    }

    if (e_bounds && edges && ee_a && ee_b) {
        for (int p = ee_s; p < ee_e; ++p) {
            int ea = ee_a[p], eb = ee_b[p];
            if (!valid_idx(ea, num_edges) || !valid_idx(eb, num_edges)) continue;
            if (dat_aabbs_separated(e_bounds + (size_t)ea * 6, e_bounds + (size_t)eb * 6)) continue;
            int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
            int j0 = edges[eb * 2 + 0], j1 = edges[eb * 2 + 1];
            if (!valid_idx(i0, N) || !valid_idx(i1, N) ||
                !valid_idx(j0, N) || !valid_idx(j1, N)) continue;
            const float *da0 = disp + (size_t)i0 * 3, *da1 = disp + (size_t)i1 * 3;
            const float *db0 = disp + (size_t)j0 * 3, *db1 = disp + (size_t)j1 * 3;
            if (dot3(da0, da0) == 0.0f && dot3(da1, da1) == 0.0f &&
                dot3(db0, db0) == 0.0f && dot3(db1, db1) == 0.0f) continue;

            const float *pa0 = current + (size_t)i0 * 3, *pa1 = current + (size_t)i1 * 3;
            const float *pb0 = current + (size_t)j0 * 3, *pb1 = current + (size_t)j1 * 3;
            float eps = dat_pair_eps(pa0, pa1, pb0, pb1);
            float n[3], support[3];
            float gap = dat_ee_separator(pa0, pa1, pb0, pb1, eps, n, support);
            if (gap <= 0.0f) continue;

            float a0a = -dot3(n, da0), a1a = -dot3(n, da1);
            float a_app = a0a > a1a ? a0a : a1a; if (a_app < 0.0f) a_app = 0.0f;
            float b0a = dot3(n, db0), b1a = dot3(n, db1);
            float b_app = b0a > b1a ? b0a : b1a; if (b_app < 0.0f) b_app = 0.0f;
            float plane[3];
            dat_division_plane(n, support, gap, a_app, b_app, eps, plane);

            dat_clip_vertex(i0, pa0, da0, n, plane,  1.0f, gamma, eps, frac);
            dat_clip_vertex(i1, pa1, da1, n, plane,  1.0f, gamma, eps, frac);
            dat_clip_vertex(j0, pb0, db0, n, plane, -1.0f, gamma, eps, frac);
            dat_clip_vertex(j1, pb1, db1, n, plane, -1.0f, gamma, eps, frac);
        }
    }
}

typedef struct {
    int N, num_faces, num_edges;
    const float *current, *disp;
    const float *v_bounds, *f_bounds, *e_bounds;
    const int32_t *faces, *edges;
    int vt_count;
    const int32_t *vt_v, *vt_f;
    int ee_count;
    const int32_t *ee_a, *ee_b;
    float gamma;
    float *frac_all;
    int total_chunks;
} DatClipCtx;

static void dat_clip_chunk_worker(int cid, int s, int e, void *vctx) {
    const DatClipCtx *ctx = (const DatClipCtx *)vctx;
    float *local_frac = ctx->frac_all + (size_t)cid * (size_t)ctx->N;
    if (cid > 0) {
        for (int i = 0; i < ctx->N; ++i) local_frac[i] = 1.0f;
    }
    int vt_s = (int)(((int64_t)ctx->vt_count * (int64_t)s) / ctx->total_chunks);
    int vt_e = (int)(((int64_t)ctx->vt_count * (int64_t)e) / ctx->total_chunks);
    int ee_s = (int)(((int64_t)ctx->ee_count * (int64_t)s) / ctx->total_chunks);
    int ee_e = (int)(((int64_t)ctx->ee_count * (int64_t)e) / ctx->total_chunks);
    dat_clip_range(
        ctx->N, ctx->num_faces, ctx->num_edges,
        ctx->current, ctx->disp, ctx->v_bounds, ctx->f_bounds, ctx->e_bounds,
        ctx->faces, ctx->edges,
        vt_s, vt_e, ctx->vt_v, ctx->vt_f,
        ee_s, ee_e, ctx->ee_a, ctx->ee_b,
        ctx->gamma, local_frac
    );
}

typedef struct {
    int N;
    int used_chunks;
    const float *NEDO_RESTRICT reference;
    const float *NEDO_RESTRICT current;
    const float *NEDO_RESTRICT disp;
    const float *NEDO_RESTRICT frac_all;
    float r2;
    float refresh_lim;
    float *NEDO_RESTRICT out_positions;
    int refresh_flags[NEDO_GRAD_MAX_CHUNKS];
} DatFinalCtx;

static void dat_final_chunk_worker(int cid, int s, int e, void *vctx) {
    DatFinalCtx *ctx = (DatFinalCtx *)vctx;
    const int N = ctx->N;
    const int used_chunks = ctx->used_chunks;
    const float *NEDO_RESTRICT reference = ctx->reference;
    const float *NEDO_RESTRICT current = ctx->current;
    const float *NEDO_RESTRICT disp = ctx->disp;
    const float *NEDO_RESTRICT frac_all = ctx->frac_all;
    float *NEDO_RESTRICT out_positions = ctx->out_positions;
    const float r2 = ctx->r2;
    const float refresh_lim = ctx->refresh_lim;
    int local_refresh = 0;

    for (int i = s; i < e; ++i) {
        float f_i = frac_all[i];
        for (int c = 1; c < used_chunks; ++c) {
            float fc = frac_all[(size_t)c * (size_t)N + i];
            if (fc < f_i) f_i = fc;
        }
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
        if (!local_refresh) {
            float rx = px - reference[i * 3 + 0];
            float ry = py - reference[i * 3 + 1];
            float rz = pz - reference[i * 3 + 2];
            if (budget < 1.0f || sqrtf(rx * rx + ry * ry + rz * rz) >= refresh_lim) {
                local_refresh = 1;
            }
        }
    }
    ctx->refresh_flags[cid] = local_refresh;
}

NEDO_EXPORT int nedo_dat_project_bucketed(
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
    const int32_t *bucket_ends, /* nullable: [16 VT, 16 EE] */
    float bucket_radius,
    float *out_positions
) {
    if (N <= 0 || !reference || !proposed || !current || !out_positions) return 0;

    int chunks = nedo_detect_worker_count();
    if (chunks > NEDO_GRAD_MAX_CHUNKS) chunks = NEDO_GRAD_MAX_CHUNKS;
    int do_par = (vt_count + ee_count >= 1024 && chunks > 1);
    int n_frac_slices = do_par ? chunks : 1;

    int nf_bounds = (vt_count > 0 && num_faces > 0 && faces != NULL) ? num_faces : 0;
    int ne_bounds = (ee_count > 0 && num_edges > 0 && edges != NULL) ? num_edges : 0;
    size_t need_floats =
        (size_t)N * (size_t)(3 + n_frac_slices)
        + (size_t)N * 6u
        + (size_t)nf_bounds * 6u
        + (size_t)ne_bounds * 6u;

    NEDO_LOCK(g_dat_lock);
    float *buf = ensure_dat_scratch(need_floats);
    if (!buf) {
        NEDO_UNLOCK(g_dat_lock);
        memcpy(out_positions, proposed, (size_t)N * 3u * sizeof(float));
        return 0;
    }
    float *disp = buf;
    float *frac_all = buf + (size_t)N * 3u;
    float *v_bounds = frac_all + (size_t)N * (size_t)n_frac_slices;
    float *f_bounds = nf_bounds > 0 ? (v_bounds + (size_t)N * 6u) : NULL;
    float *e_bounds = ne_bounds > 0
        ? ((f_bounds ? f_bounds + (size_t)nf_bounds * 6u : v_bounds + (size_t)N * 6u))
        : NULL;

    DatInitCtx ictx;
    ictx.reference = reference;
    ictx.proposed = proposed;
    ictx.current = current;
    ictx.disp = disp;
    ictx.frac0 = frac_all;
    ictx.v_bounds = v_bounds;
    int used_init = nedo_parallel_chunks(N, 2048, NEDO_GRAD_MAX_CHUNKS, dat_init_chunk_worker, &ictx);

    float max_d2 = 0.0f, max_s2 = 0.0f, max_sc = 1.0f;
    float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX;
    int all_fin = 1;
    for (int c = 0; c < used_init; ++c) {
        const DatStatsChunk *st = &ictx.stats[c];
        if (!st->all_fin) { all_fin = 0; break; }
        if (st->max_d2 > max_d2) max_d2 = st->max_d2;
        if (st->max_s2 > max_s2) max_s2 = st->max_s2;
        if (st->max_sc > max_sc) max_sc = st->max_sc;
        if (st->lo[0] < lo0) lo0 = st->lo[0]; if (st->hi[0] > hi0) hi0 = st->hi[0];
        if (st->lo[1] < lo1) lo1 = st->lo[1]; if (st->hi[1] > hi1) hi1 = st->hi[1];
        if (st->lo[2] < lo2) lo2 = st->lo[2]; if (st->hi[2] > hi2) hi2 = st->hi[2];
    }

    int vt_lim = vt_count;
    int ee_lim = ee_count;
    if (all_fin && max_s2 == 0.0f) {
        vt_lim = 0;
        ee_lim = 0;
    } else if (all_fin && bucket_ends && bucket_radius > 0.0f && (vt_count + ee_count) > 64) {
        float wx = hi0 - lo0, wy = hi1 - lo1, wz = hi2 - lo2;
        float w_rel = sqrtf(wx * wx + wy * wy + wz * wz);
        float d_bound = 2.0f * sqrtf(max_d2);
        if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
        float s_max = sqrtf(max_s2);
        float c_eps = dat_separation_eps(max_sc);
        float cutoff = (d_bound + 2.0f * s_max) * 1.001f + 68.0f * c_eps + 1.0e-5f * max_sc;
        vt_lim = nedo_bucket_limit(bucket_ends, bucket_radius, 0, vt_count, cutoff);
        ee_lim = nedo_bucket_limit(bucket_ends, bucket_radius, 1, ee_count, cutoff);
    }

    int run_nf = (vt_lim > 0) ? nf_bounds : 0;
    int run_ne = (ee_lim > 0) ? ne_bounds : 0;
    int max_prims = run_nf > run_ne ? run_nf : run_ne;
    if (max_prims > 0) {
        DatPrimBoundsCtx bctx = {
            N, run_nf, run_ne, current, disp, faces, edges,
            run_nf > 0 ? f_bounds : NULL,
            run_ne > 0 ? e_bounds : NULL
        };
        nedo_parallel_for(max_prims, 2048, dat_prim_bounds_worker, &bctx);
    }

    int used_clip = 1;
    if (vt_lim > 0 || ee_lim > 0) {
        int do_par_clip = (vt_lim + ee_lim >= 1024 && chunks > 1 && do_par);
        if (do_par_clip) {
            DatClipCtx cctx = {
                N, num_faces, num_edges, current, disp, v_bounds,
                run_nf > 0 ? f_bounds : NULL, run_ne > 0 ? e_bounds : NULL,
                faces, edges, vt_lim, vt_v, vt_f, ee_lim, ee_a, ee_b,
                gamma, frac_all, chunks
            };
            used_clip = nedo_parallel_chunks(chunks, 1, chunks, dat_clip_chunk_worker, &cctx);
        } else {
            dat_clip_range(
                N, num_faces, num_edges, current, disp, v_bounds,
                run_nf > 0 ? f_bounds : NULL, run_ne > 0 ? e_bounds : NULL,
                faces, edges, 0, vt_lim, vt_v, vt_f, 0, ee_lim, ee_a, ee_b,
                gamma, frac_all
            );
        }
    }

    float radius = gamma * query_radius * 0.5f;
    DatFinalCtx fctx;
    fctx.N = N;
    fctx.used_chunks = used_clip;
    fctx.reference = reference;
    fctx.current = current;
    fctx.disp = disp;
    fctx.frac_all = frac_all;
    fctx.r2 = radius * radius;
    fctx.refresh_lim = radius * (1.0f - 1e-6f);
    fctx.out_positions = out_positions;
    memset(fctx.refresh_flags, 0, sizeof(fctx.refresh_flags));

    int used_final = nedo_parallel_chunks(N, 2048, NEDO_GRAD_MAX_CHUNKS, dat_final_chunk_worker, &fctx);
    int needs_refresh = 0;
    for (int c = 0; c < used_final; ++c) {
        if (fctx.refresh_flags[c]) {
            needs_refresh = 1;
            break;
        }
    }
    NEDO_UNLOCK(g_dat_lock);
    return needs_refresh;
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
    return nedo_dat_project_bucketed(
        N, num_faces, num_edges, reference, proposed, current, faces, edges,
        vt_count, vt_v, vt_f, ee_count, ee_a, ee_b, query_radius, gamma,
        NULL, 0.0f, out_positions
    );
}

/* =========================================================================
 * 4b. Static-Topology Refittable Collider BVH + Angle-Weighted Pseudonormals
 * ========================================================================= */
#define NEDO_COL_BVH_LEAF 4

typedef struct {
    int num_verts;
    int num_tris;
    int num_nodes;
    int32_t *tris;
    int32_t *face_adj3;
    int32_t *v_inc_off;
    int32_t *v_inc_fslot;
    int32_t *tri_order;
    NedoBvhNode *nodes;
    float *verts;
    float *face_norm;
    float *face_ang;
    float *vert_pnorm;
    float root_lo[3];
    float root_hi[3];
} NedoColliderBvh;

typedef struct {
    int32_t u;
    int32_t v;
    int32_t f;
    int32_t slot;
} NedoColEdgeRec;

static int col_edge_cmp(const void *pa, const void *pb) {
    const NedoColEdgeRec *a = (const NedoColEdgeRec *)pa;
    const NedoColEdgeRec *b = (const NedoColEdgeRec *)pb;
    if (a->u != b->u) return a->u < b->u ? -1 : 1;
    if (a->v != b->v) return a->v < b->v ? -1 : 1;
    if (a->f != b->f) return a->f < b->f ? -1 : 1;
    return a->slot - b->slot;
}

static int col_bvh_build_rec(
    const uint64_t *items, int lo, int hi,
    int32_t *tri_order, NedoBvhNode *nodes, int *node_count, int node_cap
) {
    int idx = (*node_count)++;
    NedoBvhNode *nd = &nodes[idx];
    int cnt = hi - lo;
    if (cnt <= NEDO_COL_BVH_LEAF || *node_count + 2 > node_cap) {
        for (int k = lo; k < hi; ++k) {
            tri_order[k] = (int32_t)(uint32_t)(items[k] & 0xFFFFFFFFu);
        }
        nd->left_or_start = lo;
        nd->right_or_count = -cnt;
        nd->max_id = 0;
        return idx;
    }
    int split = bvh_find_split(items, lo, hi);
    int left = col_bvh_build_rec(items, lo, split, tri_order, nodes, node_count, node_cap);
    int right = col_bvh_build_rec(items, split, hi, tri_order, nodes, node_count, node_cap);
    nd = &nodes[idx];
    nd->left_or_start = left;
    nd->right_or_count = right;
    nd->max_id = 0;
    return idx;
}

static void col_face_geom_worker(int s, int e, void *vctx) {
    NedoColliderBvh *bvh = (NedoColliderBvh *)vctx;
    const int nv = bvh->num_verts;
    const float *NEDO_RESTRICT verts = bvh->verts;
    const int32_t *NEDO_RESTRICT tris = bvh->tris;
    float *NEDO_RESTRICT fn_out = bvh->face_norm;
    float *NEDO_RESTRICT ang_out = bvh->face_ang;
    const float pi_f = 3.14159265358979323846f;

    for (int f = s; f < e; ++f) {
        int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (!valid_idx(a, nv) || !valid_idx(b, nv) || !valid_idx(c, nv)) {
            fn_out[f * 3 + 0] = 0.0f; fn_out[f * 3 + 1] = 1.0f; fn_out[f * 3 + 2] = 0.0f;
            ang_out[f * 3 + 0] = ang_out[f * 3 + 1] = ang_out[f * 3 + 2] = 0.0f;
            continue;
        }
        const float *pa = verts + (size_t)a * 3;
        const float *pb = verts + (size_t)b * 3;
        const float *pc = verts + (size_t)c * 3;
        double ab0 = (double)pb[0] - (double)pa[0], ab1 = (double)pb[1] - (double)pa[1], ab2 = (double)pb[2] - (double)pa[2];
        double ac0 = (double)pc[0] - (double)pa[0], ac1 = (double)pc[1] - (double)pa[1], ac2 = (double)pc[2] - (double)pa[2];
        double bc0 = (double)pc[0] - (double)pb[0], bc1 = (double)pc[1] - (double)pb[1], bc2 = (double)pc[2] - (double)pb[2];
        double nr0 = ab1 * ac2 - ab2 * ac1;
        double nr1 = ab2 * ac0 - ab0 * ac2;
        double nr2 = ab0 * ac1 - ab1 * ac0;
        double n2 = nr0 * nr0 + nr1 * nr1 + nr2 * nr2;
        double ab2_d = ab0 * ab0 + ab1 * ab1 + ab2 * ab2;
        double ac2_d = ac0 * ac0 + ac1 * ac1 + ac2 * ac2;
        double bc2_d = bc0 * bc0 + bc1 * bc1 + bc2 * bc2;
        if (n2 > 1.0e-24 * ab2_d * ac2_d && n2 > 1.0e-300) {
            double inv_n = 1.0 / sqrt(n2);
            fn_out[f * 3 + 0] = (float)(nr0 * inv_n);
            fn_out[f * 3 + 1] = (float)(nr1 * inv_n);
            fn_out[f * 3 + 2] = (float)(nr2 * inv_n);
        } else {
            fn_out[f * 3 + 0] = 0.0f; fn_out[f * 3 + 1] = 0.0f; fn_out[f * 3 + 2] = 0.0f;
            ang_out[f * 3 + 0] = 0.0f; ang_out[f * 3 + 1] = 0.0f; ang_out[f * 3 + 2] = 0.0f;
            continue;
        }
        double l_ab = sqrt(ab2_d > 1.0e-300 ? ab2_d : 1.0e-300);
        double l_ac = sqrt(ac2_d > 1.0e-300 ? ac2_d : 1.0e-300);
        double l_bc = sqrt(bc2_d > 1.0e-300 ? bc2_d : 1.0e-300);
        double cos_a = clampd((ab0 * ac0 + ab1 * ac1 + ab2 * ac2) / (l_ab * l_ac), -1.0, 1.0);
        double cos_b = clampd(-(ab0 * bc0 + ab1 * bc1 + ab2 * bc2) / (l_ab * l_bc), -1.0, 1.0);
        float ang_a = (float)acos(cos_a);
        float ang_b = (float)acos(cos_b);
        float ang_c = pi_f - ang_a - ang_b;
        if (ang_c < 0.0f) ang_c = 0.0f;
        ang_out[f * 3 + 0] = ang_a;
        ang_out[f * 3 + 1] = ang_b;
        ang_out[f * 3 + 2] = ang_c;
    }
}

static void col_vert_pnorm_worker(int s, int e, void *vctx) {
    NedoColliderBvh *bvh = (NedoColliderBvh *)vctx;
    const int32_t *NEDO_RESTRICT off = bvh->v_inc_off;
    const int32_t *NEDO_RESTRICT fslot = bvh->v_inc_fslot;
    const float *NEDO_RESTRICT fn = bvh->face_norm;
    const float *NEDO_RESTRICT fa = bvh->face_ang;
    float *NEDO_RESTRICT vp = bvh->vert_pnorm;

    for (int v = s; v < e; ++v) {
        int lo = off[v], hi = off[v + 1];
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        for (int k = lo; k < hi; ++k) {
            uint32_t fs = (uint32_t)fslot[k];
            int f = (int)(fs >> 2u);
            int c = (int)(fs & 3u);
            float w = fa[f * 3 + c];
            nx += w * fn[f * 3 + 0];
            ny += w * fn[f * 3 + 1];
            nz += w * fn[f * 3 + 2];
        }
        vp[v * 3 + 0] = nx;
        vp[v * 3 + 1] = ny;
        vp[v * 3 + 2] = nz;
    }
}

NEDO_EXPORT void nedo_collider_bvh_destroy(NedoColliderBvh *bvh) {
    if (!bvh) return;
    free(bvh->tris);
    free(bvh->face_adj3);
    free(bvh->v_inc_off);
    free(bvh->v_inc_fslot);
    free(bvh->tri_order);
    free(bvh->nodes);
    free(bvh->verts);
    free(bvh->face_norm);
    free(bvh->face_ang);
    free(bvh->vert_pnorm);
    free(bvh);
}

NEDO_EXPORT int nedo_collider_bvh_refit(NedoColliderBvh *bvh, const float *verts) {
    if (!bvh) return -1;
    if (bvh->num_verts <= 0 || bvh->num_tris <= 0) {
        bvh->root_lo[0] = bvh->root_lo[1] = bvh->root_lo[2] = 0.0f;
        bvh->root_hi[0] = bvh->root_hi[1] = bvh->root_hi[2] = 0.0f;
        return 0;
    }
    if (!verts) return -1;
    memcpy(bvh->verts, verts, (size_t)bvh->num_verts * 3u * sizeof(float));

    nedo_parallel_for(bvh->num_tris, 512, col_face_geom_worker, bvh);
    nedo_parallel_for(bvh->num_verts, 512, col_vert_pnorm_worker, bvh);

    const float *NEDO_RESTRICT vp = bvh->verts;
    const int32_t *NEDO_RESTRICT tris = bvh->tris;
    const int32_t *NEDO_RESTRICT order = bvh->tri_order;
    NedoBvhNode *NEDO_RESTRICT nodes = bvh->nodes;
    const int nv = bvh->num_verts;

    for (int i = bvh->num_nodes - 1; i >= 0; --i) {
        NedoBvhNode *nd = &nodes[i];
        if (nd->right_or_count <= 0) {
            int start = nd->left_or_start;
            int cnt = -nd->right_or_count;
            float mn0 = FLT_MAX, mn1 = FLT_MAX, mn2 = FLT_MAX;
            float mx0 = -FLT_MAX, mx1 = -FLT_MAX, mx2 = -FLT_MAX;
            for (int k = 0; k < cnt; ++k) {
                int f = order[start + k];
                int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
                if (!valid_idx(a, nv) || !valid_idx(b, nv) || !valid_idx(c, nv)) continue;
                const float *pa = vp + (size_t)a * 3;
                const float *pb = vp + (size_t)b * 3;
                const float *pc = vp + (size_t)c * 3;
                if (!isfinite3(pa) || !isfinite3(pb) || !isfinite3(pc)) continue;
                if (pa[0] < mn0) mn0 = pa[0]; if (pa[0] > mx0) mx0 = pa[0];
                if (pa[1] < mn1) mn1 = pa[1]; if (pa[1] > mx1) mx1 = pa[1];
                if (pa[2] < mn2) mn2 = pa[2]; if (pa[2] > mx2) mx2 = pa[2];
                if (pb[0] < mn0) mn0 = pb[0]; if (pb[0] > mx0) mx0 = pb[0];
                if (pb[1] < mn1) mn1 = pb[1]; if (pb[1] > mx1) mx1 = pb[1];
                if (pb[2] < mn2) mn2 = pb[2]; if (pb[2] > mx2) mx2 = pb[2];
                if (pc[0] < mn0) mn0 = pc[0]; if (pc[0] > mx0) mx0 = pc[0];
                if (pc[1] < mn1) mn1 = pc[1]; if (pc[1] > mx1) mx1 = pc[1];
                if (pc[2] < mn2) mn2 = pc[2]; if (pc[2] > mx2) mx2 = pc[2];
            }
            nd->mn[0] = mn0; nd->mn[1] = mn1; nd->mn[2] = mn2;
            nd->mx[0] = mx0; nd->mx[1] = mx1; nd->mx[2] = mx2;
        } else {
            const NedoBvhNode *L = &nodes[nd->left_or_start];
            const NedoBvhNode *R = &nodes[nd->right_or_count];
            nd->mn[0] = L->mn[0] < R->mn[0] ? L->mn[0] : R->mn[0];
            nd->mn[1] = L->mn[1] < R->mn[1] ? L->mn[1] : R->mn[1];
            nd->mn[2] = L->mn[2] < R->mn[2] ? L->mn[2] : R->mn[2];
            nd->mx[0] = L->mx[0] > R->mx[0] ? L->mx[0] : R->mx[0];
            nd->mx[1] = L->mx[1] > R->mx[1] ? L->mx[1] : R->mx[1];
            nd->mx[2] = L->mx[2] > R->mx[2] ? L->mx[2] : R->mx[2];
        }
    }
    if (bvh->num_nodes > 0) {
        bvh->root_lo[0] = nodes[0].mn[0]; bvh->root_lo[1] = nodes[0].mn[1]; bvh->root_lo[2] = nodes[0].mn[2];
        bvh->root_hi[0] = nodes[0].mx[0]; bvh->root_hi[1] = nodes[0].mx[1]; bvh->root_hi[2] = nodes[0].mx[2];
    }
    return 0;
}

NEDO_EXPORT NedoColliderBvh *nedo_collider_bvh_create(
    int num_verts, const float *verts, int num_tris, const int32_t *tris
) {
    if (num_verts < 0 || num_tris < 0 || num_tris > (INT_MAX >> 2)) return NULL;
    NedoColliderBvh *bvh = (NedoColliderBvh *)calloc(1, sizeof(NedoColliderBvh));
    if (!bvh) return NULL;
    bvh->num_verts = num_verts;
    bvh->num_tris = num_tris;
    if (num_verts == 0 || num_tris == 0 || !verts || !tris) {
        bvh->num_tris = 0;
        return bvh;
    }

    int node_cap = num_tris * 2 + 8;
    bvh->tris = (int32_t *)malloc((size_t)num_tris * 3u * sizeof(int32_t));
    bvh->face_adj3 = (int32_t *)malloc((size_t)num_tris * 3u * sizeof(int32_t));
    bvh->v_inc_off = (int32_t *)calloc((size_t)num_verts + 1u, sizeof(int32_t));
    bvh->v_inc_fslot = (int32_t *)malloc((size_t)num_tris * 3u * sizeof(int32_t));
    bvh->tri_order = (int32_t *)malloc((size_t)num_tris * sizeof(int32_t));
    bvh->nodes = (NedoBvhNode *)malloc((size_t)node_cap * sizeof(NedoBvhNode));
    bvh->verts = (float *)malloc((size_t)num_verts * 3u * sizeof(float));
    bvh->face_norm = (float *)malloc((size_t)num_tris * 3u * sizeof(float));
    bvh->face_ang = (float *)malloc((size_t)num_tris * 3u * sizeof(float));
    bvh->vert_pnorm = (float *)malloc((size_t)num_verts * 3u * sizeof(float));
    if (!bvh->tris || !bvh->face_adj3 || !bvh->v_inc_off || !bvh->v_inc_fslot ||
        !bvh->tri_order || !bvh->nodes || !bvh->verts || !bvh->face_norm ||
        !bvh->face_ang || !bvh->vert_pnorm) {
        nedo_collider_bvh_destroy(bvh);
        return NULL;
    }

    memcpy(bvh->tris, tris, (size_t)num_tris * 3u * sizeof(int32_t));
    for (int i = 0; i < num_tris * 3; ++i) bvh->face_adj3[i] = -1;

    /* Build manifold edge adjacency face_adj3 */
    NedoColEdgeRec *erecs = (NedoColEdgeRec *)malloc((size_t)num_tris * 3u * sizeof(NedoColEdgeRec));
    int32_t *v_cur = (int32_t *)malloc((size_t)num_verts * sizeof(int32_t));
    uint64_t *items = (uint64_t *)malloc((size_t)num_tris * sizeof(uint64_t));
    uint64_t *sort_tmp = (uint64_t *)malloc((size_t)num_tris * sizeof(uint64_t));
    if (!erecs || !v_cur || !items || !sort_tmp) {
        free(erecs); free(v_cur); free(items); free(sort_tmp);
        nedo_collider_bvh_destroy(bvh);
        return NULL;
    }

    int n_er = 0;
    for (int f = 0; f < num_tris; ++f) {
        int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (!valid_idx(a, num_verts) || !valid_idx(b, num_verts) || !valid_idx(c, num_verts)) continue;
        bvh->v_inc_off[a + 1]++;
        bvh->v_inc_off[b + 1]++;
        bvh->v_inc_off[c + 1]++;
        int e_v0[3] = { a, b, c };
        int e_v1[3] = { b, c, a };
        for (int s = 0; s < 3; ++s) {
            int u = e_v0[s], v = e_v1[s];
            if (u > v) { int tmp = u; u = v; v = tmp; }
            erecs[n_er].u = u;
            erecs[n_er].v = v;
            erecs[n_er].f = f;
            erecs[n_er].slot = s;
            n_er++;
        }
    }
    if (n_er > 1) {
        qsort(erecs, (size_t)n_er, sizeof(NedoColEdgeRec), col_edge_cmp);
        int i = 0;
        while (i < n_er) {
            int j = i + 1;
            while (j < n_er && erecs[j].u == erecs[i].u && erecs[j].v == erecs[i].v) j++;
            if (j - i == 2 && erecs[i].f != erecs[i + 1].f) {
                bvh->face_adj3[erecs[i].f * 3 + erecs[i].slot] = erecs[i + 1].f;
                bvh->face_adj3[erecs[i + 1].f * 3 + erecs[i + 1].slot] = erecs[i].f;
            }
            i = j;
        }
    }

    /* Vertex-to-face incidence CSR */
    int32_t acc = 0;
    for (int v = 0; v < num_verts; ++v) {
        int32_t cnt = bvh->v_inc_off[v + 1];
        bvh->v_inc_off[v] = acc;
        v_cur[v] = acc;
        acc += cnt;
    }
    bvh->v_inc_off[num_verts] = acc;
    for (int f = 0; f < num_tris; ++f) {
        int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (!valid_idx(a, num_verts) || !valid_idx(b, num_verts) || !valid_idx(c, num_verts)) continue;
        uint32_t fsh = (uint32_t)f << 2u;
        bvh->v_inc_fslot[v_cur[a]++] = (int32_t)(fsh | 0u);
        bvh->v_inc_fslot[v_cur[b]++] = (int32_t)(fsh | 1u);
        bvh->v_inc_fslot[v_cur[c]++] = (int32_t)(fsh | 2u);
    }

    /* Build static-topology Morton BVH over initial triangle centroids */
    float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
    float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    for (int f = 0; f < num_tris; ++f) {
        int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (!valid_idx(a, num_verts) || !valid_idx(b, num_verts) || !valid_idx(c, num_verts)) continue;
        const float *pa = verts + (size_t)a * 3;
        const float *pb = verts + (size_t)b * 3;
        const float *pc = verts + (size_t)c * 3;
        if (!isfinite3(pa) || !isfinite3(pb) || !isfinite3(pc)) continue;
        float cx = (pa[0] + pb[0] + pc[0]) * (1.0f / 3.0f);
        float cy = (pa[1] + pb[1] + pc[1]) * (1.0f / 3.0f);
        float cz = (pa[2] + pb[2] + pc[2]) * (1.0f / 3.0f);
        if (cx < mn[0]) mn[0] = cx; if (cx > mx[0]) mx[0] = cx;
        if (cy < mn[1]) mn[1] = cy; if (cy > mx[1]) mx[1] = cy;
        if (cz < mn[2]) mn[2] = cz; if (cz > mx[2]) mx[2] = cz;
    }
    float inv_s[3];
    for (int k = 0; k < 3; ++k) {
        float sp = mx[k] - mn[k];
        inv_s[k] = (sp > 1e-12f && isfinite(sp)) ? (1.0f / sp) : 0.0f;
    }
    for (int f = 0; f < num_tris; ++f) {
        uint32_t code = 0u;
        int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
        if (valid_idx(a, num_verts) && valid_idx(b, num_verts) && valid_idx(c, num_verts)) {
            const float *pa = verts + (size_t)a * 3;
            const float *pb = verts + (size_t)b * 3;
            const float *pc = verts + (size_t)c * 3;
            if (isfinite3(pa) && isfinite3(pb) && isfinite3(pc)) {
                float cx = (pa[0] + pb[0] + pc[0]) * (1.0f / 3.0f);
                float cy = (pa[1] + pb[1] + pc[1]) * (1.0f / 3.0f);
                float cz = (pa[2] + pb[2] + pc[2]) * (1.0f / 3.0f);
                code = morton3d_10((cx - mn[0]) * inv_s[0],
                                   (cy - mn[1]) * inv_s[1],
                                   (cz - mn[2]) * inv_s[2]);
            }
        }
        items[f] = ((uint64_t)code << 32) | (uint32_t)f;
    }
    radix_sort_morton_items(items, sort_tmp, num_tris);
    int node_count = 0;
    col_bvh_build_rec(items, 0, num_tris, bvh->tri_order, bvh->nodes, &node_count, node_cap);
    bvh->num_nodes = node_count;

    free(erecs); free(v_cur); free(items); free(sort_tmp);
    nedo_collider_bvh_refit(bvh, verts);
    return bvh;
}

static inline float aabb_point_dist2(const float pt[3], const float mn[3], const float mx[3]) {
    float gx = pt[0] < mn[0] ? (mn[0] - pt[0]) : (pt[0] > mx[0] ? (pt[0] - mx[0]) : 0.0f);
    float gy = pt[1] < mn[1] ? (mn[1] - pt[1]) : (pt[1] > mx[1] ? (pt[1] - mx[1]) : 0.0f);
    float gz = pt[2] < mn[2] ? (mn[2] - pt[2]) : (pt[2] > mx[2] ? (pt[2] - mx[2]) : 0.0f);
    return gx * gx + gy * gy + gz * gz;
}

typedef struct {
    const NedoColliderBvh *bvh;
    const float *query_pts;
    float reach;
    float reach2;
    float normal_eps;
    float *out_pts;
    float *out_nrm;
    int32_t *out_faces;
    float *out_dist;
} ColQueryCtx;

static void col_bvh_query_worker(int s, int e, void *vctx) {
    const ColQueryCtx *ctx = (const ColQueryCtx *)vctx;
    const NedoColliderBvh *bvh = ctx->bvh;
    const int nv = bvh->num_verts;
    const float *NEDO_RESTRICT verts = bvh->verts;
    const int32_t *NEDO_RESTRICT tris = bvh->tris;
    const int32_t *NEDO_RESTRICT order = bvh->tri_order;
    const NedoBvhNode *NEDO_RESTRICT nodes = bvh->nodes;
    const int32_t *NEDO_RESTRICT face_adj3 = bvh->face_adj3;
    const float *NEDO_RESTRICT face_norm = bvh->face_norm;
    const float *NEDO_RESTRICT vert_pnorm = bvh->vert_pnorm;
    const float *NEDO_RESTRICT qpts = ctx->query_pts;
    float *NEDO_RESTRICT out_pts = ctx->out_pts;
    float *NEDO_RESTRICT out_nrm = ctx->out_nrm;
    int32_t *NEDO_RESTRICT out_faces = ctx->out_faces;
    float *NEDO_RESTRICT out_dist = ctx->out_dist;
    const float reach = ctx->reach;
    const float reach2 = ctx->reach2;
    const float normal_eps = ctx->normal_eps;

    int stack_idx[96];
    float stack_d2[96];

    for (int q = s; q < e; ++q) {
        const float *pt = qpts + (size_t)q * 3;
        out_faces[q] = -1;
        out_dist[q] = reach;
        out_pts[q * 3 + 0] = pt[0];
        out_pts[q * 3 + 1] = pt[1] - 1.0e6f;
        out_pts[q * 3 + 2] = pt[2];
        out_nrm[q * 3 + 0] = 0.0f;
        out_nrm[q * 3 + 1] = 1.0f;
        out_nrm[q * 3 + 2] = 0.0f;

        if (bvh->num_nodes <= 0 || !isfinite3(pt)) continue;
        float root_d2 = aabb_point_dist2(pt, bvh->root_lo, bvh->root_hi);
        if (root_d2 > reach2) continue;

        float best_d2 = reach2;
        int best_f = -1;
        int best_region = 6;
        float best_cl[3] = { 0.0f, 0.0f, 0.0f };

        int sp = 0;
        stack_idx[sp] = 0;
        stack_d2[sp] = root_d2;
        sp++;
        while (sp > 0) {
            sp--;
            int ni = stack_idx[sp];
            float nd2 = stack_d2[sp];
            if (nd2 > best_d2) continue;
            const NedoBvhNode *nd = &nodes[ni];
            if (nd->right_or_count <= 0) {
                int start = nd->left_or_start;
                int cnt = -nd->right_or_count;
                for (int k = 0; k < cnt; ++k) {
                    int f = order[start + k];
                    int a = tris[f * 3 + 0], b = tris[f * 3 + 1], c = tris[f * 3 + 2];
                    if (!valid_idx(a, nv) || !valid_idx(b, nv) || !valid_idx(c, nv)) continue;
                    const float *pa = verts + (size_t)a * 3;
                    const float *pb = verts + (size_t)b * 3;
                    const float *pc = verts + (size_t)c * 3;
                    float cl[3], bary[3];
                    int region = tri_closest_voronoi(pa, pb, pc, pt, cl, bary);
                    float dx = pt[0] - cl[0], dy = pt[1] - cl[1], dz = pt[2] - cl[2];
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2 || (best_f < 0 && d2 <= best_d2)) {
                        best_d2 = d2;
                        best_f = f;
                        best_region = region;
                        best_cl[0] = cl[0]; best_cl[1] = cl[1]; best_cl[2] = cl[2];
                    }
                }
            } else {
                int li = nd->left_or_start;
                int ri = nd->right_or_count;
                float dl = aabb_point_dist2(pt, nodes[li].mn, nodes[li].mx);
                float dr = aabb_point_dist2(pt, nodes[ri].mn, nodes[ri].mx);
                if (dl < dr) {
                    if (dr <= best_d2 && sp < 96) { stack_idx[sp] = ri; stack_d2[sp] = dr; sp++; }
                    if (dl <= best_d2 && sp < 96) { stack_idx[sp] = li; stack_d2[sp] = dl; sp++; }
                } else {
                    if (dl <= best_d2 && sp < 96) { stack_idx[sp] = li; stack_d2[sp] = dl; sp++; }
                    if (dr <= best_d2 && sp < 96) { stack_idx[sp] = ri; stack_d2[sp] = dr; sp++; }
                }
            }
        }

        if (best_f < 0) continue;
        float dist = sqrtf(best_d2 > 0.0f ? best_d2 : 0.0f);
        if (dist > reach) continue;

        int a = tris[best_f * 3 + 0], b = tris[best_f * 3 + 1], c = tris[best_f * 3 + 2];
        const float *fn = face_norm + (size_t)best_f * 3;
        float pn[3] = { fn[0], fn[1], fn[2] };
        if (best_region == 0) {
            pn[0] = vert_pnorm[a * 3 + 0]; pn[1] = vert_pnorm[a * 3 + 1]; pn[2] = vert_pnorm[a * 3 + 2];
        } else if (best_region == 1) {
            pn[0] = vert_pnorm[b * 3 + 0]; pn[1] = vert_pnorm[b * 3 + 1]; pn[2] = vert_pnorm[b * 3 + 2];
        } else if (best_region == 2) {
            pn[0] = vert_pnorm[c * 3 + 0]; pn[1] = vert_pnorm[c * 3 + 1]; pn[2] = vert_pnorm[c * 3 + 2];
        } else if (best_region >= 3 && best_region <= 5) {
            int adj = face_adj3[best_f * 3 + (best_region - 3)];
            if (adj >= 0) {
                const float *an = face_norm + (size_t)adj * 3;
                pn[0] = fn[0] + an[0]; pn[1] = fn[1] + an[1]; pn[2] = fn[2] + an[2];
            }
        }

        float rel[3] = { pt[0] - best_cl[0], pt[1] - best_cl[1], pt[2] - best_cl[2] };
        float nrm[3];
        if (dist > normal_eps && dot3(rel, pn) >= 0.0f) {
            float inv_d = 1.0f / dist;
            nrm[0] = rel[0] * inv_d; nrm[1] = rel[1] * inv_d; nrm[2] = rel[2] * inv_d;
        } else {
            float pn2 = dot3(pn, pn);
            if (pn2 > 1.0e-20f) {
                float inv_p = 1.0f / sqrtf(pn2);
                nrm[0] = pn[0] * inv_p; nrm[1] = pn[1] * inv_p; nrm[2] = pn[2] * inv_p;
            } else if (dot3(fn, fn) > 0.25f) {
                nrm[0] = fn[0]; nrm[1] = fn[1]; nrm[2] = fn[2];
            } else {
                nrm[0] = 0.0f; nrm[1] = 1.0f; nrm[2] = 0.0f;
            }
        }

        out_faces[q] = best_f;
        out_dist[q] = dist;
        out_pts[q * 3 + 0] = best_cl[0];
        out_pts[q * 3 + 1] = best_cl[1];
        out_pts[q * 3 + 2] = best_cl[2];
        out_nrm[q * 3 + 0] = nrm[0];
        out_nrm[q * 3 + 1] = nrm[1];
        out_nrm[q * 3 + 2] = nrm[2];
    }
}

NEDO_EXPORT void nedo_collider_bvh_query(
    const NedoColliderBvh *bvh,
    int num_queries,
    const float *query_pts,
    float reach,
    float *out_pts,
    float *out_nrm,
    int32_t *out_faces,
    float *out_dist
) {
    if (!bvh || num_queries <= 0 || !query_pts || !out_pts || !out_nrm || !out_faces || !out_dist) return;
    if (reach < 0.0f) reach = 0.0f;
    float max_c = 1.0f;
    if (bvh->num_nodes > 0) {
        float ml = max_abs3(bvh->root_lo);
        float mh = max_abs3(bvh->root_hi);
        if (ml + reach > max_c) max_c = ml + reach;
        if (mh + reach > max_c) max_c = mh + reach;
    }
    float reach_pad = reach * (1.0f + 1.0e-5f);
    ColQueryCtx ctx = {
        bvh, query_pts, reach, reach_pad * reach_pad, 1.0e-6f * max_c,
        out_pts, out_nrm, out_faces, out_dist
    };
    nedo_parallel_for(num_queries, 256, col_bvh_query_worker, &ctx);
}

/* =========================================================================
 * 5. Multi-Threaded Neural Network Forward Pass (Fused & Cache-Tiled)
 * ========================================================================= */
#if !NEDO_USE_ACCELERATE
typedef struct {
    int N;
    int K;
    const float *A;
    const float *B;
    float *C;
} SgemmCtx;

static void sgemm_rows_tiled(int start, int end, void *vctx) {
    const SgemmCtx *ctx = (const SgemmCtx *)vctx;
    const int N = ctx->N;
    const int K = ctx->K;
    const float *NEDO_RESTRICT A = ctx->A;
    const float *NEDO_RESTRICT B = ctx->B;
    float *NEDO_RESTRICT C = ctx->C;

    const int KC = 64;
    const int NC = 64;

    for (int i = start; i < end; ++i) {
        memset(C + (size_t)i * N, 0, (size_t)N * sizeof(float));
    }

    for (int k0 = 0; k0 < K; k0 += KC) {
        int k1 = k0 + KC; if (k1 > K) k1 = K;
        for (int j0 = 0; j0 < N; j0 += NC) {
            int j1 = j0 + NC; if (j1 > N) j1 = N;
            int jlen = j1 - j0;
            int i = start;
            for (; i + 3 < end; i += 4) {
                const float *a0 = A + (size_t)(i + 0) * K;
                const float *a1 = A + (size_t)(i + 1) * K;
                const float *a2 = A + (size_t)(i + 2) * K;
                const float *a3 = A + (size_t)(i + 3) * K;
                float *c0 = C + (size_t)(i + 0) * N + j0;
                float *c1 = C + (size_t)(i + 1) * N + j0;
                float *c2 = C + (size_t)(i + 2) * N + j0;
                float *c3 = C + (size_t)(i + 3) * N + j0;
                for (int k = k0; k < k1; ++k) {
                    const float *bk = B + (size_t)k * N + j0;
                    float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                    for (int jj = 0; jj < jlen; ++jj) {
                        float bv = bk[jj];
                        c0[jj] += x0 * bv;
                        c1[jj] += x1 * bv;
                        c2[jj] += x2 * bv;
                        c3[jj] += x3 * bv;
                    }
                }
            }
            for (; i < end; ++i) {
                const float *ai = A + (size_t)i * K;
                float *ci = C + (size_t)i * N + j0;
                for (int k = k0; k < k1; ++k) {
                    const float *bk = B + (size_t)k * N + j0;
                    float aik = ai[k];
                    for (int jj = 0; jj < jlen; ++jj) {
                        ci[jj] += aik * bk[jj];
                    }
                }
            }
        }
    }
}
#if NEDO_ARCH_X64
static uint64_t nedo_xgetbv0(void) {
#if defined(__clang__) || defined(__GNUC__)
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#elif defined(_MSC_VER)
    return _xgetbv(0);
#else
    return 0;
#endif
}

static int nedo_cpu_has_avx2_fma(void) {
    static volatile int g_has_avx2_fma = -1;
    int cached = g_has_avx2_fma;
    if (cached >= 0) return cached;
    int ok = 0;
#if defined(_MSC_VER)
    int info1[4] = {0, 0, 0, 0};
    __cpuid(info1, 0);
    if (info1[0] >= 7) {
        __cpuid(info1, 1);
        int osxsave = (info1[2] >> 27) & 1;
        int avx = (info1[2] >> 28) & 1;
        int fma = (info1[2] >> 12) & 1;
        if (osxsave && avx && fma && (nedo_xgetbv0() & 0x6ULL) == 0x6ULL) {
            int info7[4] = {0, 0, 0, 0};
            __cpuidex(info7, 7, 0);
            if ((info7[1] >> 5) & 1) ok = 1;
        }
    }
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf >= 7 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        int osxsave = (ecx >> 27) & 1;
        int avx = (ecx >> 28) & 1;
        int fma = (ecx >> 12) & 1;
        if (osxsave && avx && fma && (nedo_xgetbv0() & 0x6ULL) == 0x6ULL) {
            if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
                if ((ebx >> 5) & 1) ok = 1;
            }
        }
    }
#endif
    g_has_avx2_fma = ok;
    return ok;
}

#if defined(__clang__) || defined(__GNUC__)
#define NEDO_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define NEDO_AVX2_TARGET
#endif

NEDO_AVX2_TARGET static void sgemm_rows_tiled_avx2(int start, int end, void *vctx) {
    const SgemmCtx *ctx = (const SgemmCtx *)vctx;
    const int N = ctx->N;
    const int K = ctx->K;
    const float *NEDO_RESTRICT A = ctx->A;
    const float *NEDO_RESTRICT B = ctx->B;
    float *NEDO_RESTRICT C = ctx->C;

    const int KC = 64;
    const int NC = 64;

    for (int i = start; i < end; ++i) {
        memset(C + (size_t)i * N, 0, (size_t)N * sizeof(float));
    }

    for (int k0 = 0; k0 < K; k0 += KC) {
        int k1 = k0 + KC; if (k1 > K) k1 = K;
        for (int j0 = 0; j0 < N; j0 += NC) {
            int j1 = j0 + NC; if (j1 > N) j1 = N;
            int jlen = j1 - j0;
            int i = start;
            for (; i + 3 < end; i += 4) {
                const float *a0 = A + (size_t)(i + 0) * K;
                const float *a1 = A + (size_t)(i + 1) * K;
                const float *a2 = A + (size_t)(i + 2) * K;
                const float *a3 = A + (size_t)(i + 3) * K;
                float *c0 = C + (size_t)(i + 0) * N + j0;
                float *c1 = C + (size_t)(i + 1) * N + j0;
                float *c2 = C + (size_t)(i + 2) * N + j0;
                float *c3 = C + (size_t)(i + 3) * N + j0;
                int jj = 0;
                for (; jj + 15 < jlen; jj += 16) {
                    __m256 d00 = _mm256_loadu_ps(c0 + jj);
                    __m256 d01 = _mm256_loadu_ps(c0 + jj + 8);
                    __m256 d10 = _mm256_loadu_ps(c1 + jj);
                    __m256 d11 = _mm256_loadu_ps(c1 + jj + 8);
                    __m256 d20 = _mm256_loadu_ps(c2 + jj);
                    __m256 d21 = _mm256_loadu_ps(c2 + jj + 8);
                    __m256 d30 = _mm256_loadu_ps(c3 + jj);
                    __m256 d31 = _mm256_loadu_ps(c3 + jj + 8);
                    for (int k = k0; k < k1; ++k) {
                        const float *bk = B + (size_t)k * N + j0 + jj;
                        __m256 vb0 = _mm256_loadu_ps(bk);
                        __m256 vb1 = _mm256_loadu_ps(bk + 8);
                        __m256 vx0 = _mm256_set1_ps(a0[k]);
                        __m256 vx1 = _mm256_set1_ps(a1[k]);
                        __m256 vx2 = _mm256_set1_ps(a2[k]);
                        __m256 vx3 = _mm256_set1_ps(a3[k]);
                        d00 = _mm256_fmadd_ps(vx0, vb0, d00);
                        d01 = _mm256_fmadd_ps(vx0, vb1, d01);
                        d10 = _mm256_fmadd_ps(vx1, vb0, d10);
                        d11 = _mm256_fmadd_ps(vx1, vb1, d11);
                        d20 = _mm256_fmadd_ps(vx2, vb0, d20);
                        d21 = _mm256_fmadd_ps(vx2, vb1, d21);
                        d30 = _mm256_fmadd_ps(vx3, vb0, d30);
                        d31 = _mm256_fmadd_ps(vx3, vb1, d31);
                    }
                    _mm256_storeu_ps(c0 + jj, d00);
                    _mm256_storeu_ps(c0 + jj + 8, d01);
                    _mm256_storeu_ps(c1 + jj, d10);
                    _mm256_storeu_ps(c1 + jj + 8, d11);
                    _mm256_storeu_ps(c2 + jj, d20);
                    _mm256_storeu_ps(c2 + jj + 8, d21);
                    _mm256_storeu_ps(c3 + jj, d30);
                    _mm256_storeu_ps(c3 + jj + 8, d31);
                }
                for (; jj + 7 < jlen; jj += 8) {
                    __m256 d0 = _mm256_loadu_ps(c0 + jj);
                    __m256 d1 = _mm256_loadu_ps(c1 + jj);
                    __m256 d2 = _mm256_loadu_ps(c2 + jj);
                    __m256 d3 = _mm256_loadu_ps(c3 + jj);
                    for (int k = k0; k < k1; ++k) {
                        const float *bk = B + (size_t)k * N + j0 + jj;
                        __m256 vb = _mm256_loadu_ps(bk);
                        d0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), vb, d0);
                        d1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), vb, d1);
                        d2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), vb, d2);
                        d3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), vb, d3);
                    }
                    _mm256_storeu_ps(c0 + jj, d0);
                    _mm256_storeu_ps(c1 + jj, d1);
                    _mm256_storeu_ps(c2 + jj, d2);
                    _mm256_storeu_ps(c3 + jj, d3);
                }
                for (; jj < jlen; ++jj) {
                    float s0 = c0[jj], s1 = c1[jj], s2 = c2[jj], s3 = c3[jj];
                    for (int k = k0; k < k1; ++k) {
                        float bv = B[(size_t)k * N + j0 + jj];
                        s0 += a0[k] * bv;
                        s1 += a1[k] * bv;
                        s2 += a2[k] * bv;
                        s3 += a3[k] * bv;
                    }
                    c0[jj] = s0; c1[jj] = s1; c2[jj] = s2; c3[jj] = s3;
                }
            }
            for (; i < end; ++i) {
                const float *ai = A + (size_t)i * K;
                float *ci = C + (size_t)i * N + j0;
                int jj = 0;
                for (; jj + 15 < jlen; jj += 16) {
                    __m256 d0 = _mm256_loadu_ps(ci + jj);
                    __m256 d1 = _mm256_loadu_ps(ci + jj + 8);
                    for (int k = k0; k < k1; ++k) {
                        const float *bk = B + (size_t)k * N + j0 + jj;
                        __m256 vaik = _mm256_set1_ps(ai[k]);
                        d0 = _mm256_fmadd_ps(vaik, _mm256_loadu_ps(bk), d0);
                        d1 = _mm256_fmadd_ps(vaik, _mm256_loadu_ps(bk + 8), d1);
                    }
                    _mm256_storeu_ps(ci + jj, d0);
                    _mm256_storeu_ps(ci + jj + 8, d1);
                }
                for (; jj + 7 < jlen; jj += 8) {
                    __m256 d0 = _mm256_loadu_ps(ci + jj);
                    for (int k = k0; k < k1; ++k) {
                        const float *bk = B + (size_t)k * N + j0 + jj;
                        d0 = _mm256_fmadd_ps(_mm256_set1_ps(ai[k]), _mm256_loadu_ps(bk), d0);
                    }
                    _mm256_storeu_ps(ci + jj, d0);
                }
                for (; jj < jlen; ++jj) {
                    float s0 = ci[jj];
                    for (int k = k0; k < k1; ++k) {
                        s0 += ai[k] * B[(size_t)k * N + j0 + jj];
                    }
                    ci[jj] = s0;
                }
            }
        }
    }
}
#endif
#endif

static void sgemm_nn(int M, int N, int K, const float *A, const float *B, float *C) {
#if NEDO_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
#else
    SgemmCtx ctx = { N, K, A, B, C };
    int min_par = ((size_t)M * (size_t)N * (size_t)K >= 65536u) ? 256 : (M + 1);
#if NEDO_ARCH_X64
    nedo_parallel_for(M, min_par, nedo_cpu_has_avx2_fma() ? sgemm_rows_tiled_avx2 : sgemm_rows_tiled, &ctx);
#else
    nedo_parallel_for(M, min_par, sgemm_rows_tiled, &ctx);
#endif
#endif
}

static inline float silu_f(float v) {
    if (v > 40.0f) return v;
    if (v < -40.0f) return 0.0f;
    return v / (1.0f + expf(-v));
}

static NedoLock g_nn_lock = NEDO_LOCK_INIT;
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

static void silu_range(int start, int end, int W, float *NEDO_RESTRICT data, const float *NEDO_RESTRICT bias) {
    float tbuf[2048];
    int blk_rows = 2048 / W;
    if (blk_rows < 1) blk_rows = 1;
    for (int r0 = start; r0 < end; r0 += blk_rows) {
        int r1 = r0 + blk_rows;
        if (r1 > end) r1 = end;
        int cnt = (r1 - r0) * W;
        float *NEDO_RESTRICT base = data + (size_t)r0 * W;
        for (int r = 0; r < (r1 - r0); ++r) {
            float *NEDO_RESTRICT row = base + (size_t)r * W;
            float *NEDO_RESTRICT trow = tbuf + (size_t)r * W;
            for (int j = 0; j < W; ++j) {
                float v = row[j] + bias[j];
                row[j] = v;
                float c = v > 40.0f ? 40.0f : (v < -40.0f ? -40.0f : v);
                trow[j] = -c;
            }
        }
#if NEDO_USE_ACCELERATE
        vvexpf(tbuf, tbuf, &cnt);
        for (int k = 0; k < cnt; ++k) base[k] = base[k] / (1.0f + tbuf[k]);
#else
        for (int k = 0; k < cnt; ++k) base[k] = base[k] / (1.0f + expf(tbuf[k]));
#endif
    }
}

static void gelu_range(int start, int end, int W, float *NEDO_RESTRICT data, const float *NEDO_RESTRICT bias) {
    float tbuf[2048];
    int blk_rows = 2048 / W;
    if (blk_rows < 1) blk_rows = 1;
    const float c = 0.7978845608028654f;
    for (int r0 = start; r0 < end; r0 += blk_rows) {
        int r1 = r0 + blk_rows;
        if (r1 > end) r1 = end;
        int cnt = (r1 - r0) * W;
        float *NEDO_RESTRICT base = data + (size_t)r0 * W;
        for (int r = 0; r < (r1 - r0); ++r) {
            float *NEDO_RESTRICT row = base + (size_t)r * W;
            float *NEDO_RESTRICT trow = tbuf + (size_t)r * W;
            for (int j = 0; j < W; ++j) {
                float v = row[j] + bias[j];
                row[j] = v;
                trow[j] = c * (v + 0.044715f * v * v * v);
            }
        }
#if NEDO_USE_ACCELERATE
        vvtanhf(tbuf, tbuf, &cnt);
        for (int k = 0; k < cnt; ++k) base[k] = 0.5f * base[k] * (1.0f + tbuf[k]);
#else
        for (int k = 0; k < cnt; ++k) base[k] = 0.5f * base[k] * (1.0f + tanhf(tbuf[k]));
#endif
    }
}

typedef struct {
    const float *NEDO_RESTRICT raw_grad_out;
    const float *NEDO_RESTRICT last_grad;
    const float *NEDO_RESTRICT last_update;
    const uint8_t *NEDO_RESTRICT pinned;
    float inv_grms;
    float inv_uscale[3];
    float *NEDO_RESTRICT feat;
} BuildFeatCtx;

static void build_feat_worker(int s, int e, void *vctx) {
    const BuildFeatCtx *ctx = (const BuildFeatCtx *)vctx;
    const float *NEDO_RESTRICT rg_arr = ctx->raw_grad_out;
    const float *NEDO_RESTRICT lg_arr = ctx->last_grad;
    const float *NEDO_RESTRICT lu_arr = ctx->last_update;
    const uint8_t *NEDO_RESTRICT pin = ctx->pinned;
    float *NEDO_RESTRICT feat = ctx->feat;
    const float ig = ctx->inv_grms * 0.1f;
    const float iu0 = ctx->inv_uscale[0] * 0.1f;
    const float iu1 = ctx->inv_uscale[1] * 0.1f;
    const float iu2 = ctx->inv_uscale[2] * 0.1f;

#if NEDO_USE_ACCELERATE
    float tbuf[64 * 9];
    for (int i0 = s; i0 < e; i0 += 64) {
        int i1 = i0 + 64;
        if (i1 > e) i1 = e;
        int n_blk = i1 - i0;
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            float *dst = tbuf + r * 9;
            int is_pin = pin[i] ? 1 : 0;
            dst[0] = rg_arr[i * 3 + 0] * ig;
            dst[1] = rg_arr[i * 3 + 1] * ig;
            dst[2] = rg_arr[i * 3 + 2] * ig;
            if (is_pin) {
                dst[3] = 0.0f; dst[4] = 0.0f; dst[5] = 0.0f;
                dst[6] = 0.0f; dst[7] = 0.0f; dst[8] = 0.0f;
            } else {
                dst[3] = lg_arr[i * 3 + 0] * ig;
                dst[4] = lg_arr[i * 3 + 1] * ig;
                dst[5] = lg_arr[i * 3 + 2] * ig;
                dst[6] = lu_arr[i * 3 + 0] * iu0;
                dst[7] = lu_arr[i * 3 + 1] * iu1;
                dst[8] = lu_arr[i * 3 + 2] * iu2;
            }
        }
        int cnt = n_blk * 9;
        float *out = feat + (size_t)i0 * 9;
        vvtanhf(out, tbuf, &cnt);
        for (int k = 0; k < cnt; ++k) out[k] *= 10.0f;
    }
#else
    for (int i = s; i < e; ++i) {
        float *f = feat + (size_t)i * 9;
        int is_pin = pin[i] ? 1 : 0;
        f[0] = 10.0f * tanhf(rg_arr[i * 3 + 0] * ig);
        f[1] = 10.0f * tanhf(rg_arr[i * 3 + 1] * ig);
        f[2] = 10.0f * tanhf(rg_arr[i * 3 + 2] * ig);
        if (is_pin) {
            f[3] = f[4] = f[5] = 0.0f;
            f[6] = f[7] = f[8] = 0.0f;
        } else {
            f[3] = 10.0f * tanhf(lg_arr[i * 3 + 0] * ig);
            f[4] = 10.0f * tanhf(lg_arr[i * 3 + 1] * ig);
            f[5] = 10.0f * tanhf(lg_arr[i * 3 + 2] * ig);
            f[6] = 10.0f * tanhf(lu_arr[i * 3 + 0] * iu0);
            f[7] = 10.0f * tanhf(lu_arr[i * 3 + 1] * iu1);
            f[8] = 10.0f * tanhf(lu_arr[i * 3 + 2] * iu2);
        }
    }
#endif
}

typedef struct {
    int W;
    float *data;
    const float *bias;
} ActBiasCtx;

static void silu_worker(int s, int e, void *vctx) {
    const ActBiasCtx *ctx = (const ActBiasCtx *)vctx;
    silu_range(s, e, ctx->W, ctx->data, ctx->bias);
}

static void gelu_worker(int s, int e, void *vctx) {
    const ActBiasCtx *ctx = (const ActBiasCtx *)vctx;
    gelu_range(s, e, ctx->W, ctx->data, ctx->bias);
}

/* Fused: h[i] += add[i] + add_bias  (or h[i] += add_bias when add == NULL), then out[i] = LayerNorm(h[i]) */
typedef struct {
    int W;
    float *NEDO_RESTRICT h;
    const float *NEDO_RESTRICT add; /* nullable */
    const float *NEDO_RESTRICT add_bias;
    const float *NEDO_RESTRICT ln_gamma;
    const float *NEDO_RESTRICT ln_beta;
    float *NEDO_RESTRICT out;
    float *NEDO_RESTRICT pooled_chunks; /* nullable: [NEDO_GRAD_MAX_CHUNKS][W] */
} FusedAddLnCtx;

static void fused_add_ln_chunk_worker(int cid, int s, int e, void *vctx) {
    const FusedAddLnCtx *ctx = (const FusedAddLnCtx *)vctx;
    const int W = ctx->W;
    const float inv_w = 1.0f / (float)W;
    float *NEDO_RESTRICT h = ctx->h;
    const float *NEDO_RESTRICT add = ctx->add;
    const float *NEDO_RESTRICT abias = ctx->add_bias;
    const float *NEDO_RESTRICT gamma = ctx->ln_gamma;
    const float *NEDO_RESTRICT beta = ctx->ln_beta;
    float *NEDO_RESTRICT out = ctx->out;
    float local_pool[512];
    int do_pool = (ctx->pooled_chunks != NULL);
    if (do_pool) memset(local_pool, 0, (size_t)W * sizeof(float));

    for (int i = s; i < e; ++i) {
        float *NEDO_RESTRICT hi = h + (size_t)i * W;
        float *NEDO_RESTRICT dst = out + (size_t)i * W;
        float mean = 0.0f;
        if (add) {
            const float *NEDO_RESTRICT ai = add + (size_t)i * W;
            for (int j = 0; j < W; ++j) {
                float v = hi[j] + ai[j] + abias[j];
                hi[j] = v;
                mean += v;
            }
        } else {
            for (int j = 0; j < W; ++j) {
                float v = hi[j] + abias[j];
                hi[j] = v;
                mean += v;
            }
        }
        mean *= inv_w;
        float var = 0.0f;
        for (int j = 0; j < W; ++j) {
            float d = hi[j] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / sqrtf(var * inv_w + 1e-5f);
        if (do_pool) {
            for (int j = 0; j < W; ++j) {
                float o = (hi[j] - mean) * inv_std * gamma[j] + beta[j];
                dst[j] = o;
                local_pool[j] += o;
            }
        } else {
            for (int j = 0; j < W; ++j) {
                dst[j] = (hi[j] - mean) * inv_std * gamma[j] + beta[j];
            }
        }
    }

    if (do_pool) {
        float *NEDO_RESTRICT pc = ctx->pooled_chunks + (size_t)cid * W;
        for (int j = 0; j < W; ++j) pc[j] += local_pool[j];
    }
}

static void fused_add_ln_range_worker(int s, int e, void *vctx) {
    fused_add_ln_chunk_worker(0, s, e, vctx);
}

typedef struct {
    int N;
    int W;
    int num_edges_csr;
    const int32_t *NEDO_RESTRICT row_ptr;
    const int32_t *NEDO_RESTRICT neighbors;
    const float *NEDO_RESTRICT src;
    float *NEDO_RESTRICT dst;
} CsrMeanCtx;

static void csr_mean_worker(int s, int e, void *vctx) {
    const CsrMeanCtx *ctx = (const CsrMeanCtx *)vctx;
    const int N = ctx->N, W = ctx->W, num_edges_csr = ctx->num_edges_csr;
    const int32_t *NEDO_RESTRICT row_ptr = ctx->row_ptr;
    const int32_t *NEDO_RESTRICT neighbors = ctx->neighbors;
    const float *NEDO_RESTRICT src_base = ctx->src;
    float *NEDO_RESTRICT dst_base = ctx->dst;

    for (int i = s; i < e; ++i) {
        int start = row_ptr[i];
        int end = row_ptr[i + 1];
        if (start < 0) start = 0;
        if (end > num_edges_csr) end = num_edges_csr;
        float inv_deg = 1.0f / (float)(end > start ? (end - start) : 1);
        float *NEDO_RESTRICT dst = dst_base + (size_t)i * W;
        int init_done = 0;
        for (int edge = start; edge < end; ++edge) {
            int nb = neighbors[edge];
            if (!valid_idx(nb, N)) continue;
            const float *NEDO_RESTRICT src = src_base + (size_t)nb * W;
            if (!init_done) {
                for (int j = 0; j < W; ++j) dst[j] = src[j];
                init_done = 1;
            } else {
                for (int j = 0; j < W; ++j) dst[j] += src[j];
            }
        }
        if (!init_done) {
            memset(dst, 0, (size_t)W * sizeof(float));
        } else {
            for (int j = 0; j < W; ++j) dst[j] *= inv_deg;
        }
    }
}

typedef struct {
    const float *NEDO_RESTRICT dir_out;
    const float *NEDO_RESTRICT dir_b2;
    float se[3];
    float *NEDO_RESTRICT update_out;
} DirScaleCtx;

static void dir_scale_worker(int s, int e, void *vctx) {
    const DirScaleCtx *ctx = (const DirScaleCtx *)vctx;
    const float *NEDO_RESTRICT dir_out = ctx->dir_out;
    const float b0 = ctx->dir_b2[0], b1 = ctx->dir_b2[1], b2 = ctx->dir_b2[2];
    const float s0 = ctx->se[0], s1 = ctx->se[1], s2 = ctx->se[2];
    float *NEDO_RESTRICT out = ctx->update_out;
#if NEDO_USE_ACCELERATE
    float tbuf[128 * 3];
    for (int i0 = s; i0 < e; i0 += 128) {
        int i1 = i0 + 128;
        if (i1 > e) i1 = e;
        int n_blk = i1 - i0;
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            tbuf[r * 3 + 0] = dir_out[i * 3 + 0] + b0;
            tbuf[r * 3 + 1] = dir_out[i * 3 + 1] + b1;
            tbuf[r * 3 + 2] = dir_out[i * 3 + 2] + b2;
        }
        int cnt = n_blk * 3;
        vvtanhf(tbuf, tbuf, &cnt);
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            out[i * 3 + 0] = s0 * tbuf[r * 3 + 0];
            out[i * 3 + 1] = s1 * tbuf[r * 3 + 1];
            out[i * 3 + 2] = s2 * tbuf[r * 3 + 2];
        }
    }
#else
    for (int i = s; i < e; ++i) {
        out[i * 3 + 0] = s0 * tanhf(dir_out[i * 3 + 0] + b0);
        out[i * 3 + 1] = s1 * tanhf(dir_out[i * 3 + 1] + b1);
        out[i * 3 + 2] = s2 * tanhf(dir_out[i * 3 + 2] + b2);
    }
#endif
}

typedef struct {
    const float *NEDO_RESTRICT raw_grad_out;
    const float *NEDO_RESTRICT last_grad;
    const float *NEDO_RESTRICT last_update;
    const uint8_t *NEDO_RESTRICT pinned;
    const int32_t *NEDO_RESTRICT component_ids;
    const float *NEDO_RESTRICT inv_grms;
    const float *NEDO_RESTRICT inv_uscale;
    float *NEDO_RESTRICT feat;
} BuildFeatCompCtx;

static void build_feat_comp_worker(int s, int e, void *vctx) {
    const BuildFeatCompCtx *ctx = (const BuildFeatCompCtx *)vctx;
    const float *NEDO_RESTRICT rg_arr = ctx->raw_grad_out;
    const float *NEDO_RESTRICT lg_arr = ctx->last_grad;
    const float *NEDO_RESTRICT lu_arr = ctx->last_update;
    const uint8_t *NEDO_RESTRICT pin = ctx->pinned;
    const int32_t *NEDO_RESTRICT comp_ids = ctx->component_ids;
    const float *NEDO_RESTRICT inv_grms = ctx->inv_grms;
    const float *NEDO_RESTRICT inv_uscale = ctx->inv_uscale;
    float *NEDO_RESTRICT feat = ctx->feat;

#if NEDO_USE_ACCELERATE
    float tbuf[64 * 9];
    for (int i0 = s; i0 < e; i0 += 64) {
        int i1 = i0 + 64;
        if (i1 > e) i1 = e;
        int n_blk = i1 - i0;
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            int cid = comp_ids[i];
            float ig = inv_grms[cid] * 0.1f;
            float iu0 = inv_uscale[cid * 3 + 0] * 0.1f;
            float iu1 = inv_uscale[cid * 3 + 1] * 0.1f;
            float iu2 = inv_uscale[cid * 3 + 2] * 0.1f;
            float *dst = tbuf + r * 9;
            int is_pin = pin[i] ? 1 : 0;
            dst[0] = rg_arr[i * 3 + 0] * ig;
            dst[1] = rg_arr[i * 3 + 1] * ig;
            dst[2] = rg_arr[i * 3 + 2] * ig;
            if (is_pin) {
                dst[3] = 0.0f; dst[4] = 0.0f; dst[5] = 0.0f;
                dst[6] = 0.0f; dst[7] = 0.0f; dst[8] = 0.0f;
            } else {
                dst[3] = lg_arr[i * 3 + 0] * ig;
                dst[4] = lg_arr[i * 3 + 1] * ig;
                dst[5] = lg_arr[i * 3 + 2] * ig;
                dst[6] = lu_arr[i * 3 + 0] * iu0;
                dst[7] = lu_arr[i * 3 + 1] * iu1;
                dst[8] = lu_arr[i * 3 + 2] * iu2;
            }
        }
        int cnt = n_blk * 9;
        float *out = feat + (size_t)i0 * 9;
        vvtanhf(out, tbuf, &cnt);
        for (int k = 0; k < cnt; ++k) out[k] *= 10.0f;
    }
#else
    for (int i = s; i < e; ++i) {
        int cid = comp_ids[i];
        float ig = inv_grms[cid] * 0.1f;
        float iu0 = inv_uscale[cid * 3 + 0] * 0.1f;
        float iu1 = inv_uscale[cid * 3 + 1] * 0.1f;
        float iu2 = inv_uscale[cid * 3 + 2] * 0.1f;
        float *f = feat + (size_t)i * 9;
        int is_pin = pin[i] ? 1 : 0;
        f[0] = 10.0f * tanhf(rg_arr[i * 3 + 0] * ig);
        f[1] = 10.0f * tanhf(rg_arr[i * 3 + 1] * ig);
        f[2] = 10.0f * tanhf(rg_arr[i * 3 + 2] * ig);
        if (is_pin) {
            f[3] = f[4] = f[5] = 0.0f;
            f[6] = f[7] = f[8] = 0.0f;
        } else {
            f[3] = 10.0f * tanhf(lg_arr[i * 3 + 0] * ig);
            f[4] = 10.0f * tanhf(lg_arr[i * 3 + 1] * ig);
            f[5] = 10.0f * tanhf(lg_arr[i * 3 + 2] * ig);
            f[6] = 10.0f * tanhf(lu_arr[i * 3 + 0] * iu0);
            f[7] = 10.0f * tanhf(lu_arr[i * 3 + 1] * iu1);
            f[8] = 10.0f * tanhf(lu_arr[i * 3 + 2] * iu2);
        }
    }
#endif
}

typedef struct {
    const float *NEDO_RESTRICT dir_out;
    const float *NEDO_RESTRICT dir_b2;
    const int32_t *NEDO_RESTRICT component_ids;
    const float *NEDO_RESTRICT comp_se;
    float *NEDO_RESTRICT update_out;
} DirScaleCompCtx;

static void dir_scale_comp_worker(int s, int e, void *vctx) {
    const DirScaleCompCtx *ctx = (const DirScaleCompCtx *)vctx;
    const float *NEDO_RESTRICT dir_out = ctx->dir_out;
    const float b0 = ctx->dir_b2[0], b1 = ctx->dir_b2[1], b2 = ctx->dir_b2[2];
    const int32_t *NEDO_RESTRICT comp_ids = ctx->component_ids;
    const float *NEDO_RESTRICT comp_se = ctx->comp_se;
    float *NEDO_RESTRICT out = ctx->update_out;
#if NEDO_USE_ACCELERATE
    float tbuf[128 * 3];
    for (int i0 = s; i0 < e; i0 += 128) {
        int i1 = i0 + 128;
        if (i1 > e) i1 = e;
        int n_blk = i1 - i0;
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            tbuf[r * 3 + 0] = dir_out[i * 3 + 0] + b0;
            tbuf[r * 3 + 1] = dir_out[i * 3 + 1] + b1;
            tbuf[r * 3 + 2] = dir_out[i * 3 + 2] + b2;
        }
        int cnt = n_blk * 3;
        vvtanhf(tbuf, tbuf, &cnt);
        for (int r = 0; r < n_blk; ++r) {
            int i = i0 + r;
            const float *se = comp_se + (size_t)comp_ids[i] * 3u;
            out[i * 3 + 0] = se[0] * tbuf[r * 3 + 0];
            out[i * 3 + 1] = se[1] * tbuf[r * 3 + 1];
            out[i * 3 + 2] = se[2] * tbuf[r * 3 + 2];
        }
    }
#else
    for (int i = s; i < e; ++i) {
        const float *se = comp_se + (size_t)comp_ids[i] * 3u;
        out[i * 3 + 0] = se[0] * tanhf(dir_out[i * 3 + 0] + b0);
        out[i * 3 + 1] = se[1] * tanhf(dir_out[i * 3 + 1] + b1);
        out[i * 3 + 2] = se[2] * tanhf(dir_out[i * 3 + 2] + b2);
    }
#endif
}

static void network_features(int N, const float *grad_in, const float *last_grad,
                             const float *last_update, const float *log_scale_in,
                             const uint8_t *pinned, float *raw_grad_out, float *feat) {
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
    float inv_denom_peak = 1.0f / denom_peak;
    double sum_sq = 0.0;
    for (int i = 0; i < N * 3; ++i) {
        float s = raw_grad_out[i] * inv_denom_peak;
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

    BuildFeatCtx feat_ctx = {
        raw_grad_out, last_grad, last_update, pinned, inv_grms,
        { inv_uscale[0], inv_uscale[1], inv_uscale[2] }, feat
    };
    nedo_parallel_for(N, 512, build_feat_worker, &feat_ctx);
}

static int network_features_comp(
    int N, int num_components, const int32_t *component_ids,
    const float *grad_in, const float *last_grad,
    const float *last_update, const float *log_scale_in,
    const uint8_t *pinned, float *raw_grad_out, float *feat
) {
    if (N <= 0 || num_components < 1 || !grad_in || !last_grad || !last_update || !log_scale_in ||
        !pinned || !raw_grad_out || !feat) {
        return -1;
    }
    if (!component_ids || num_components <= 1) {
        network_features(N, grad_in, last_grad, last_update, log_scale_in, pinned, raw_grad_out, feat);
        return 0;
    }
    const int C = num_components;
    const float tiny = 1.17549435e-38f;

    float peak_stk[64];
    float inv_denom_stk[64];
    float inv_grms_stk[64];
    float inv_uscale_stk[64 * 3];
    double sum_sq_stk[64];
    int free_stk[64];

    float *peak = peak_stk;
    float *inv_denom = inv_denom_stk;
    float *inv_grms = inv_grms_stk;
    float *inv_uscale = inv_uscale_stk;
    double *sum_sq = sum_sq_stk;
    int *free_verts = free_stk;
    void *heap_block = NULL;

    if (C > 64) {
        size_t csz = (size_t)C;
        if (csz > (SIZE_MAX / (6u * sizeof(float) + sizeof(double) + sizeof(int))) / 2u) {
            return -1;
        }
        size_t off_sq = 0;
        size_t off_f = off_sq + csz * sizeof(double);
        size_t off_i = off_f + csz * 6u * sizeof(float);
        heap_block = malloc(off_i + csz * sizeof(int));
        if (!heap_block) return -1;
        sum_sq = (double *)((char *)heap_block + off_sq);
        peak = (float *)((char *)heap_block + off_f);
        inv_denom = peak + csz;
        inv_grms = inv_denom + csz;
        inv_uscale = inv_grms + csz;
        free_verts = (int *)((char *)heap_block + off_i);
    }

    memset(peak, 0, (size_t)C * sizeof(float));
    memset(sum_sq, 0, (size_t)C * sizeof(double));
    memset(free_verts, 0, (size_t)C * sizeof(int));

    for (int i = 0; i < N; ++i) {
        int cid = component_ids[i];
        if (!valid_idx(cid, C)) {
            free(heap_block);
            return -1;
        }
        if (pinned[i]) {
            raw_grad_out[i * 3 + 0] = 0.0f;
            raw_grad_out[i * 3 + 1] = 0.0f;
            raw_grad_out[i * 3 + 2] = 0.0f;
        } else {
            free_verts[cid]++;
            float pk = peak[cid];
            for (int k = 0; k < 3; ++k) {
                float v = grad_in[i * 3 + k];
                raw_grad_out[i * 3 + k] = v;
                float av = fabsf(v);
                if (av > pk) pk = av;
            }
            peak[cid] = pk;
        }
    }

    for (int c = 0; c < C; ++c) {
        inv_denom[c] = peak[c] > 0.0f ? (1.0f / peak[c]) : 1.0f;
    }

    for (int i = 0; i < N; ++i) {
        int cid = component_ids[i];
        float id = inv_denom[cid];
        float s0 = raw_grad_out[i * 3 + 0] * id;
        float s1 = raw_grad_out[i * 3 + 1] * id;
        float s2 = raw_grad_out[i * 3 + 2] * id;
        sum_sq[cid] += (double)s0 * (double)s0 + (double)s1 * (double)s1 + (double)s2 * (double)s2;
    }

    for (int c = 0; c < C; ++c) {
        int free_count = free_verts[c] * 3;
        if (free_count < 1) free_count = 1;
        double mean_sq = sum_sq[c] / (double)free_count;
        if (mean_sq < (double)tiny) mean_sq = (double)tiny;
        float grad_rms = peak[c] * (float)sqrt(mean_sq);
        if (grad_rms < tiny) grad_rms = tiny;
        inv_grms[c] = 1.0f / grad_rms;
        for (int k = 0; k < 3; ++k) {
            float us = expf(log_scale_in[c * 3 + k]);
            if (us < tiny) us = tiny;
            inv_uscale[c * 3 + k] = 1.0f / us;
        }
    }

    BuildFeatCompCtx feat_ctx = {
        raw_grad_out, last_grad, last_update, pinned,
        component_ids, inv_grms, inv_uscale, feat
    };
    nedo_parallel_for(N, 512, build_feat_comp_worker, &feat_ctx);
    free(heap_block);
    return 0;
}

NEDO_EXPORT int nedo_network_forward_comp(
    int N, int W, int depth,
    const float *grad_in,
    const float *last_grad,
    const float *last_update,
    const float *log_scale_in,
    const uint8_t *pinned,
    const int32_t *neighbors,
    const int32_t *row_ptr,
    const float *enc_w0, const float *enc_b0,
    const float *enc_w2, const float *enc_b2,
    const float *const *b_n1_w, const float *const *b_n1_b,
    const float *const *b_proj_w, const float *const *b_proj_b,
    const float *const *b_n2_w, const float *const *b_n2_b,
    const float *const *b_mlp_w0, const float *const *b_mlp_b0,
    const float *const *b_mlp_w2, const float *const *b_mlp_b2,
    const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0,
    const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0,
    const float *scl_w2, const float *scl_b2,
    float *raw_grad_out,
    float *update_out,
    float *log_scale_out,
    int num_components,
    const int32_t *component_ids
) {
    if (N <= 0 || W <= 0 || W > 512 || depth <= 0 || !grad_in || !last_grad || !last_update ||
        !log_scale_in || !pinned || !neighbors || !row_ptr ||
        !enc_w0 || !enc_b0 || !enc_w2 || !enc_b2 ||
        !b_n1_w || !b_n1_b || !b_proj_w || !b_proj_b ||
        !b_n2_w || !b_n2_b || !b_mlp_w0 || !b_mlp_b0 || !b_mlp_w2 || !b_mlp_b2 ||
        !out_n_w || !out_n_b || !dir_w0 || !dir_b0 || !dir_w2 || !dir_b2 ||
        !scl_w0 || !scl_b0 || !scl_w2 || !scl_b2 ||
        !raw_grad_out || !update_out || !log_scale_out) {
        return -1;
    }
    for (int d = 0; d < depth; ++d) {
        if (!b_n1_w[d] || !b_n1_b[d] || !b_proj_w[d] || !b_proj_b[d] ||
            !b_n2_w[d] || !b_n2_b[d] || !b_mlp_w0[d] || !b_mlp_b0[d] ||
            !b_mlp_w2[d] || !b_mlp_b2[d]) {
            return -1;
        }
    }
    const int num_edges_csr = row_ptr[N];
    if (num_edges_csr < 0 || num_components < 1) return -1;

    const int use_comp = (component_ids != NULL && num_components > 1);
    const int C = use_comp ? num_components : 1;
    if (use_comp && C > INT_MAX / 16) return -1;

    int comp_counts_stk[64];
    int *comp_counts = comp_counts_stk;
    int *comp_counts_heap = NULL;
    if (use_comp) {
        if (C > 64) {
            comp_counts_heap = (int *)calloc((size_t)C, sizeof(int));
            if (!comp_counts_heap) return -1;
            comp_counts = comp_counts_heap;
        } else {
            memset(comp_counts, 0, (size_t)C * sizeof(int));
        }
        for (int i = 0; i < N; ++i) {
            int cid = component_ids[i];
            if (!valid_idx(cid, C)) {
                free(comp_counts_heap);
                return -1;
            }
            comp_counts[cid]++;
        }
    }

    NEDO_LOCK(g_nn_lock);
    const int mlp_tile = 4096;
    int tile_rows = N < mlp_tile ? N : mlp_tile;
    size_t sz_feat = (size_t)N * 9u;
    size_t sz_w = (size_t)N * (size_t)W;
    size_t sz_mlp = (size_t)tile_rows * (size_t)(4 * W);
    size_t sz_pool_chunks = (size_t)NEDO_GRAD_MAX_CHUNKS * (size_t)W;
    size_t sz_pooled = (size_t)C * (size_t)W;
    size_t sz_scl_mid = (size_t)C * (size_t)W;
    size_t sz_ctrl = (size_t)C * 3u;
    size_t sz_se = (size_t)C * 3u;
    float *buf = ensure_scratch(
        sz_feat + sz_w * 3u + sz_mlp + (size_t)N * 3u + sz_pool_chunks +
        sz_pooled + sz_scl_mid + sz_ctrl + sz_se
    );
    if (!buf) {
        NEDO_UNLOCK(g_nn_lock);
        free(comp_counts_heap);
        return -1;
    }

    float *feat = buf;
    float *h = feat + sz_feat;
    float *tmp1 = h + sz_w;
    float *tmp2 = tmp1 + sz_w;
    float *mlp_mid = tmp2 + sz_w;
    float *dir_out = mlp_mid + sz_mlp;
    float *pooled_chunks = dir_out + (size_t)N * 3u;
    float *pooled = pooled_chunks + sz_pool_chunks;
    float *scl_mid = pooled + sz_pooled;
    float *ctrl_raw = scl_mid + sz_scl_mid;
    float *comp_se = ctrl_raw + sz_ctrl;

    if (network_features_comp(
            N, C, use_comp ? component_ids : NULL,
            grad_in, last_grad, last_update, log_scale_in, pinned, raw_grad_out, feat) != 0) {
        NEDO_UNLOCK(g_nn_lock);
        free(comp_counts_heap);
        return -1;
    }

    /* Input encoder + fused add_bias + LN1(block 0) */
    sgemm_nn(N, W, 9, feat, enc_w0, tmp1);
    ActBiasCtx act_enc = { W, tmp1, enc_b0 };
    nedo_parallel_for(N, 512, silu_worker, &act_enc);
    sgemm_nn(N, W, W, tmp1, enc_w2, h);
    FusedAddLnCtx enc_ln1 = { W, h, NULL, enc_b2, b_n1_w[0], b_n1_b[0], tmp1, NULL };
    nedo_parallel_for(N, 512, fused_add_ln_range_worker, &enc_ln1);

    if (!use_comp) {
        memset(pooled_chunks, 0, sz_pool_chunks * sizeof(float));
    }

    /* MeanGraphBlocks (depth >= 1): tmp1 always enters containing LN1(h) */
    for (int d = 0; d < depth; ++d) {
        CsrMeanCtx csr_ctx = { N, W, num_edges_csr, row_ptr, neighbors, tmp1, tmp2 };
        nedo_parallel_for(N, 512, csr_mean_worker, &csr_ctx);

        sgemm_nn(N, W, W, tmp2, b_proj_w[d], tmp1);
        /* Fused res_add(proj) + LN2 -> tmp1 */
        FusedAddLnCtx proj_ln2 = { W, h, tmp1, b_proj_b[d], b_n2_w[d], b_n2_b[d], tmp1, NULL };
        nedo_parallel_for(N, 512, fused_add_ln_range_worker, &proj_ln2);

        const float *next_ln_w = (d + 1 < depth) ? b_n1_w[d + 1] : out_n_w;
        const float *next_ln_b = (d + 1 < depth) ? b_n1_b[d + 1] : out_n_b;
        float *pool_target = (!use_comp && d + 1 == depth) ? pooled_chunks : NULL;

        /* Cache-tiled MLP: mlp1 -> GELU -> mlp2 -> fused res_add + next LN (+ pool on last block) */
        for (int t0 = 0; t0 < N; t0 += mlp_tile) {
            int tn = N - t0;
            if (tn > mlp_tile) tn = mlp_tile;
            const float *t_in = tmp1 + (size_t)t0 * W;
            float *t_out = tmp2 + (size_t)t0 * W;

            sgemm_nn(tn, 4 * W, W, t_in, b_mlp_w0[d], mlp_mid);
            ActBiasCtx gelu_ctx = { 4 * W, mlp_mid, b_mlp_b0[d] };
            nedo_parallel_for(tn, 256, gelu_worker, &gelu_ctx);
            sgemm_nn(tn, W, 4 * W, mlp_mid, b_mlp_w2[d], t_out);

            FusedAddLnCtx mlp_next_ln = {
                W, h + (size_t)t0 * W, t_out, b_mlp_b2[d],
                next_ln_w, next_ln_b, tmp1 + (size_t)t0 * W, pool_target
            };
            nedo_parallel_chunks(tn, 512, NEDO_GRAD_MAX_CHUNKS, fused_add_ln_chunk_worker, &mlp_next_ln);
        }
    }

    /* Direction head (tmp1 holds Output LayerNorm) */
    sgemm_nn(N, W, W, tmp1, dir_w0, tmp2);
    ActBiasCtx act_dir = { W, tmp2, dir_b0 };
    nedo_parallel_for(N, 512, silu_worker, &act_dir);
    sgemm_nn(N, 3, W, tmp2, dir_w2, dir_out);

    if (!use_comp) {
        /* Reduce per-chunk pooled features (only NEDO_GRAD_MAX_CHUNKS * W floats) */
        float inv_n = 1.0f / (float)(N > 0 ? N : 1);
        for (int j = 0; j < W; ++j) pooled[j] = pooled_chunks[j];
        for (int c = 1; c < NEDO_GRAD_MAX_CHUNKS; ++c) {
            const float *pc = pooled_chunks + (size_t)c * W;
            for (int j = 0; j < W; ++j) pooled[j] += pc[j];
        }
        for (int j = 0; j < W; ++j) pooled[j] *= inv_n;
    } else {
        memset(pooled, 0, sz_pooled * sizeof(float));
        for (int i = 0; i < N; ++i) {
            const float *NEDO_RESTRICT src = tmp1 + (size_t)i * W;
            float *NEDO_RESTRICT dst = pooled + (size_t)component_ids[i] * W;
            for (int j = 0; j < W; ++j) dst[j] += src[j];
        }
        for (int c = 0; c < C; ++c) {
            float inv_cnt = 1.0f / (float)(comp_counts[c] > 0 ? comp_counts[c] : 1);
            float *NEDO_RESTRICT dst = pooled + (size_t)c * W;
            for (int j = 0; j < W; ++j) dst[j] *= inv_cnt;
        }
    }

    sgemm_nn(C, W, W, pooled, scl_w0, scl_mid);
    for (int c = 0; c < C; ++c) {
        float *NEDO_RESTRICT sm = scl_mid + (size_t)c * W;
        for (int j = 0; j < W; ++j) sm[j] = silu_f(sm[j] + scl_b0[j]);
    }
    sgemm_nn(C, 3, W, scl_mid, scl_w2, ctrl_raw);

    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 3; ++k) {
            float ctrl = 2.0f * tanhf((ctrl_raw[c * 3 + k] + scl_b2[k]) * 0.5f) - 1.0f;
            float ls = log_scale_in[c * 3 + k] + ctrl;
            if (ls < -20.0f) ls = -20.0f;
            log_scale_out[c * 3 + k] = ls;
            comp_se[c * 3 + k] = expf(ls);
        }
    }

    if (!use_comp) {
        DirScaleCtx ds_ctx;
        ds_ctx.dir_out = dir_out;
        ds_ctx.dir_b2 = dir_b2;
        ds_ctx.update_out = update_out;
        ds_ctx.se[0] = comp_se[0];
        ds_ctx.se[1] = comp_se[1];
        ds_ctx.se[2] = comp_se[2];
        nedo_parallel_for(N, 2048, dir_scale_worker, &ds_ctx);
    } else {
        DirScaleCompCtx dsc_ctx = { dir_out, dir_b2, component_ids, comp_se, update_out };
        nedo_parallel_for(N, 2048, dir_scale_comp_worker, &dsc_ctx);
    }

    NEDO_UNLOCK(g_nn_lock);
    free(comp_counts_heap);
    return 0;
}

NEDO_EXPORT int nedo_network_forward_dn(
    int N, int W, int depth,
    const float *grad_in,
    const float *last_grad,
    const float *last_update,
    const float *log_scale_in,
    const uint8_t *pinned,
    const int32_t *neighbors,
    const int32_t *row_ptr,
    const float *enc_w0, const float *enc_b0,
    const float *enc_w2, const float *enc_b2,
    const float *const *b_n1_w, const float *const *b_n1_b,
    const float *const *b_proj_w, const float *const *b_proj_b,
    const float *const *b_n2_w, const float *const *b_n2_b,
    const float *const *b_mlp_w0, const float *const *b_mlp_b0,
    const float *const *b_mlp_w2, const float *const *b_mlp_b2,
    const float *out_n_w, const float *out_n_b,
    const float *dir_w0, const float *dir_b0,
    const float *dir_w2, const float *dir_b2,
    const float *scl_w0, const float *scl_b0,
    const float *scl_w2, const float *scl_b2,
    float *raw_grad_out,
    float *update_out,
    float *log_scale_out
) {
    return nedo_network_forward_comp(
        N, W, depth,
        grad_in, last_grad, last_update, log_scale_in,
        pinned, neighbors, row_ptr,
        enc_w0, enc_b0, enc_w2, enc_b2,
        b_n1_w, b_n1_b, b_proj_w, b_proj_b, b_n2_w, b_n2_b,
        b_mlp_w0, b_mlp_b0, b_mlp_w2, b_mlp_b2,
        out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2,
        scl_w0, scl_b0, scl_w2, scl_b2,
        raw_grad_out, update_out, log_scale_out,
        1, NULL
    );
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
    const float *n1_w[1] = { b0_n1_w };
    const float *n1_b[1] = { b0_n1_b };
    const float *proj_w[1] = { b0_proj_w };
    const float *proj_b[1] = { b0_proj_b };
    const float *n2_w[1] = { b0_n2_w };
    const float *n2_b[1] = { b0_n2_b };
    const float *mlp_w0[1] = { b0_mlp_w0 };
    const float *mlp_b0[1] = { b0_mlp_b0 };
    const float *mlp_w2[1] = { b0_mlp_w2 };
    const float *mlp_b2[1] = { b0_mlp_b2 };
    return nedo_network_forward_dn(
        N, W, 1,
        grad_in, last_grad, last_update, log_scale_in,
        pinned, neighbors, row_ptr,
        enc_w0, enc_b0, enc_w2, enc_b2,
        n1_w, n1_b, proj_w, proj_b, n2_w, n2_b,
        mlp_w0, mlp_b0, mlp_w2, mlp_b2,
        out_n_w, out_n_b,
        dir_w0, dir_b0, dir_w2, dir_b2,
        scl_w0, scl_b0, scl_w2, scl_b2,
        raw_grad_out, update_out, log_scale_out
    );
}

NEDO_EXPORT const char *nedo_backend_info(void) {
#if NEDO_USE_ACCELERATE && NEDO_USE_GCD
    return "Native C99 + Accelerate BLAS + GCD Multi-Core";
#elif NEDO_USE_ACCELERATE
    return "Native C99 + Apple Accelerate BLAS";
#elif NEDO_USE_WIN32_TP
#if NEDO_ARCH_X64
    if (nedo_cpu_has_avx2_fma()) return "Native C99 + Win32 ThreadPool + AVX2/FMA GEMM";
#endif
    return "Native C99 + Win32 ThreadPool + Tiled GEMM";
#elif NEDO_USE_PTHREAD
#if NEDO_ARCH_X64
    if (nedo_cpu_has_avx2_fma()) return "Native C99 + Pthread Multi-Core + AVX2/FMA GEMM";
#endif
    return "Native C99 + Pthread Multi-Core + Tiled GEMM";
#else
    return "Native C99 + Tiled GEMM";
#endif
}
