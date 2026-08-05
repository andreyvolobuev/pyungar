/**
 * CFR+ solver in C — implementation.
 *
 * Mirrors lookahead.py:_compute() exactly, but runs natively without
 * Python interpreter overhead. Uses Apple Accelerate for BLAS (sgemm).
 * Parallelized across all cores (GCD on macOS, OpenMP on Linux) — auto-
 * detected, nothing to configure.
 *
 * Build:
 *   macOS:  gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -ffp-contract=off \
 *           -framework Accelerate -o libcfr.dylib cfr_solver.c
 *   Linux:  gcc -O3 -march=native -fopenmp -shared -fPIC -ffp-contract=off \
 *           -Wl,--no-as-needed -lmkl_rt -o libcfr.so cfr_solver.c
 *           (omit -fopenmp to build serial; the solver still works, just slower)
 */

#include "cfr_solver.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdio.h>

/* Metal offload of the terminal GEMMs (macOS play-time builds only; see
 * cfr_metal.h). Compile with -DCFR_USE_METAL plus cfr_metal.m to enable. */
#ifdef CFR_USE_METAL
#include "cfr_metal.h"
#endif

/* --- multicore parallelism ----------------------------------------------
 * PARALLEL_FOR(N, i, STMT) runs STMT for i in [0,N) across all available
 * cores. Backend is chosen at compile time; all auto-detect the core count
 * (nothing to configure):
 *   - macOS:  Grand Central Dispatch (built in)
 *   - Linux:  OpenMP   (build with -fopenmp; otherwise falls back to serial)
 *   - else:   serial
 * Set CFR_NO_PARALLEL=1 at runtime to force single-threaded (correctness
 * checks). STMT must touch only its own i-th slice — that is what makes the
 * terminal groups / same-depth nodes safe to run concurrently. */
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#define PARALLEL_FOR(N, IVAR, STMT) \
    dispatch_apply((size_t)(N), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), \
                   ^(size_t IVAR) { STMT; })
#elif defined(_OPENMP)
#include <omp.h>
#define PARALLEL_FOR(N, IVAR, STMT) \
    do { _Pragma("omp parallel for schedule(dynamic)") \
         for (long IVAR = 0; IVAR < (long)(N); IVAR++) { STMT; } } while (0)
#else
#define PARALLEL_FOR(N, IVAR, STMT) \
    do { for (long IVAR = 0; IVAR < (long)(N); IVAR++) { STMT; } } while (0)
#endif

/* Set CFR_NO_PARALLEL=1 to force single-threaded (for correctness checks). */
static int g_parallel = -1;
static inline int use_parallel(void) {
    if (g_parallel < 0) g_parallel = getenv("CFR_NO_PARALLEL") ? 0 : 1;
    return g_parallel;
}

/* --- optional per-pass profiling (set CFR_PROFILE=1) --- */
static double g_t_fwd = 0, g_t_term = 0, g_t_back = 0, g_t_avg = 0;
static double g_t_mgather = 0, g_t_mcommit = 0, g_t_mcpu = 0,
              g_t_mwait = 0, g_t_mscatter = 0;
static int g_profile = -1;
static inline double _now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#elif __has_include(<cblas.h>)
#include <cblas.h>
#else
#define USE_MANUAL_BLAS 1
#endif

/* ------------------------------------------------------------------ */
/* Inline vector operations on float arrays of length HC              */
/* Compiler auto-vectorizes these with -O2 on ARM (NEON).             */
/* ------------------------------------------------------------------ */

static inline void vec_zero(float* dst, int n) {
    memset(dst, 0, n * sizeof(float));
}

static inline void vec_copy(float* dst, const float* src, int n) {
    memcpy(dst, src, n * sizeof(float));
}

static inline void vec_add(float* dst, const float* src, int n) {
    for (int i = 0; i < n; i++) dst[i] += src[i];
}

static inline void vec_sub(float* dst, const float* src, int n) {
    for (int i = 0; i < n; i++) dst[i] -= src[i];
}

static inline void vec_mul(float* dst, const float* a, const float* b, int n) {
    for (int i = 0; i < n; i++) dst[i] = a[i] * b[i];
}

static inline void vec_mul_scalar(float* dst, float s, int n) {
    for (int i = 0; i < n; i++) dst[i] *= s;
}

static inline void vec_add_scaled(float* dst, const float* src, float alpha, int n) {
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
}

static inline void vec_clamp_min(float* dst, float minval, int n) {
    for (int i = 0; i < n; i++) {
        if (dst[i] < minval) dst[i] = minval;
    }
}

static inline void vec_div(float* dst, const float* num, const float* den, int n) {
    for (int i = 0; i < n; i++) dst[i] = num[i] / den[i];
}

static inline void vec_div_inplace(float* dst, const float* den, int n) {
    for (int i = 0; i < n; i++) dst[i] /= den[i];
}

/* ------------------------------------------------------------------ */
/* Batched matrix multiply using Accelerate (or fallback)             */
/* ------------------------------------------------------------------ */

/**
 * C = A * B where A is (m, k), B is (k, n), C is (m, n).
 * All row-major.
 */
static void matmul(const float* A, const float* B, float* C,
                   int m, int k, int n) {
#ifdef USE_MANUAL_BLAS
    memset(C, 0, m * n * sizeof(float));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < k; j++) {
            float a_ij = A[i * k + j];
            if (a_ij == 0.0f) continue;
            for (int l = 0; l < n; l++) {
                C[i * n + l] += a_ij * B[j * n + l];
            }
        }
    }
#else
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0f, A, k, B, n, 0.0f, C, n);
#endif
}

/* ------------------------------------------------------------------ */
/* Fold-terminal fast path: O(HC) reduction instead of O(HC^2) matmul */
/*                                                                    */
/* The fold matrix is just the non-collision mask: fold[i][j] = 1 iff */
/* hands i,j share no card and both are board-valid. So               */
/*   (r @ fold)[i] = valid(i) * (sum(r) - cardsum[c1_i] - cardsum[c2_i] + r[i]) */
/* where cardsum[c] = sum of r over hands containing card c, and the  */
/* +r[i] corrects inclusion-exclusion (hand i counted in both sums).  */
/* Verified bit-exact against the matmul in _test_fold.py.            */
/* ------------------------------------------------------------------ */
static int g_hand_c0[HC];
static int g_hand_c1[HC];
static int g_hand_cards_ready = 0;

static void init_hand_cards(void) {
    if (g_hand_cards_ready) return;
    int idx = 0;
    for (int a = 0; a < 52; a++)
        for (int b = a + 1; b < 52; b++) {
            g_hand_c0[idx] = a;
            g_hand_c1[idx] = b;
            idx++;
        }
    g_hand_cards_ready = 1;
}

/* out[i] = (r @ fold_matrix)[i] in O(HC); r is zeroed on invalid hands. */
static void fold_reduce_row(const float* r, const float* valid, float* out) {
    double total = 0.0;
    double card_sum[52];
    for (int c = 0; c < 52; c++) card_sum[c] = 0.0;
    for (int h = 0; h < HC; h++) {
        double rh = (double)r[h];
        total += rh;
        card_sum[g_hand_c0[h]] += rh;
        card_sum[g_hand_c1[h]] += rh;
    }
    for (int i = 0; i < HC; i++) {
        if (valid[i] != 0.0f)
            out[i] = (float)(total - card_sum[g_hand_c0[i]]
                                   - card_sum[g_hand_c1[i]] + (double)r[i]);
        else
            out[i] = 0.0f;
    }
}

/* Fused fold row: reads the node's range in place and writes the node's
 * CFVs in place, folding the sign and pot into one multiply. Bit-identical
 * to fold_reduce_row + negate + pot-scale + copy: for IEEE floats,
 * (-v) * pot == v * (-pot), so passing scale = ±pot preserves every bit
 * while skipping four full-width scratch passes per row. */
static void fold_reduce_row_scaled(const float* r, const float* valid,
                                   float* out, float scale) {
    double total = 0.0;
    double card_sum[52];
    for (int c = 0; c < 52; c++) card_sum[c] = 0.0;
    for (int h = 0; h < HC; h++) {
        double rh = (double)r[h];
        total += rh;
        card_sum[g_hand_c0[h]] += rh;
        card_sum[g_hand_c1[h]] += rh;
    }
    for (int i = 0; i < HC; i++) {
        if (valid[i] != 0.0f)
            out[i] = (float)(total - card_sum[g_hand_c0[i]]
                                   - card_sum[g_hand_c1[i]] + (double)r[i])
                     * scale;
        else
            out[i] = 0.0f;
    }
}

/* ------------------------------------------------------------------ */
/* Helper: access node state                                          */
/* ------------------------------------------------------------------ */

/* ranges[node][player][hand] */
static inline float* node_ranges(CFRTree* t, int node, int player) {
    return t->ranges + node * 2 * HC + player * HC;
}

/* cfvs[node][player][hand] */
static inline float* node_cfvs(CFRTree* t, int node, int player) {
    return t->cfvs + node * 2 * HC + player * HC;
}

/* avg_cfvs[node][player][hand] */
static inline float* node_avg_cfvs(CFRTree* t, int node, int player) {
    return t->avg_cfvs + node * 2 * HC + player * HC;
}

/* regrets[action_offset + action][hand] */
static inline float* node_regrets(CFRTree* t, int node, int action) {
    return t->regrets + (t->action_offset[node] + action) * HC;
}

static inline float* node_strategy(CFRTree* t, int node, int action) {
    return t->strategy + (t->action_offset[node] + action) * HC;
}

static inline float* node_avg_strategy(CFRTree* t, int node, int action) {
    return t->avg_strategy + (t->action_offset[node] + action) * HC;
}

static inline float* node_pos_regrets(CFRTree* t, int node, int action) {
    return t->pos_regrets + (t->action_offset[node] + action) * HC;
}

/* Child node index */
static inline int node_child(CFRTree* t, int node, int child_idx) {
    return t->children_list[t->first_child_offset[node] + child_idx];
}

/* Hand mask for chance child */
static inline float* chance_hand_mask(CFRTree* t, int node, int child_idx) {
    return t->hand_masks + (t->first_child_offset[node] + child_idx) * HC;
}

/* ------------------------------------------------------------------ */
/* Depth-layer structure for parallelizing forward/backward passes.    */
/* Nodes at the same BFS depth are independent (each reads its parent / */
/* children at adjacent depths, writes only its own / its children's    */
/* state), so a whole layer can be processed concurrently.              */
/* ------------------------------------------------------------------ */
typedef struct {
    int max_depth;
    int** fwd; int* fwd_cnt;   /* forward nodes by depth (shallow -> deep) */
    int** bwd; int* bwd_cnt;   /* backward nodes by depth */
    int*  _depth;              /* [num_nodes] backing */
} LayerInfo;

static void build_layers(CFRTree* tree, int root, LayerInfo* li) {
    int N = tree->num_nodes;
    int* depth = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) depth[i] = -1;
    int* queue = (int*)malloc(N * sizeof(int));
    int qh = 0, qt = 0, maxd = 0;
    depth[root] = 0; queue[qt++] = root;
    while (qh < qt) {
        int n = queue[qh++];
        int d = depth[n];
        if (d > maxd) maxd = d;
        int nc = tree->num_children[n];
        for (int c = 0; c < nc; c++) {
            int ch = node_child(tree, n, c);
            if (depth[ch] < 0) { depth[ch] = d + 1; queue[qt++] = ch; }
        }
    }
    free(queue);
    li->max_depth = maxd;
    li->_depth = depth;
    li->fwd = (int**)calloc(maxd + 1, sizeof(int*));
    li->bwd = (int**)calloc(maxd + 1, sizeof(int*));
    li->fwd_cnt = (int*)calloc(maxd + 1, sizeof(int));
    li->bwd_cnt = (int*)calloc(maxd + 1, sizeof(int));
    for (int fi = 0; fi < tree->forward_count; fi++) {
        int n = tree->forward_order[fi];
        if (tree->num_children[n] == 0) continue;
        li->fwd_cnt[depth[n]]++;
    }
    for (int bi = 0; bi < tree->backward_count; bi++) {
        int n = tree->backward_order[bi];
        if (tree->num_children[n] == 0) continue;
        li->bwd_cnt[depth[n]]++;
    }
    for (int d = 0; d <= maxd; d++) {
        li->fwd[d] = li->fwd_cnt[d] ? (int*)malloc(li->fwd_cnt[d] * sizeof(int)) : NULL;
        li->bwd[d] = li->bwd_cnt[d] ? (int*)malloc(li->bwd_cnt[d] * sizeof(int)) : NULL;
    }
    int* fpos = (int*)calloc(maxd + 1, sizeof(int));
    for (int fi = 0; fi < tree->forward_count; fi++) {
        int n = tree->forward_order[fi];
        if (tree->num_children[n] == 0) continue;
        int d = depth[n]; li->fwd[d][fpos[d]++] = n;
    }
    int* bpos = (int*)calloc(maxd + 1, sizeof(int));
    for (int bi = 0; bi < tree->backward_count; bi++) {
        int n = tree->backward_order[bi];
        if (tree->num_children[n] == 0) continue;
        int d = depth[n]; li->bwd[d][bpos[d]++] = n;
    }
    free(fpos); free(bpos);
}

static void free_layers(LayerInfo* li) {
    for (int d = 0; d <= li->max_depth; d++) { free(li->fwd[d]); free(li->bwd[d]); }
    free(li->fwd); free(li->bwd); free(li->fwd_cnt); free(li->bwd_cnt); free(li->_depth);
}

/* Threshold below which spawning GCD tasks costs more than it saves. */
#define PAR_MIN 8

/* ------------------------------------------------------------------ */
/* Forward pass                                                       */
/* ------------------------------------------------------------------ */

/* Process one forward node. Scratch (sum_buf) is a per-call local so the
 * function is reentrant and safe to run concurrently across a depth layer. */
static void forward_node(CFRTree* tree, int n) {
    int nc = tree->num_children[n];
    if (nc == 0) return;  /* terminal or leaf */

    int ntype = tree->node_type[n];

    if (ntype == NODE_CHANCE) {
        /* Same-street chance: multiply ranges by hand masks */
        for (int c = 0; c < nc; c++) {
            int child = node_child(tree, n, c);
            float* mask = chance_hand_mask(tree, n, c);
            vec_mul(node_ranges(tree, child, 0),
                    node_ranges(tree, n, 0), mask, HC);
            vec_mul(node_ranges(tree, child, 1),
                    node_ranges(tree, n, 1), mask, HC);
        }
        return;
    }

    /* Decision node: regret matching + range propagation */
    int na = tree->num_actions[n];
    int acting = tree->current_player[n];
    int opponent = 1 - acting;

    float sum_buf[HC];  /* per-call local (thread-safe) */

    /* Regret matching: strategy = clamp(regrets, 1e-9) / sum. The clamped
     * values go straight into the strategy rows and are normalized in
     * place — the old pos_regrets intermediate cost two extra full-width
     * DRAM streams per action for identical per-element arithmetic. */
    vec_zero(sum_buf, HC);
    for (int a = 0; a < na; a++) {
        float* reg = node_regrets(tree, n, a);
        float* strat = node_strategy(tree, n, a);
        for (int h = 0; h < HC; h++) {
            float r = reg[h] < 1e-9f ? 1e-9f : reg[h];
            strat[h] = r;
            sum_buf[h] += r;
        }
    }
    for (int a = 0; a < na; a++) {
        float* strat = node_strategy(tree, n, a);
        for (int h = 0; h < HC; h++) strat[h] = strat[h] / sum_buf[h];
    }

    /* Range propagation */
    float* parent_range_opp = node_ranges(tree, n, opponent);
    float* parent_range_act = node_ranges(tree, n, acting);
    for (int a = 0; a < na; a++) {
        int child = node_child(tree, n, a);
        float* strat = node_strategy(tree, n, a);
        vec_copy(node_ranges(tree, child, opponent), parent_range_opp, HC);
        vec_mul(node_ranges(tree, child, acting),
                parent_range_act, strat, HC);
    }
}

static void forward_pass(CFRTree* tree, LayerInfo* li) {
    if (use_parallel() && li) {
        for (int d = 0; d <= li->max_depth; d++) {
            int cnt = li->fwd_cnt[d];
            int* nodes = li->fwd[d];
            if (cnt >= PAR_MIN) {
                PARALLEL_FOR(cnt, i, forward_node(tree, nodes[i]));
            } else {
                for (int i = 0; i < cnt; i++) forward_node(tree, nodes[i]);
            }
        }
    } else {
        for (int fi = 0; fi < tree->forward_count; fi++)
            forward_node(tree, tree->forward_order[fi]);
    }
}

/* ------------------------------------------------------------------ */
/* Terminal evaluation                                                */
/* ------------------------------------------------------------------ */

/* Gather node ranges into the packed rows: [0..n) hold r0, [n..2n) hold r1
 * (result rows land as c1 then c0). CPU side of the compacted GEMM; also the
 * pre-stage when the GEMM itself runs on Metal. */
static void packed_gather(CFRTree* tree, TerminalGroup* grp) {
    int n = grp->num_nodes;
    int nv = grp->num_valid;
    const int* idx = grp->valid_idx;
    for (int i = 0; i < n; i++) {
        int nd = grp->node_indices[i];
        const float* R0 = node_ranges(tree, nd, 0);
        const float* R1 = node_ranges(tree, nd, 1);
        float* p0 = grp->r01p + (size_t)i * nv;
        float* p1 = grp->r01p + (size_t)(n + i) * nv;
        for (int a = 0; a < nv; a++) {
            p0[a] = R0[idx[a]];
            p1[a] = R1[idx[a]];
        }
    }
}

/* Scatter packed GEMM results back to node CFVs with the pot scale. */
static void packed_scatter(CFRTree* tree, TerminalGroup* grp) {
    int n = grp->num_nodes;
    int nv = grp->num_valid;
    const int* idx = grp->valid_idx;
    for (int i = 0; i < n; i++) {
        int nd = grp->node_indices[i];
        float ps = grp->pot_sizes[i];
        float* C0 = node_cfvs(tree, nd, 0);
        float* C1 = node_cfvs(tree, nd, 1);
        vec_zero(C0, HC);
        vec_zero(C1, HC);
        const float* pc1 = grp->c01p + (size_t)i * nv;
        const float* pc0 = grp->c01p + (size_t)(n + i) * nv;
        for (int a = 0; a < nv; a++) {
            C1[idx[a]] = pc1[a] * ps;
            C0[idx[a]] = pc0[a] * ps;
        }
    }
}

/* Evaluate one terminal group. Independent of every other group (own scratch,
 * own nodes; the equity matrix is read-only/shared), so groups parallelize. */
static void terminal_eval_group(CFRTree* tree, TerminalGroup* grp) {
    int n = grp->num_nodes;

    if (!grp->is_fold && grp->packed_matrix != NULL) {
        /* Compacted call path: gather board-valid entries, one sgemm on the
         * packed nv x nv matrix (r0 rows stacked over r1 rows), scatter back.
         * Blocked hands' matrix rows/cols are exactly zero, so skipping them
         * changes nothing but the float summation order. */
        packed_gather(tree, grp);
        matmul(grp->r01p, grp->packed_matrix, grp->c01p,
               2 * n, grp->num_valid, grp->num_valid);
        packed_scatter(tree, grp);
        return;
    }

    if (grp->is_fold && grp->valid_mask != NULL) {
        /* Fold terminals, fused: O(HC) reduction reading node ranges in
         * place and writing pot-scaled, folder-negated CFVs in place —
         * no r0/r1/c0/c1 round trips (~450MB of DRAM streams per
         * iteration on the pot=100 turn tree). */
        for (int i = 0; i < n; i++) {
            int nd = grp->node_indices[i];
            float ps = grp->pot_sizes[i];
            fold_reduce_row_scaled(node_ranges(tree, nd, 0), grp->valid_mask,
                                   node_cfvs(tree, nd, 1),
                                   grp->folding_player == 1 ? -ps : ps);
            fold_reduce_row_scaled(node_ranges(tree, nd, 1), grp->valid_mask,
                                   node_cfvs(tree, nd, 0),
                                   grp->folding_player == 0 ? -ps : ps);
        }
        return;
    }

    /* Copy ranges into scratch buffers */
    for (int i = 0; i < n; i++) {
        int nd = grp->node_indices[i];
        vec_copy(grp->r0 + i * HC, node_ranges(tree, nd, 0), HC);
        vec_copy(grp->r1 + i * HC, node_ranges(tree, nd, 1), HC);
    }

    {
        /* c1 = r0 @ matrix, c0 = r1 @ matrix */
        matmul(grp->r0, grp->matrix, grp->c1, n, HC, HC);
        matmul(grp->r1, grp->matrix, grp->c0, n, HC, HC);
    }

    /* Fold: negate the folding player's CFVs */
    if (grp->is_fold) {
        if (grp->folding_player == 0) {
            for (int i = 0; i < n * HC; i++) grp->c0[i] = -grp->c0[i];
        } else {
            for (int i = 0; i < n * HC; i++) grp->c1[i] = -grp->c1[i];
        }
    }

    /* Multiply by pot sizes */
    for (int i = 0; i < n; i++) {
        float ps = grp->pot_sizes[i];
        vec_mul_scalar(grp->c0 + i * HC, ps, HC);
        vec_mul_scalar(grp->c1 + i * HC, ps, HC);
    }

    /* Copy CFVs back to nodes */
    for (int i = 0; i < n; i++) {
        int nd = grp->node_indices[i];
        vec_copy(node_cfvs(tree, nd, 0), grp->c0 + i * HC, HC);
        vec_copy(node_cfvs(tree, nd, 1), grp->c1 + i * HC, HC);
    }
}

#ifdef CFR_USE_METAL
/* CPU half while the GPU half runs: fold groups + FUSED gather/gemm/scatter
 * for the CPU-assigned call groups (fusing keeps compute and memory
 * interleaved — a separate gather barrier measured ~6x slower). */
static void metal_cpu_stage(CFRTree* tree, long g) {
    TerminalGroup* grp = &tree->terminal_groups[g];
    if (!grp->is_fold && grp->packed_matrix != NULL) {
        if (grp->gpu) return;                   /* GPU owns this one entirely */
        packed_gather(tree, grp);
        matmul(grp->r01p, grp->packed_matrix, grp->c01p,
               2 * grp->num_nodes, grp->num_valid, grp->num_valid);
        packed_scatter(tree, grp);
    } else {
        terminal_eval_group(tree, grp);
    }
}
#endif

static void terminal_eval(CFRTree* tree, void* mctx) {
    init_hand_cards();
    int ng = tree->num_terminal_groups;

#ifdef CFR_USE_METAL
    if (mctx != NULL) {
        double m0 = g_profile ? _now() : 0;
        /* GPU half is self-contained (gather kernel -> GEMM -> scatter
         * kernel reading/writing the shared ranges/cfvs arrays). */
        cfr_metal_commit(mctx);
        double m1 = g_profile ? _now() : 0;
        if (use_parallel() && ng > 1) {
            PARALLEL_FOR(ng, g, metal_cpu_stage(tree, g));
        } else {
            for (int g = 0; g < ng; g++) metal_cpu_stage(tree, g);
        }
        double m2 = g_profile ? _now() : 0;
        cfr_metal_wait(mctx);
        if (g_profile) {
            g_t_mcommit += m1 - m0;
            g_t_mcpu += m2 - m1;
            g_t_mwait += _now() - m2;
        }
        return;
    }
#else
    (void)mctx;
#endif

    if (use_parallel() && ng > 1) {
        PARALLEL_FOR(ng, g, terminal_eval_group(tree, &tree->terminal_groups[g]));
    } else {
        for (int g = 0; g < ng; g++) {
            terminal_eval_group(tree, &tree->terminal_groups[g]);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Backward pass + regret update                                      */
/* ------------------------------------------------------------------ */

/* Process one backward node. Scratch (temp) is a per-call local so the
 * function is reentrant and safe to run concurrently across a depth layer. */
static void backward_node(CFRTree* tree, int n) {
    int nc = tree->num_children[n];
    if (nc == 0) return;

    int ntype = tree->node_type[n];

    /* Zero this node's CFVs before accumulation */
    vec_zero(node_cfvs(tree, n, 0), HC);
    vec_zero(node_cfvs(tree, n, 1), HC);

    if (ntype == NODE_CHANCE) {
        /* Sum children CFVs */
        for (int c = 0; c < nc; c++) {
            int child = node_child(tree, n, c);
            vec_add(node_cfvs(tree, n, 0), node_cfvs(tree, child, 0), HC);
            vec_add(node_cfvs(tree, n, 1), node_cfvs(tree, child, 1), HC);
        }

        /* Divide by chance denominator */
        float* denom = tree->chance_denom + n * HC;
        vec_div_inplace(node_cfvs(tree, n, 0), denom, HC);
        vec_div_inplace(node_cfvs(tree, n, 1), denom, HC);
        return;
    }

    /* Decision node: accumulate CFVs and update regrets */
    int acting = tree->current_player[n];
    int opponent = 1 - acting;
    float* cfv_act = node_cfvs(tree, n, acting);
    float* cfv_opp = node_cfvs(tree, n, opponent);
    float temp[HC];  /* per-call local (thread-safe) */

    int na = tree->num_actions[n];
    for (int a = 0; a < na; a++) {
        int child = node_child(tree, n, a);
        float* child_cfv_act = node_cfvs(tree, child, acting);
        float* child_cfv_opp = node_cfvs(tree, child, opponent);
        float* strat = node_strategy(tree, n, a);

        /* cfv[acting] += strategy[a] * child.cfvs[acting] */
        vec_mul(temp, strat, child_cfv_act, HC);
        vec_add(cfv_act, temp, HC);

        /* cfv[opponent] += child.cfvs[opponent] */
        vec_add(cfv_opp, child_cfv_opp, HC);
    }

    /* Regret update (CFR+), one pass: max(0, (reg + child_cfv) - cfv) —
     * identical per-element sequence to the old add / sub / clamp trio. */
    for (int a = 0; a < na; a++) {
        int child = node_child(tree, n, a);
        float* reg = node_regrets(tree, n, a);
        float* child_cfv_act = node_cfvs(tree, child, acting);
        for (int h = 0; h < HC; h++) {
            float v = (reg[h] + child_cfv_act[h]) - cfv_act[h];
            reg[h] = v < 0.0f ? 0.0f : v;
        }
    }
}

static void backward_pass(CFRTree* tree, LayerInfo* li) {
    if (use_parallel() && li) {
        for (int d = li->max_depth; d >= 0; d--) {
            int cnt = li->bwd_cnt[d];
            int* nodes = li->bwd[d];
            if (cnt >= PAR_MIN) {
                PARALLEL_FOR(cnt, i, backward_node(tree, nodes[i]));
            } else {
                for (int i = 0; i < cnt; i++) backward_node(tree, nodes[i]);
            }
        }
    } else {
        for (int bi = 0; bi < tree->backward_count; bi++)
            backward_node(tree, tree->backward_order[bi]);
    }
}

/* ------------------------------------------------------------------ */
/* Average accumulation (root + immediate children only)              */
/* ------------------------------------------------------------------ */

static void accumulate_avg(CFRTree* tree, const CFRParams* params,
                           int iteration) {
    float w = params->linear_averaging
              ? (float)(iteration - params->skip_iters)
              : 1.0f;

    int root = params->root_node;

    /* Root strategy */
    if (tree->node_type[root] == NODE_DECISION) {
        int na = tree->num_actions[root];
        for (int a = 0; a < na; a++) {
            vec_add_scaled(node_avg_strategy(tree, root, a),
                           node_strategy(tree, root, a), w, HC);
        }
    }

    /* Root CFVs */
    vec_add_scaled(node_avg_cfvs(tree, root, 0),
                   node_cfvs(tree, root, 0), w, HC);
    vec_add_scaled(node_avg_cfvs(tree, root, 1),
                   node_cfvs(tree, root, 1), w, HC);

    /* Children CFVs */
    int nc = tree->num_children[root];
    for (int c = 0; c < nc; c++) {
        int child = node_child(tree, root, c);
        vec_add_scaled(node_avg_cfvs(tree, child, 0),
                       node_cfvs(tree, child, 0), w, HC);
        vec_add_scaled(node_avg_cfvs(tree, child, 1),
                       node_cfvs(tree, child, 1), w, HC);

        /* If child is chance, also accumulate grandchildren */
        if (tree->node_type[child] == NODE_CHANCE) {
            int ngc = tree->num_children[child];
            for (int gc = 0; gc < ngc; gc++) {
                int grandchild = node_child(tree, child, gc);
                vec_add_scaled(node_avg_cfvs(tree, grandchild, 0),
                               node_cfvs(tree, grandchild, 0), w, HC);
                vec_add_scaled(node_avg_cfvs(tree, grandchild, 1),
                               node_cfvs(tree, grandchild, 1), w, HC);
            }
        } else if (tree->node_type[child] == NODE_DECISION) {
            /* The street can also close on the opponent's check/call after
             * our action; continual re-solving reads per-board CFVs at
             * [our action -> their close -> chance card]. Mirror of
             * lookahead.py's averaging. */
            int ngc = tree->num_children[child];
            for (int gc = 0; gc < ngc; gc++) {
                int grandchild = node_child(tree, child, gc);
                if (tree->node_type[grandchild] != NODE_CHANCE) continue;
                int nb = tree->num_children[grandchild];
                for (int b = 0; b < nb; b++) {
                    int board_node = node_child(tree, grandchild, b);
                    vec_add_scaled(node_avg_cfvs(tree, board_node, 0),
                                   node_cfvs(tree, board_node, 0), w, HC);
                    vec_add_scaled(node_avg_cfvs(tree, board_node, 1),
                                   node_cfvs(tree, board_node, 1), w, HC);
                }
            }
        }
    }

    tree->avg_weight += w;
}

/* ------------------------------------------------------------------ */
/* Normalize averages                                                 */
/* ------------------------------------------------------------------ */

static void normalize_avg(CFRTree* tree, const CFRParams* params) {
    if (tree->avg_weight <= 0.0f) return;
    float inv_w = 1.0f / tree->avg_weight;

    int root = params->root_node;

    /* Normalize root avg_strategy */
    if (tree->node_type[root] == NODE_DECISION) {
        int na = tree->num_actions[root];
        /* Normalize so that strategy sums to 1 per hand */
        for (int h = 0; h < HC; h++) {
            float s = 0.0f;
            for (int a = 0; a < na; a++) {
                s += node_avg_strategy(tree, root, a)[h];
            }
            if (s > 0.0f) {
                float inv_s = 1.0f / s;
                for (int a = 0; a < na; a++) {
                    node_avg_strategy(tree, root, a)[h] *= inv_s;
                }
            } else {
                float uniform = 1.0f / na;
                for (int a = 0; a < na; a++) {
                    node_avg_strategy(tree, root, a)[h] = uniform;
                }
            }
        }
    }

    /* Normalize root avg_cfvs */
    vec_mul_scalar(node_avg_cfvs(tree, root, 0), inv_w, HC);
    vec_mul_scalar(node_avg_cfvs(tree, root, 1), inv_w, HC);

    /* Normalize children avg_cfvs */
    int nc = tree->num_children[root];
    for (int c = 0; c < nc; c++) {
        int child = node_child(tree, root, c);
        vec_mul_scalar(node_avg_cfvs(tree, child, 0), inv_w, HC);
        vec_mul_scalar(node_avg_cfvs(tree, child, 1), inv_w, HC);

        if (tree->node_type[child] == NODE_CHANCE) {
            int ngc = tree->num_children[child];
            for (int gc = 0; gc < ngc; gc++) {
                int grandchild = node_child(tree, child, gc);
                vec_mul_scalar(node_avg_cfvs(tree, grandchild, 0), inv_w, HC);
                vec_mul_scalar(node_avg_cfvs(tree, grandchild, 1), inv_w, HC);
            }
        } else if (tree->node_type[child] == NODE_DECISION) {
            /* Mirror of accumulate_avg: per-board CFVs behind the
             * opponent's street-closing check/call. */
            int ngc = tree->num_children[child];
            for (int gc = 0; gc < ngc; gc++) {
                int grandchild = node_child(tree, child, gc);
                if (tree->node_type[grandchild] != NODE_CHANCE) continue;
                int nb = tree->num_children[grandchild];
                for (int b = 0; b < nb; b++) {
                    int board_node = node_child(tree, grandchild, b);
                    vec_mul_scalar(node_avg_cfvs(tree, board_node, 0), inv_w, HC);
                    vec_mul_scalar(node_avg_cfvs(tree, board_node, 1), inv_w, HC);
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                         */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* CFR-D gadget: reconstructs the opponent's range each iteration from  */
/* a counterfactual-value bound. Mirrors cfrd_gadget.py exactly. Each   */
/* hand plays a two-action game (Follow into the subgame / Terminate    */
/* and take the guaranteed value); regret-matching+ gives follow-       */
/* through probabilities that serve as the opponent's reach (range).    */
/* ------------------------------------------------------------------ */
#define GADGET_EPS 1e-8f
typedef struct {
    float play_reg[HC];
    float term_reg[HC];
    float play_strat[HC];
    float term_strat[HC];
} GadgetState;

static void gadget_init(GadgetState* g, const float* mask) {
    for (int h = 0; h < HC; h++) {
        g->play_reg[h]   = 0.0f;
        g->term_reg[h]   = 0.0f;
        g->play_strat[h] = 0.0f;       /* play_strategy starts at 0 */
        g->term_strat[h] = mask[h];    /* terminate_strategy starts at range_mask */
    }
}

/* Conservative warm-start: seed the gadget from a warm range (mirrors
 * cfrd_gadget.py:set_warm_start_range). play_strategy = warm*mask clamped to
 * [0,1]; terminate = (1-play)*mask; regrets = the strategies floored at eps. */
static void gadget_init_warm(GadgetState* g, const float* warm, const float* mask) {
    for (int h = 0; h < HC; h++) {
        float ps = warm[h] * mask[h];
        if (ps < 0.0f) ps = 0.0f;
        if (ps > 1.0f) ps = 1.0f;
        float ts = (1.0f - ps) * mask[h];
        g->play_strat[h] = ps;
        g->term_strat[h] = ts;
        g->play_reg[h] = ps < GADGET_EPS ? GADGET_EPS : ps;
        g->term_reg[h] = ts < GADGET_EPS ? GADGET_EPS : ts;
    }
}

/* One gadget step: read the opponent's current root CFVs (play values),
 * update follow/terminate regrets, and write the resulting follow-through
 * probabilities into the opponent's root range. Runs once per iteration,
 * before the forward pass — exactly where _compute() invokes it. */
static void gadget_step(CFRTree* tree, const CFRParams* p, GadgetState* g) {
    int root = p->root_node;
    int opp = p->gadget_player;
    float* play_values = node_cfvs(tree, root, opp);   /* current opp root CFVs */
    const float* term_values = p->gadget_terminate;
    const float* mask = p->gadget_mask;
    float* opp_range = node_ranges(tree, root, opp);
    for (int h = 0; h < HC; h++) {
        float total = play_values[h] * g->play_strat[h]
                    + term_values[h] * g->term_strat[h];
        float pr = g->play_reg[h] + (play_values[h] - total);
        float tr = g->term_reg[h] + (term_values[h] - total);
        if (pr < GADGET_EPS) pr = GADGET_EPS;
        if (tr < GADGET_EPS) tr = GADGET_EPS;
        g->play_reg[h] = pr;
        g->term_reg[h] = tr;
        float inv = mask[h] / (pr + tr);   /* normalize, then mask in one step */
        g->play_strat[h] = pr * inv;
        g->term_strat[h] = tr * inv;
        /* aggressive warm-start blends the gadget range toward the estimate */
        if (p->warm_mode == 1)
            opp_range[h] = p->warm_b * p->gadget_warm_range[h]
                         + (1.0f - p->warm_b) * g->play_strat[h];
        else
            opp_range[h] = g->play_strat[h];
    }
}

static void cfr_iteration_impl(CFRTree* tree, const CFRParams* params,
                               int iteration, LayerInfo* li, void* mctx) {
    if (g_profile < 0) g_profile = getenv("CFR_PROFILE") ? 1 : 0;
    if (g_profile) {
        double t0 = _now(); forward_pass(tree, li);
        double t1 = _now(); terminal_eval(tree, mctx);
        double t2 = _now(); backward_pass(tree, li);
        double t3 = _now();
        g_t_fwd += t1 - t0; g_t_term += t2 - t1; g_t_back += t3 - t2;
        if (iteration > params->skip_iters) {
            double t4 = _now(); accumulate_avg(tree, params, iteration);
            g_t_avg += _now() - t4;
        }
        return;
    }
    forward_pass(tree, li);
    terminal_eval(tree, mctx);
    /* No depth-limited NN evaluation (turn data: nn_value=None) */
    backward_pass(tree, li);

    if (iteration > params->skip_iters) {
        accumulate_avg(tree, params, iteration);
    }
}

/* Public single-iteration API (serial; for debugging / checkpointing). */
void cfr_iteration(CFRTree* tree, const CFRParams* params, int iteration) {
    cfr_iteration_impl(tree, params, iteration, NULL, NULL);
}

/* Decide whether to hand the terminal GEMMs to the GPU. Only worth it when
 * the per-iteration GEMM work dwarfs kernel-launch overhead (turn re-solves:
 * ~30+ GFLOP/iter; river-rooted trees stay on the CPU). CFR_GPU=0 disables,
 * CFR_GPU=1 forces the attempt. */
static void* metal_maybe_prepare(CFRTree* tree) {
#ifdef CFR_USE_METAL
    const char* e = getenv("CFR_GPU");
    if (e != NULL && atoi(e) == 0) return NULL;
    if (!cfr_metal_available()) return NULL;
    double flops = 0.0;
    for (int g = 0; g < tree->num_terminal_groups; g++) {
        TerminalGroup* grp = &tree->terminal_groups[g];
        if (!grp->is_fold && grp->packed_matrix != NULL)
            flops += 4.0 * grp->num_nodes
                   * (double)grp->num_valid * grp->num_valid;
    }
    if (flops < 2e9 && !(e != NULL && atoi(e) == 1)) return NULL;

    /* Split the GEMM work between the GPU and the CPU (AMX), which run
     * concurrently (commit -> CPU half -> wait). The GPU executes these
     * packed GEMMs ~2.5x faster than AMX, so it takes the larger share;
     * the CPU half also evaluates the fold groups, which bounds it below.
     * CFR_GPU_FRAC tunes the share (0.8 measured best on M4 Max). */
    double frac = 0.8;
    const char* ef = getenv("CFR_GPU_FRAC");
    if (ef != NULL) {
        double v = atof(ef);
        if (v >= 0.0 && v <= 1.0) frac = v;
    }
    double gpu_flops = 0.0;
    for (int g = 0; g < tree->num_terminal_groups; g++) {
        TerminalGroup* grp = &tree->terminal_groups[g];
        if (grp->is_fold || grp->packed_matrix == NULL) continue;
        if (gpu_flops < frac * flops) {
            grp->gpu = 1;
            gpu_flops += 4.0 * grp->num_nodes
                       * (double)grp->num_valid * grp->num_valid;
        }
    }
    if (gpu_flops == 0.0) return NULL;
    size_t state_bytes = (size_t)tree->num_nodes * 2 * HC * sizeof(float);
    return cfr_metal_prepare(tree->terminal_groups, tree->num_terminal_groups,
                             tree->ranges, state_bytes,
                             tree->cfvs, state_bytes);
#else
    (void)tree;
    return NULL;
#endif
}

void cfr_solve(CFRTree* tree, const CFRParams* params) {
    tree->avg_weight = 0.0f;
    g_t_fwd = g_t_term = g_t_back = g_t_avg = 0;

    LayerInfo li;
    build_layers(tree, params->root_node, &li);

    void* mctx = metal_maybe_prepare(tree);

    GadgetState gstate;
    if (params->use_gadget) {
        if (params->warm_mode == 2 && params->gadget_warm_init != NULL)
            gadget_init_warm(&gstate, params->gadget_warm_init, params->gadget_mask);
        else
            gadget_init(&gstate, params->gadget_mask);
    }

    for (int it = 1; it <= params->num_iters; it++) {
        if (params->use_gadget) gadget_step(tree, params, &gstate);
        cfr_iteration_impl(tree, params, it, &li, mctx);
    }

#ifdef CFR_USE_METAL
    if (mctx != NULL) cfr_metal_release(mctx);
#endif

    free_layers(&li);
    normalize_avg(tree, params);

    if (g_profile > 0) {
        fprintf(stderr,
            "[CFR_PROFILE] forward=%.2fs terminal=%.2fs backward=%.2fs avg=%.2fs\n",
            g_t_fwd, g_t_term, g_t_back, g_t_avg);
        if (g_t_mgather + g_t_mcpu + g_t_mwait > 0) {
            fprintf(stderr,
                "[CFR_PROFILE] metal: gather=%.2fs commit=%.2fs cpu_gemm=%.2fs "
                "wait=%.2fs scatter=%.2fs\n",
                g_t_mgather, g_t_mcommit, g_t_mcpu, g_t_mwait, g_t_mscatter);
        }
    }
}

/* Page-aligned zeroed allocation (16KB pages, size rounded up). Required by
 * Metal's newBufferWithBytesNoCopy so the GPU can address these buffers
 * zero-copy through unified memory; harmless for the CPU-only path. */
static void* aligned_zalloc(size_t bytes) {
    size_t page = 16384;
    size_t len = (bytes + page - 1) / page * page;
    void* p = NULL;
    if (posix_memalign(&p, page, len) != 0) return NULL;
    memset(p, 0, len);
    return p;
}

/* Build valid-hand compaction for one call group: index list from the
 * board-valid mask, plus the equity matrix packed down to nv x nv. Blocked
 * hands have exactly-zero rows/columns, so the packed GEMM is exact. */
static void build_compaction(TerminalGroup* grp) {
    if (grp->is_fold || grp->valid_mask == NULL) return;
    int nv = 0;
    for (int h = 0; h < HC; h++)
        if (grp->valid_mask[h] != 0.0f) nv++;
    if (nv == 0) return;

    grp->num_valid = nv;
    grp->valid_idx = (int*)malloc(nv * sizeof(int));
    int a = 0;
    for (int h = 0; h < HC; h++)
        if (grp->valid_mask[h] != 0.0f) grp->valid_idx[a++] = h;

    grp->packed_matrix = (float*)aligned_zalloc((size_t)nv * nv * sizeof(float));
    for (int i = 0; i < nv; i++) {
        const float* src = grp->matrix + (size_t)grp->valid_idx[i] * HC;
        float* dst = grp->packed_matrix + (size_t)i * nv;
        for (int j = 0; j < nv; j++) dst[j] = src[grp->valid_idx[j]];
    }

    int n = grp->num_nodes;
    grp->r01p = (float*)aligned_zalloc((size_t)2 * n * nv * sizeof(float));
    grp->c01p = (float*)aligned_zalloc((size_t)2 * n * nv * sizeof(float));
}

void cfr_alloc_scratch(CFRTree* tree) {
    tree->temp = (float*)calloc(HC, sizeof(float));

    int ng = tree->num_terminal_groups;
    for (int g = 0; g < ng; g++) {
        TerminalGroup* grp = &tree->terminal_groups[g];
        grp->num_valid = 0;
        grp->valid_idx = NULL;
        grp->packed_matrix = NULL;
        grp->r01p = NULL;
        grp->c01p = NULL;
        grp->gpu = 0;
    }

    /* Packing gathers nv^2 floats per call group — parallelize over groups. */
    if (use_parallel() && ng > 1) {
        PARALLEL_FOR(ng, g, build_compaction(&tree->terminal_groups[g]));
    } else {
        for (int g = 0; g < ng; g++)
            build_compaction(&tree->terminal_groups[g]);
    }

    for (int g = 0; g < ng; g++) {
        TerminalGroup* grp = &tree->terminal_groups[g];
        int n = grp->num_nodes;
        int needs_wide = grp->is_fold ? (grp->valid_mask == NULL)   /* fused fold works in place */
                                      : (grp->packed_matrix == NULL);
        if (needs_wide) {
            grp->r0 = (float*)calloc(n * HC, sizeof(float));
            grp->r1 = (float*)calloc(n * HC, sizeof(float));
            grp->c0 = (float*)calloc(n * HC, sizeof(float));
            grp->c1 = (float*)calloc(n * HC, sizeof(float));
        } else {
            grp->r0 = NULL;
            grp->r1 = NULL;
            grp->c0 = NULL;
            grp->c1 = NULL;
        }
    }
}

void cfr_free_scratch(CFRTree* tree) {
    free(tree->temp);
    tree->temp = NULL;

    for (int g = 0; g < tree->num_terminal_groups; g++) {
        TerminalGroup* grp = &tree->terminal_groups[g];
        free(grp->r0); grp->r0 = NULL;
        free(grp->r1); grp->r1 = NULL;
        free(grp->c0); grp->c0 = NULL;
        free(grp->c1); grp->c1 = NULL;
        free(grp->valid_idx); grp->valid_idx = NULL;
        free(grp->packed_matrix); grp->packed_matrix = NULL;
        free(grp->r01p); grp->r01p = NULL;
        free(grp->c01p); grp->c01p = NULL;
        grp->num_valid = 0;
    }
}
