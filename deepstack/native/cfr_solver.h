/**
 * CFR solver in C — header file.
 *
 * Implements the same CFR+ algorithm as lookahead.py:_compute(),
 * specialized for turn data generation (force_hand_level=True, no NN).
 *
 * The tree is "flattened" into contiguous arrays by Python before calling
 * cfr_solve(). Results are read back from the same arrays after return.
 */

#ifndef CFR_SOLVER_H
#define CFR_SOLVER_H

#include <stdint.h>

#define HC 1326  /* C(52,2) possible two-card hands */

/* Node types */
#define NODE_TERMINAL     0  /* terminal: fold or call */
#define NODE_CHANCE       1  /* chance node dealing community card */
#define NODE_DECISION     2  /* player decision node */

/* Terminal sub-types (stored in terminal_type) */
#define TERM_FOLD 0
#define TERM_CALL 1

/**
 * Terminal group: a batch of terminal nodes sharing the same equity matrix.
 * These are evaluated together via a single BLAS sgemm call.
 */
typedef struct {
    int num_nodes;           /* nodes in this group */
    int* node_indices;       /* [num_nodes] — indices into the flat node arrays */
    float* matrix;           /* [HC * HC] — equity or fold matrix (shared, not owned) */
    float* pot_sizes;        /* [num_nodes] — pot size per node */
    int is_fold;             /* 1 if this is a fold group */
    int folding_player;      /* 0 or 1 (only meaningful if is_fold) */

    /* Scratch buffers for batched matmul: [num_nodes * HC] */
    float* r0;
    float* r1;
    float* c0;
    float* c1;

    /* [HC] 1.0 for board-valid hands, 0.0 for board-blocked. Set by Python
     * for ALL groups. Fold groups use it for the O(HC) reduction; call
     * groups use it to build the compacted GEMM below. */
    float* valid_mask;

    /* --- Valid-hand compaction (call groups; built by cfr_alloc_scratch
     * from valid_mask). A river board blocks 245 of 1326 hands whose matrix
     * rows/columns are exactly zero, so the sgemm runs on the packed
     * nv x nv matrix (~0.66x FLOPs) and results scatter back to the full
     * width. packed_matrix == NULL -> legacy full-width path.
     * Field order MUST match CTerminalGroup in cfr_bridge.py. --- */
    int num_valid;           /* nv — number of valid hands */
    int* valid_idx;          /* [nv] hand indices (owned by scratch) */
    float* packed_matrix;    /* [nv * nv] (owned by scratch) */
    float* r01p;             /* [2*num_nodes*nv] packed ranges: r0 rows, then r1 */
    float* c01p;             /* [2*num_nodes*nv] packed results: c1 rows, then c0 */
    int gpu;                 /* 1 = this group's GEMM runs on Metal, 0 = CPU.
                                The GPU half runs concurrently with the CPU
                                half (commit -> CPU sgemms -> wait). */
} TerminalGroup;

/**
 * Flat tree representation for the CFR solver.
 *
 * All per-node data is stored in contiguous arrays indexed by node_id.
 * The tree topology is encoded via children lists and traversal orders.
 */
typedef struct {
    int num_nodes;
    int hand_count;          /* always HC=1326 */

    /* --- Per-node metadata (read-only during CFR) --- */

    int* node_type;          /* [num_nodes] — NODE_TERMINAL/CHANCE/DECISION */
    int* current_player;     /* [num_nodes] — 0 or 1 (for decision nodes) */
    int* num_children;       /* [num_nodes] — number of children */
    int* first_child_offset; /* [num_nodes] — offset into children_list */
    int* children_list;      /* [total_edges] — child node indices */
    int  total_edges;

    /* Decision node action layout:
     * num_actions[i] = num_children[i] for decision nodes, 0 otherwise.
     * action_offset[i] = offset into regrets/strategy arrays.
     * regrets[action_offset[i] * HC .. (action_offset[i] + num_actions[i]) * HC]
     */
    int* num_actions;        /* [num_nodes] */
    int* action_offset;      /* [num_nodes] — offset (in units of HC) */
    int  total_action_slots; /* sum of num_actions for all decision nodes */

    /* Chance node data (same-street only, for force_hand_level=True) */
    /* hand_mask for child c of chance node n:
     *   hand_masks[(first_child_offset[n] + c) * HC .. +HC]
     * chance_denom[n * HC .. (n+1)*HC]  — per-hand denominator
     */
    float* hand_masks;       /* [total_chance_edges * HC] — blocking masks */
    float* chance_denom;     /* [num_nodes * HC] — only used for chance nodes */
    int    total_chance_edges;

    /* --- Traversal orders --- */
    int* forward_order;      /* [forward_count] */
    int* backward_order;     /* [backward_count] */
    int  forward_count;
    int  backward_count;

    /* --- Terminal groups --- */
    int num_terminal_groups;
    TerminalGroup* terminal_groups;

    /* --- Per-node CFR state (read-write during iterations) --- */
    /* Layout: node i, player p, hand h → [i * 2 * HC + p * HC + h] */
    float* ranges;           /* [num_nodes * 2 * HC] */
    float* cfvs;             /* [num_nodes * 2 * HC] */
    float* avg_cfvs;         /* [num_nodes * 2 * HC] */

    /* Decision node state (indexed by action_offset):
     * regrets[action_offset[i] * HC + a * HC + h]
     * where a = 0..num_actions[i]-1
     */
    float* regrets;          /* [total_action_slots * HC] */
    float* strategy;         /* [total_action_slots * HC] */
    float* avg_strategy;     /* [total_action_slots * HC] */
    float* pos_regrets;      /* [total_action_slots * HC] (scratch) */
    float* temp;             /* [HC] scratch for backward pass */

    /* Average accumulation tracking */
    float avg_weight;        /* running sum of weights */

} CFRTree;

/* --- CFR iteration parameters --- */
typedef struct {
    int num_iters;
    int skip_iters;
    int linear_averaging;    /* 0 or 1 */
    int root_node;           /* index of root node in flat arrays */

    /* CFR-D gadget (play-time resolve(): reconstructs the opponent's range each
     * iteration from a counterfactual-value bound). use_gadget=0 for
     * resolve_first_node / data generation. */
    int use_gadget;              /* 0 or 1 */
    int gadget_player;           /* opponent slot (0/1) whose range is rebuilt */
    const float* gadget_terminate;  /* [HC] opponent CFV bound (NULL if unused) */
    const float* gadget_mask;       /* [HC] board-valid hand mask (NULL if unused) */

    /* Opponent-range warm-start (Supplement, "Opponent range warm-start").
     * 0 = none, 1 = aggressive (per-iter blend b*warm + (1-b)*gadget),
     * 2 = conservative (seed the gadget from gadget_warm_init). */
    int warm_mode;
    float warm_b;
    const float* gadget_warm_range;  /* [HC] aggressive per-iter blend target */
    const float* gadget_warm_init;   /* [HC] conservative gadget seed range */
} CFRParams;

/**
 * Run the full CFR+ solve on a flattened tree.
 *
 * Assumes:
 *   - tree->ranges[root] already set with initial player/opponent ranges
 *   - All other state arrays zeroed
 *   - Terminal groups and topology fully populated
 *
 * After return:
 *   - tree->avg_cfvs[root] contains the averaged CFVs
 *   - tree->avg_strategy[action_offset[root]] contains averaged strategy
 *   - tree->avg_cfvs for root children also populated
 */
void cfr_solve(CFRTree* tree, const CFRParams* params);

/**
 * Run a single CFR iteration (for debugging / checkpointing).
 */
void cfr_iteration(CFRTree* tree, const CFRParams* params, int iteration);

/**
 * Allocate scratch buffers for terminal groups.
 * Must be called after setting up terminal groups but before cfr_solve().
 */
void cfr_alloc_scratch(CFRTree* tree);

/**
 * Free scratch buffers allocated by cfr_alloc_scratch().
 */
void cfr_free_scratch(CFRTree* tree);

#endif /* CFR_SOLVER_H */
