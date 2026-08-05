/**
 * Metal (MPS) offload of the terminal-group GEMMs — the dominant cost of a
 * play-time turn re-solve (49 packed ~1081^2 matrices x 1000 iterations,
 * ~35 TFLOP). The M-series GPU sustains ~3-4 TFLOPS fp32 vs ~1.5 TFLOPS on
 * the AMX units Accelerate uses, and unified memory lets the CPU gather /
 * scatter directly in GPU-visible pages (newBufferWithBytesNoCopy) — no
 * per-iteration copies.
 *
 * Only compiled when the dylib is built with -DCFR_USE_METAL and
 * cfr_metal.m (see cfr_bridge.py for the build command). CFR_GPU=0
 * disables at runtime.
 */
#ifndef CFR_METAL_H
#define CFR_METAL_H

#include <stddef.h>

#include "cfr_solver.h"

/* 1 if a Metal device is available on this machine. */
int cfr_metal_available(void);

/* Build per-group MPS objects + gather/scatter pipelines for every call
 * group flagged grp->gpu. ranges/cfvs are the solver's flat arrays (must be
 * 16KB-page-aligned — wrapped zero-copy so GPU gathers read and scatters
 * write them directly). Returns NULL if unavailable / nothing to offload. */
void* cfr_metal_prepare(TerminalGroup* groups, int num_groups,
                        float* ranges, size_t ranges_bytes,
                        float* cfvs, size_t cfvs_bytes);

/* Run all offloaded GEMMs for one iteration: encode every GPU-assigned
 * group into one command buffer, commit, wait. CPU-side gathers into r01p
 * must be done before the call; scatters from c01p after it. */
void cfr_metal_run(void* ctx);

/* Async variant: commit the GPU half, overlap CPU work, then wait. */
void cfr_metal_commit(void* ctx);
void cfr_metal_wait(void* ctx);

void cfr_metal_release(void* ctx);

#endif
