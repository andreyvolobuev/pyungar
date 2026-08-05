/* Metal (MPS) offload of terminal-group GEMMs. See cfr_metal.h.
 *
 * The GPU half is fully self-contained per iteration: a gather kernel packs
 * board-valid range entries straight out of the solver's ranges array
 * (zero-copy through unified memory), MPS runs the packed GEMM, and a
 * scatter kernel writes pot-scaled CFVs straight back into the solver's
 * cfvs array. The CPU never touches the GPU groups' buffers, so its own
 * (fused) half of the GEMM work runs concurrently between commit and wait.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "cfr_metal.h"

static NSString* const kKernelSrc = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constant uint HC = 1326;\n"
"\n"
"struct GatherArgs { uint n; uint nv; };\n"
"\n"
"/* out[row, a] = ranges[(node[i]*2 + p) * HC + valid_idx[a]]\n"
"   rows [0..n) are player 0, rows [n..2n) player 1. */\n"
"kernel void gather_rows(device const float* ranges     [[buffer(0)]],\n"
"                        device const int*   node_idx   [[buffer(1)]],\n"
"                        device const int*   valid_idx  [[buffer(2)]],\n"
"                        device float*       out        [[buffer(3)]],\n"
"                        constant GatherArgs& args      [[buffer(4)]],\n"
"                        uint2 gid [[thread_position_in_grid]]) {\n"
"    uint a = gid.x, row = gid.y;\n"
"    if (a >= args.nv || row >= 2 * args.n) return;\n"
"    uint i = row % args.n;\n"
"    uint p = row / args.n;\n"
"    uint nd = (uint)node_idx[i];\n"
"    out[row * args.nv + a] = ranges[(nd * 2 + p) * HC + (uint)valid_idx[a]];\n"
"}\n"
"\n"
"/* cfvs[(node[i]*2 + player) * HC + h] = pot[i] * gemm_out[row, inv[h]]\n"
"   (0 for blocked hands). GEMM rows [0..n) came from player-0 ranges and\n"
"   are player 1's values; rows [n..2n) are player 0's. */\n"
"kernel void scatter_rows(device const float* gemm_out  [[buffer(0)]],\n"
"                         device const int*   node_idx  [[buffer(1)]],\n"
"                         device const int*   inv_idx   [[buffer(2)]],\n"
"                         device const float* pots      [[buffer(3)]],\n"
"                         device float*       cfvs      [[buffer(4)]],\n"
"                         constant GatherArgs& args     [[buffer(5)]],\n"
"                         uint2 gid [[thread_position_in_grid]]) {\n"
"    uint h = gid.x, row = gid.y;\n"
"    if (h >= HC || row >= 2 * args.n) return;\n"
"    uint i = row % args.n;\n"
"    uint p_src = row / args.n;      /* 0 -> values for player 1 */\n"
"    uint p_dst = 1 - p_src;\n"
"    uint nd = (uint)node_idx[i];\n"
"    int a = inv_idx[h];\n"
"    float v = (a >= 0) ? pots[i] * gemm_out[row * args.nv + (uint)a] : 0.0f;\n"
"    cfvs[(nd * 2 + p_dst) * HC + h] = v;\n"
"}\n";

typedef struct { unsigned int n; unsigned int nv; } GatherArgs;

typedef struct {
    void* mm;         /* MPSMatrixMultiplication */
    void* A;          /* MPSMatrix over private r01p (2n x nv) */
    void* B;          /* MPSMatrix over packed matrix (nv x nv) */
    void* C;          /* MPSMatrix over private c01p (2n x nv) */
    void* bufA;       /* id<MTLBuffer> private */
    void* bufC;       /* id<MTLBuffer> private */
    void* node_idx;   /* id<MTLBuffer> [n] int32 */
    void* valid_idx;  /* id<MTLBuffer> [nv] int32 */
    void* inv_idx;    /* id<MTLBuffer> [HC] int32 */
    void* pots;       /* id<MTLBuffer> [n] float */
    GatherArgs args;
} MetalGroup;

typedef struct {
    void* device;     /* id<MTLDevice> */
    void* queue;      /* id<MTLCommandQueue> */
    void* gather_ps;  /* id<MTLComputePipelineState> */
    void* scatter_ps; /* id<MTLComputePipelineState> */
    void* ranges_buf; /* id<MTLBuffer> wrapping tree->ranges (shared) */
    void* cfvs_buf;   /* id<MTLBuffer> wrapping tree->cfvs (shared) */
    void* pending;    /* id<MTLCommandBuffer> committed, not yet waited */
    MetalGroup* groups;
    int num_groups;
} MetalCtx;

static id<MTLDevice> shared_device(void) {
    static id<MTLDevice> dev = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ dev = MTLCreateSystemDefaultDevice(); });
    return dev;
}

int cfr_metal_available(void) {
    return shared_device() != nil ? 1 : 0;
}

/* Wrap an existing PAGE-ALIGNED allocation as a zero-copy MTLBuffer. */
static id<MTLBuffer> wrap_buffer(id<MTLDevice> dev, void* ptr, size_t bytes) {
    size_t page = 16384;
    if (((uintptr_t)ptr % page) != 0) return nil;
    size_t len = (bytes + page - 1) / page * page;
    return [dev newBufferWithBytesNoCopy:ptr
                                  length:len
                                 options:MTLResourceStorageModeShared
                             deallocator:nil];
}

static id<MTLBuffer> copy_buffer(id<MTLDevice> dev, const void* src, size_t bytes) {
    return [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
}

void* cfr_metal_prepare(TerminalGroup* groups, int num_groups,
                        float* ranges, size_t ranges_bytes,
                        float* cfvs, size_t cfvs_bytes) {
    id<MTLDevice> dev = shared_device();
    if (dev == nil) return NULL;

    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kKernelSrc options:nil error:&err];
    if (lib == nil) return NULL;
    id<MTLComputePipelineState> gather_ps =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gather_rows"]
                                           error:&err];
    id<MTLComputePipelineState> scatter_ps =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"scatter_rows"]
                                           error:&err];
    if (gather_ps == nil || scatter_ps == nil) return NULL;

    id<MTLBuffer> ranges_buf = wrap_buffer(dev, ranges, ranges_bytes);
    id<MTLBuffer> cfvs_buf = wrap_buffer(dev, cfvs, cfvs_bytes);
    if (ranges_buf == nil || cfvs_buf == nil) return NULL;

    MetalCtx* ctx = (MetalCtx*)calloc(1, sizeof(MetalCtx));
    ctx->device = (__bridge_retained void*)dev;
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    ctx->queue = (__bridge_retained void*)queue;
    ctx->gather_ps = (__bridge_retained void*)gather_ps;
    ctx->scatter_ps = (__bridge_retained void*)scatter_ps;
    ctx->ranges_buf = (__bridge_retained void*)ranges_buf;
    ctx->cfvs_buf = (__bridge_retained void*)cfvs_buf;
    ctx->groups = (MetalGroup*)calloc(num_groups, sizeof(MetalGroup));
    ctx->num_groups = num_groups;

    int inv[HC];
    int offloaded = 0;
    for (int g = 0; g < num_groups; g++) {
        TerminalGroup* grp = &groups[g];
        MetalGroup* mg = &ctx->groups[g];
        if (grp->is_fold || grp->packed_matrix == NULL || !grp->gpu) continue;

        int n = grp->num_nodes;
        int nv = grp->num_valid;
        size_t rows = (size_t)2 * n;

        id<MTLBuffer> bufA = [dev newBufferWithLength:rows * nv * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufC = [dev newBufferWithLength:rows * nv * sizeof(float)
                                              options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufB = copy_buffer(dev, grp->packed_matrix,
                                         (size_t)nv * nv * sizeof(float));
        if (bufA == nil || bufB == nil || bufC == nil) continue;

        MPSMatrixDescriptor* dA =
            [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:nv
                                                 rowBytes:nv * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB =
            [MPSMatrixDescriptor matrixDescriptorWithRows:nv columns:nv
                                                 rowBytes:nv * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dA];
        MPSMatrixMultiplication* mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                              transposeLeft:NO transposeRight:NO
                                                 resultRows:rows resultColumns:nv
                                            interiorColumns:nv alpha:1.0 beta:0.0];

        for (int h = 0; h < HC; h++) inv[h] = -1;
        for (int a = 0; a < nv; a++) inv[grp->valid_idx[a]] = a;

        mg->mm = (__bridge_retained void*)mm;
        mg->A = (__bridge_retained void*)mA;
        mg->B = (__bridge_retained void*)mB;
        mg->C = (__bridge_retained void*)mC;
        mg->bufA = (__bridge_retained void*)bufA;
        mg->bufC = (__bridge_retained void*)bufC;
        mg->node_idx = (__bridge_retained void*)copy_buffer(
            dev, grp->node_indices, n * sizeof(int));
        mg->valid_idx = (__bridge_retained void*)copy_buffer(
            dev, grp->valid_idx, nv * sizeof(int));
        mg->inv_idx = (__bridge_retained void*)copy_buffer(dev, inv, sizeof(inv));
        mg->pots = (__bridge_retained void*)copy_buffer(
            dev, grp->pot_sizes, n * sizeof(float));
        mg->args.n = (unsigned int)n;
        mg->args.nv = (unsigned int)nv;
        offloaded++;
    }

    if (offloaded == 0) {
        cfr_metal_release(ctx);
        return NULL;
    }
    return ctx;
}

void cfr_metal_commit(void* vctx) {
    MetalCtx* ctx = (MetalCtx*)vctx;
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];

        /* 1) gather kernels for every GPU group */
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->gather_ps];
        for (int g = 0; g < ctx->num_groups; g++) {
            MetalGroup* mg = &ctx->groups[g];
            if (mg->mm == NULL) continue;
            [enc setBuffer:(__bridge id<MTLBuffer>)ctx->ranges_buf offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->node_idx offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->valid_idx offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->bufA offset:0 atIndex:3];
            [enc setBytes:&mg->args length:sizeof(GatherArgs) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(mg->args.nv, 2 * mg->args.n, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        [enc endEncoding];

        /* 2) packed GEMMs */
        for (int g = 0; g < ctx->num_groups; g++) {
            MetalGroup* mg = &ctx->groups[g];
            if (mg->mm == NULL) continue;
            [(__bridge MPSMatrixMultiplication*)mg->mm
                encodeToCommandBuffer:cb
                           leftMatrix:(__bridge MPSMatrix*)mg->A
                          rightMatrix:(__bridge MPSMatrix*)mg->B
                         resultMatrix:(__bridge MPSMatrix*)mg->C];
        }

        /* 3) scatter kernels: pot-scaled CFVs straight into tree->cfvs */
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)ctx->scatter_ps];
        for (int g = 0; g < ctx->num_groups; g++) {
            MetalGroup* mg = &ctx->groups[g];
            if (mg->mm == NULL) continue;
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->bufC offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->node_idx offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->inv_idx offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)mg->pots offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)ctx->cfvs_buf offset:0 atIndex:4];
            [enc setBytes:&mg->args length:sizeof(GatherArgs) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(HC, 2 * mg->args.n, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        [enc endEncoding];

        [cb commit];
        /* Ensure the GPU work is scheduled before the caller floods every
         * CPU core with its own half — otherwise the Metal driver thread
         * can be starved and the "async" half starts late. */
        [cb waitUntilScheduled];
        ctx->pending = (__bridge_retained void*)cb;
    }
}

void cfr_metal_wait(void* vctx) {
    MetalCtx* ctx = (MetalCtx*)vctx;
    if (ctx->pending == NULL) return;
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)ctx->pending;
    ctx->pending = NULL;
    [cb waitUntilCompleted];
}

void cfr_metal_run(void* vctx) {
    cfr_metal_commit(vctx);
    cfr_metal_wait(vctx);
}

static void release_obj(void** slot) {
    if (*slot) { id o = (__bridge_transfer id)(*slot); (void)o; *slot = NULL; }
}

void cfr_metal_release(void* vctx) {
    MetalCtx* ctx = (MetalCtx*)vctx;
    if (ctx == NULL) return;
    for (int g = 0; g < ctx->num_groups; g++) {
        MetalGroup* mg = &ctx->groups[g];
        release_obj(&mg->mm);
        release_obj(&mg->A);
        release_obj(&mg->B);
        release_obj(&mg->C);
        release_obj(&mg->bufA);
        release_obj(&mg->bufC);
        release_obj(&mg->node_idx);
        release_obj(&mg->valid_idx);
        release_obj(&mg->inv_idx);
        release_obj(&mg->pots);
    }
    free(ctx->groups);
    release_obj(&ctx->ranges_buf);
    release_obj(&ctx->cfvs_buf);
    release_obj(&ctx->gather_ps);
    release_obj(&ctx->scatter_ps);
    release_obj(&ctx->queue);
    release_obj(&ctx->device);
    free(ctx);
}
