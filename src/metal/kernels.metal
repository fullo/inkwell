// Inkling-2-Mini kernels for Apple GPUs (Metal Shading Language), compiled at startup by the Metal driver.
// Ported by hand from the CUDA kernels (src/*.cu). Same conventions:
//  - one threadgroup = one CUDA block; a simdgroup has 32 threads like a CUDA warp;
//  - every argument comes in one block at buffer(0), laid out as the host packs it (metal/dev.rs, `pack`):
//    GPU addresses (8 bytes), ints and floats (4 bytes), longs (8 bytes), each at its own alignment;
//  - a GPU address of 0 is a null pointer (as in CUDA: `w ? w[i] : 1.0f`).

#include <metal_stdlib>
using namespace metal;

typedef uchar u8;
typedef ushort u16;
typedef uint u32;
typedef ulong u64;

// Sum over a threadgroup of up to 1024 threads (32 simdgroups); red has >= 32 floats.
// The CUDA block_sum: a warp sum, one partial per warp in shared memory, then a warp sum of the partials.
inline float block_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = lane < nsg ? red[lane] : 0.0f;
    return simd_sum(t);
}

// ---------------------------------------------------------------------------------------------------------
// rmsnorm (kernels.cu): one threadgroup per row; y = x / sqrt(mean(x^2) + eps) * w (w may be null)
struct RmsArgs {
    device const float* x;
    device const float* w;
    device float* y;
    int n;
    float eps;
};

kernel void rmsnorm(constant RmsArgs& a [[buffer(0)]],
                    uint bid [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32];
    device const float* xi = a.x + (long)bid * a.n;
    device float* yi = a.y + (long)bid * a.n;
    float ss = 0.0f;
    for (int i = tid; i < a.n; i += nt) ss += xi[i] * xi[i];
    ss = block_sum(ss, red, lane, sg, nsg);
    float s = rsqrt(ss / a.n + a.eps);
    for (int i = tid; i < a.n; i += nt) yi[i] = xi[i] * s * (a.w ? a.w[i] : 1.0f);
}

// ---------------------------------------------------------------------------------------------------------
// Self-test of the addressing the engine relies on: a table in GPU memory holds one GPU address per entry
// (the CUDA backend's expert tables, `expert_w` with ms < 0). out[e * n + i] = table[e][i].
struct GatherArgs {
    device const u8* table;
    device float* out;
    int n;
};

kernel void selftest_gather(constant GatherArgs& a [[buffer(0)]],
                            uint e [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
    device const float* src = ((device const float* device const*)a.table)[e];
    for (int i = tid; i < a.n; i += nt) a.out[(long)e * a.n + i] = src[i];
}

// Self-test of the file mapping: copy n bytes from a GPU address (a tensor of the mapped GGUF).
struct CopyArgs {
    device const u8* src;
    device u8* dst;
    int n;
};

kernel void selftest_copy(constant CopyArgs& a [[buffer(0)]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]]) {
    for (int i = tid; i < a.n; i += nt) a.dst[i] = a.src[i];
}
