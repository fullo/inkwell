// Inkling-2-Mini kernels for Apple GPUs (Metal Shading Language), compiled at startup by the Metal driver.
// Ported by hand from the CUDA kernels (src/*.cu). Same conventions:
//  - one threadgroup = one CUDA block; a simdgroup has 32 threads like a CUDA warp;
//  - every argument comes in one block at buffer(0), laid out as the host packs it (metal/dev.rs, `pack`):
//    GPU addresses (8 bytes), ints and floats (4 bytes), longs (8 bytes), each at its own alignment;
//  - a GPU address of 0 is a null pointer (as in CUDA: `w ? w[i] : 1.0f`).

#include <metal_stdlib>
#ifdef INKWELL_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

typedef uchar u8;
typedef ushort u16;
typedef uint u32;
typedef ulong u64;

// the lookup tables of src/tables.rs, inserted by metal/mod.rs in place of the next line
// @TABLES@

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

// ---------------------------------------------------------------------------------------------------------
// Helpers of kernels.cu
inline float h2f(u16 h) { return float(as_type<half>(h)); }
inline u16 ld16(device const u8* p) { return (u16)p[0] | ((u16)p[1] << 8); }
inline u32 ld32(device const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
inline float bf2f(u16 h) { return as_type<float>(((u32)h) << 16); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float ue4m3(u8 x) {
    if (x == 0 || x == 0x7f) return 0.0f;
    int e = (x >> 3) & 0xf, m = x & 7;
    float raw = e == 0 ? ldexp((float)m, -9) : ldexp(1.0f + (float)m / 8.0f, e - 7);
    return raw * 0.5f;
}

// Base of expert e in an expert tensor. ms >= 0: experts contiguous, ms bytes apart. ms < 0: W is a table of one
// GPU address per expert (CUDA: some experts in VRAM, some in host memory; on Metal all are in unified memory,
// but the table form is kept so that the engine logic is the same).
inline device const u8* expert_w(device const u8* W, long ms, int e) {
    return ms < 0 ? ((device const u8* device const*)W)[e] : W + (long)e * ms;
}

// ---------------------------------------------------------------------------------------------------------
// dequantize the g-th group of 8 consecutive elements of a row (deq8 of kernels.cu). The grids come either
// from threadgroup memory (copied by the GEMV) or straight from the constant tables: P64/P32/P8 are the
// pointer types of the three tables.
enum { T_F32 = 0, T_F16 = 1, T_BF16 = 2, T_Q8_0 = 3, T_Q4_K = 4, T_Q5_K = 5, T_Q6_K = 6,
       T_IQ2_XXS = 7, T_IQ2_XS = 8, T_IQ2_S = 9, T_IQ3_XXS = 10, T_IQ4_NL = 11, T_NVFP4 = 12,
       T_Q2_0 = 13, T_IQ1_S = 14, T_IQ4_XS = 15 };

inline void scale_min_k4(int j, device const u8* q, thread int* d, thread int* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int T, typename P64, typename P32, typename P8>
inline void deq8(device const u8* row, int g, thread float* v, P64 G64, P32 G32, P8 SG) {
    if (T == T_F32) {
        device const float* p = (device const float*)row + g * 8;
        for (int j = 0; j < 8; ++j) v[j] = p[j];
    } else if (T == T_F16) {
        device const u16* p = (device const u16*)row + g * 8;
        for (int j = 0; j < 8; ++j) v[j] = h2f(p[j]);
    } else if (T == T_BF16) {
        device const u16* p = (device const u16*)row + g * 8;
        for (int j = 0; j < 8; ++j) v[j] = bf2f(p[j]);
    } else if (T == T_Q8_0) {
        device const u8* b = row + (g >> 2) * 34;
        float d = h2f(ld16(b));
        device const char* q = (device const char*)(b + 2 + (g & 3) * 8);
        for (int j = 0; j < 8; ++j) v[j] = d * q[j];
    } else if (T == T_Q4_K || T == T_Q5_K) {
        const int bs = T == T_Q4_K ? 144 : 176;
        device const u8* b = row + (g >> 5) * bs;
        int e0 = (g & 31) * 8, j64 = e0 >> 6, hi = (e0 >> 5) & 1, l0 = e0 & 31;
        float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(2 * j64 + hi, b + 4, &sc, &m);
        float d1 = d * sc, m1 = dmin * m;
        if (T == T_Q4_K) {
            device const u8* qs = b + 16 + j64 * 32 + l0;
            for (int j = 0; j < 8; ++j) v[j] = d1 * ((qs[j] >> (4 * hi)) & 0xf) - m1;
        } else {
            device const u8* qh = b + 16 + l0;
            device const u8* ql = b + 48 + j64 * 32 + l0;
            u8 mask = 1 << (2 * j64 + hi);
            for (int j = 0; j < 8; ++j)
                v[j] = d1 * (((ql[j] >> (4 * hi)) & 0xf) + ((qh[j] & mask) ? 16 : 0)) - m1;
        }
    } else if (T == T_Q6_K) {
        device const u8* b = row + (g >> 5) * 210;
        int e0 = (g & 31) * 8, n = e0 >> 7, ee = e0 & 127, quad = ee >> 5, l0 = ee & 31;
        device const u8* ql = b + n * 64 + l0 + (quad & 1) * 32;
        device const u8* qh = b + 128 + n * 32 + l0;
        device const char* sc = (device const char*)(b + 192 + n * 8);
        float d = h2f(ld16(b + 208)) * sc[(l0 >> 4) + 2 * quad];
        for (int j = 0; j < 8; ++j) {
            int q = ((ql[j] >> (4 * (quad >> 1))) & 0xf) | (((qh[j] >> (2 * quad)) & 3) << 4);
            v[j] = d * (q - 32);
        }
    } else if (T == T_IQ2_XXS) {
        device const u8* b = row + (g >> 5) * 66;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u32 a0 = ld32(b + 2 + ib * 8), a1 = ld32(b + 6 + ib * 8);
        float db = d * (0.5f + (a1 >> 28)) * 0.25f;
        u64 gv = G64[(a0 >> (8 * l)) & 0xff];
        u32 glo = (u32)gv, ghi = (u32)(gv >> 32);
        u8 signs = SG[(a1 >> (7 * l)) & 127];
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ2_XS) {
        device const u8* b = row + (g >> 5) * 74;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u16 q = ld16(b + 2 + 2 * (4 * ib + l));
        float db = d * (0.5f + ((b[66 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        u64 gv = G64[q & 511];
        u32 glo = (u32)gv, ghi = (u32)(gv >> 32);
        u8 signs = SG[q >> 9];
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ2_S) {
        device const u8* b = row + (g >> 5) * 82;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        float db = d * (0.5f + ((b[74 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        int gi = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
        u64 gv = G64[gi];
        u32 glo = (u32)gv, ghi = (u32)(gv >> 32);
        u8 signs = b[34 + 4 * ib + l];
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ3_XXS) {
        device const u8* b = row + (g >> 5) * 98;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u32 a = ld32(b + 66 + 4 * ib);
        float db = d * (0.5f + (a >> 28)) * 0.5f;
        u8 signs = SG[(a >> (7 * l)) & 127];
        u32 g1 = G32[b[2 + 8 * ib + 2 * l]], g2 = G32[b[2 + 8 * ib + 2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
            v[j] = db * (float)((g1 >> (8 * j)) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
            v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xff) * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    } else if (T == T_IQ4_NL) {
        device const u8* b = row + (g >> 2) * 18;
        int e0 = (g & 3) * 8;
        float d = h2f(ld16(b));
        device const u8* qs = b + 2 + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        for (int j = 0; j < 8; ++j) v[j] = d * KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    } else if (T == T_NVFP4) {
        device const u8* b = row + (g >> 3) * 36;
        int s = (g & 7) >> 1, half_ = g & 1;
        float d = ue4m3(b[s]);
        device const u8* q = b + 4 + s * 8;
        for (int j = 0; j < 8; ++j) v[j] = KVALUES_FP4[(q[j] >> (4 * half_)) & 0xf] * d;
    } else if (T == T_Q2_0) {
        // 64 values in 18 bytes: f16 scale, 4 codes per byte from the low bits, value (q - 1) * d
        device const u8* b = row + (g >> 3) * 18;
        float d = h2f(ld16(b));
        u32 q = ld16(b + 2 + (g & 7) * 2);
        for (int j = 0; j < 8; ++j) v[j] = d * (float)((int)((q >> (2 * j)) & 3) - 1);
    } else if (T == T_IQ1_S) {
        // 256 values in 50 bytes: f16 scale, 32 low index bytes, 8 x u16 (high index bits, 3-bit scale, delta sign)
        device const u8* b = row + (g >> 5) * 50;
        int ib = (g & 31) >> 2, l = g & 3;
        u32 qh = ld16(b + 34 + 2 * ib);
        float dl = h2f(ld16(b)) * (float)(2 * ((qh >> 12) & 7) + 1);
        float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        int gi = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
        u64 gv = IQ1S_GRID[gi];
        u32 lo = (u32)gv, hi = (u32)(gv >> 32);
        for (int j = 0; j < 8; ++j) v[j] = dl * ((float)(char)(((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xff) + delta);
    } else if (T == T_IQ4_XS) {
        // 256 values in 136 bytes: f16 scale, u16 high scale bits, 4 bytes of low scale nibbles, IQ4_NL codes
        device const u8* b = row + (g >> 5) * 136;
        int ib = (g & 31) >> 2, e0 = (g & 3) * 8;
        int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((ld16(b + 2) >> (2 * ib)) & 3) << 4);
        float dl = h2f(ld16(b)) * (float)(ls - 32);
        device const u8* qs = b + 8 + 16 * ib + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        for (int j = 0; j < 8; ++j) v[j] = dl * KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    }
}

// sizes of the IQ grids each GEMV copies to threadgroup memory (1 = none): 64-bit entries of the IQ2 types,
// 32-bit entries of IQ3_XXS, and the 128 sign bytes
constexpr int n64(int t) { return t == T_IQ2_XXS ? 256 : t == T_IQ2_XS ? 512 : t == T_IQ2_S ? 1024 : 1; }
constexpr int n32(int t) { return t == T_IQ3_XXS ? 256 : 1; }
constexpr int nsg(int t) { return t >= T_IQ2_XXS && t <= T_IQ3_XXS ? 128 : 1; }

inline constant u64* grid64(int t) { return t == T_IQ2_XS ? IQ2XS_GRID : t == T_IQ2_S ? IQ2S_GRID : IQ2XXS_GRID; }

// ---------------------------------------------------------------------------------------------------------
// GEMV: y[slot][r] = W[mat(slot)][r] . x[slot]   (mat = ids ? ids[slot] : 0)
// one simdgroup per row, x staged in threadgroup memory (dynamic, cols floats), rpc rows per threadgroup;
// the IQ grids are copied to threadgroup memory first, as in CUDA.
struct GemvArgs {
    device const u8* W;
    long mat_stride;
    int row_bytes;
    device const int* ids;
    device const float* x;
    int x_stride;
    device float* y;
    int y_stride;
    int rows;
    int cols;
    int rpc;
};

// R rows per simdgroup at a time: a lane reads its 8 inputs from threadgroup memory once for R rows (the input
// was read again for every row, 4 bytes of threadgroup memory per weight against a quarter of a byte of a 2-bit
// weight). Every row still sums its groups in the same order, lane by lane, then simd_sum: the same results.
template <int T, int R>
inline void gemv_impl(constant GemvArgs& a, threadgroup float* xs, threadgroup u64* s64, threadgroup u32* s32,
                      threadgroup u8* ssg, uint2 bid, uint tid, uint nt, uint lane, uint warp, uint nw) {
    int slot = bid.y;
    int mat = a.ids ? a.ids[slot] : 0;
    device const float* xin = a.x + (long)slot * a.x_stride;
    for (int i = tid; i < a.cols; i += nt) xs[i] = xin[i];
    if (n64(T) > 1) {
        constant u64* src = grid64(T);
        for (int i = tid; i < n64(T); i += nt) s64[i] = src[i];
    }
    if (n32(T) > 1) for (int i = tid; i < 256; i += nt) s32[i] = IQ3XXS_GRID[i];
    if (nsg(T) > 1) for (int i = tid; i < 128; i += nt) ssg[i] = KSIGNS_IQ2XS[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int G = a.cols >> 3;
    int r_end = min(a.rows, (int)(bid.x + 1) * a.rpc);
    device const u8* base = expert_w(a.W, a.mat_stride, mat);
    for (int r0 = bid.x * a.rpc + warp * R; r0 < r_end; r0 += nw * R) {
        device const u8* rowp[R];
        float acc[R];
        for (int k = 0; k < R; ++k) {
            rowp[k] = base + (long)min(r0 + k, r_end - 1) * a.row_bytes;
            acc[k] = 0.0f;
        }
        for (int g = lane; g < G; g += 32) {
            threadgroup const float4* xp = (threadgroup const float4*)(xs + g * 8);
            float4 p = xp[0], c = xp[1];
            for (int k = 0; k < R; ++k) {
                float v[8];
                deq8<T>(rowp[k], g, v, (threadgroup const u64*)s64, (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
                acc[k] += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            }
        }
        for (int k = 0; k < R; ++k) {
            float t = simd_sum(acc[k]);
            if (lane == 0 && r0 + k < r_end) a.y[(long)slot * a.y_stride + r0 + k] = t;
        }
    }
}

#define GEMV_KERNEL_R(NAME, T, R)                                                                              \
    kernel void NAME(constant GemvArgs& a [[buffer(0)]], threadgroup float* xs [[threadgroup(0)]],             \
                     uint2 bid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]], \
                     uint2 nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],            \
                     uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {   \
        threadgroup u64 s64[n64(T)];                                                                           \
        threadgroup u32 s32[n32(T)];                                                                           \
        threadgroup u8 ssg[nsg(T)];                                                                            \
        gemv_impl<T, R>(a, xs, s64, s32, ssg, bid, tid.x, nt.x, lane, warp, nw);                               \
    }
#define GEMV_KERNEL(NAME, T)          \
    GEMV_KERNEL_R(NAME, T, 1)         \
    GEMV_KERNEL_R(NAME##_r2, T, 2)    \
    GEMV_KERNEL_R(NAME##_r4, T, 4)
GEMV_KERNEL(gemv_f32, T_F32)
GEMV_KERNEL(gemv_f16, T_F16)
GEMV_KERNEL(gemv_bf16, T_BF16)
GEMV_KERNEL(gemv_q8_0, T_Q8_0)
GEMV_KERNEL(gemv_q4_k, T_Q4_K)
GEMV_KERNEL(gemv_q5_k, T_Q5_K)
GEMV_KERNEL(gemv_q6_k, T_Q6_K)
GEMV_KERNEL(gemv_iq2_xxs, T_IQ2_XXS)
GEMV_KERNEL(gemv_iq2_xs, T_IQ2_XS)
GEMV_KERNEL(gemv_iq2_s, T_IQ2_S)
GEMV_KERNEL(gemv_iq3_xxs, T_IQ3_XXS)
GEMV_KERNEL(gemv_iq4_nl, T_IQ4_NL)
GEMV_KERNEL(gemv_nvfp4, T_NVFP4)
GEMV_KERNEL(gemv_q2_0, T_Q2_0)
GEMV_KERNEL(gemv_iq1_s, T_IQ1_S)
GEMV_KERNEL(gemv_iq4_xs, T_IQ4_XS)

// GEMV for the short or narrow matrices (few rows, or fewer than 256 columns): tpr threads per row (a power of
// two up to 256), 256 / tpr rows per threadgroup, the input read from device memory (no copy: a threadgroup
// serves one or a few rows), partial sums reduced in threadgroup memory. The regular GEMV gives one simdgroup
// to a row: 64 rows of 4608 columns were 64 simdgroups for the whole GPU, 64 columns left 24 of 32 lanes idle.
struct GemvSArgs {
    device const u8* W; long mat_stride; int row_bytes; device const int* ids; device const float* x; int x_stride;
    device float* y; int y_stride; int rows; int cols; int tpr;
};
template <int T>
inline void gemvs_impl(constant GemvSArgs& a, threadgroup float* red, threadgroup u64* s64, threadgroup u32* s32,
                       threadgroup u8* ssg, uint2 bid, uint tid, uint nt) {
    int slot = bid.y;
    int mat = a.ids ? a.ids[slot] : 0;
    device const float* xin = a.x + (long)slot * a.x_stride;
    if (n64(T) > 1) {
        constant u64* src = grid64(T);
        for (int i = tid; i < n64(T); i += nt) s64[i] = src[i];
    }
    if (n32(T) > 1) for (int i = tid; i < 256; i += nt) s32[i] = IQ3XXS_GRID[i];
    if (nsg(T) > 1) for (int i = tid; i < 128; i += nt) ssg[i] = KSIGNS_IQ2XS[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tpr = a.tpr, part = tid % tpr;
    const int r = bid.x * (nt / tpr) + tid / tpr;
    const int G = a.cols >> 3;
    float acc = 0.0f;
    if (r < a.rows) {
        device const u8* rowp = expert_w(a.W, a.mat_stride, mat) + (long)r * a.row_bytes;
        for (int g = part; g < G; g += tpr) {
            float v[8];
            deq8<T>(rowp, g, v, (threadgroup const u64*)s64, (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
            device const float4* xp = (device const float4*)(xin + g * 8);
            float4 p = xp[0], c = xp[1];
            acc += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
        }
    }
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int st = tpr / 2; st > 0; st >>= 1) {
        if (part < st) red[tid] += red[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0 && r < a.rows) a.y[(long)slot * a.y_stride + r] = red[tid];
}
#define GEMVS_KERNEL(NAME, T)                                                                                  \
    kernel void NAME(constant GemvSArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],          \
                     uint2 tid [[thread_position_in_threadgroup]], uint2 nt [[threads_per_threadgroup]]) {     \
        threadgroup float red[256];                                                                            \
        threadgroup u64 s64[n64(T)];                                                                           \
        threadgroup u32 s32[n32(T)];                                                                           \
        threadgroup u8 ssg[nsg(T)];                                                                            \
        gemvs_impl<T>(a, red, s64, s32, ssg, bid, tid.x, nt.x);                                                \
    }
GEMVS_KERNEL(gemvs_f32, T_F32)
GEMVS_KERNEL(gemvs_f16, T_F16)
GEMVS_KERNEL(gemvs_bf16, T_BF16)
GEMVS_KERNEL(gemvs_q8_0, T_Q8_0)
GEMVS_KERNEL(gemvs_q4_k, T_Q4_K)
GEMVS_KERNEL(gemvs_q5_k, T_Q5_K)
GEMVS_KERNEL(gemvs_q6_k, T_Q6_K)
GEMVS_KERNEL(gemvs_iq2_xxs, T_IQ2_XXS)
GEMVS_KERNEL(gemvs_iq2_xs, T_IQ2_XS)
GEMVS_KERNEL(gemvs_iq2_s, T_IQ2_S)
GEMVS_KERNEL(gemvs_iq3_xxs, T_IQ3_XXS)
GEMVS_KERNEL(gemvs_iq4_nl, T_IQ4_NL)
GEMVS_KERNEL(gemvs_nvfp4, T_NVFP4)
GEMVS_KERNEL(gemvs_q2_0, T_Q2_0)
GEMVS_KERNEL(gemvs_iq1_s, T_IQ1_S)
GEMVS_KERNEL(gemvs_iq4_xs, T_IQ4_XS)

inline u16 f2h(float f) { return as_type<u16>(half(f)); }

// ---------------------------------------------------------------------------------------------------------
// quantized KV cache of the full-attention layers (kvq.cu, same layout and rounding): an 8-bit ring of the most
// recent r8 positions and/or a 4-bit store of every position, 32-value groups with an f16 scale. A key/value is
// read from the 8-bit ring when it is among the r8 latest written positions, from the 4-bit store otherwise.
struct KVD {
    device char* q8[2]; device u16* s8[2];  // [K, V]: int8 data [r8][nkv][128], f16 scales [r8][nkv][4]
    device u8* q4[2]; device u16* s4[2];    // [K, V]: packed int4 data [c4][nkv][64], f16 scales [c4][nkv][4]
    int r8, c4, nkv, pad;
};

// store the 128-value row (pos, head h) of K (isv = 0) or V (isv = 1); lane owns values lane*4 .. lane*4+3.
// The divisions are the correctly rounded ones (precise::divide), as CUDA's without fast math, so that a value
// at a rounding boundary takes the same integer on both.
inline void kv_store(device const KVD* d, int isv, int pos, int h, thread const float* v, uint lane) {
    float am = fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
    am = fmax(am, simd_shuffle_xor(am, 1));
    am = fmax(am, simd_shuffle_xor(am, 2));
    am = fmax(am, simd_shuffle_xor(am, 4));
    int grp = lane >> 3;
    if (d->r8 > 0) {
        long row = (long)(pos % d->r8) * d->nkv + h;
        float s = precise::divide(am, 127.0f), inv = s > 0.0f ? precise::divide(1.0f, s) : 0.0f;
        u32 packed = 0;
        for (int j = 0; j < 4; ++j) {
            int q = (int)rint(v[j] * inv);
            packed |= ((u32)(q & 0xff)) << (8 * j);
        }
        ((device u32*)d->q8[isv])[row * 32 + lane] = packed;
        if ((lane & 7) == 0) d->s8[isv][row * 4 + grp] = f2h(s);
    }
    if (d->c4 > 0) {
        long row = (long)pos * d->nkv + h;
        float s = precise::divide(am, 7.0f), inv = s > 0.0f ? precise::divide(1.0f, s) : 0.0f;
        u32 packed = 0;
        for (int j = 0; j < 4; ++j) {
            int q = min(7, max(-7, (int)rint(v[j] * inv))) + 8;
            packed |= ((u32)q) << (4 * j);
        }
        ((device u16*)d->q4[isv])[row * 32 + lane] = (u16)packed;
        if ((lane & 7) == 0) d->s4[isv][row * 4 + grp] = f2h(s);
    }
}

// load 4 consecutive values starting at element e (a multiple of 4) of row (j, h); `last` = latest written position
inline float4 kv_load4(device const KVD* d, int isv, int j, int last, int h, int e) {
    if (d->r8 > 0 && last - j < d->r8) {
        long row = (long)(j % d->r8) * d->nkv + h;
        float s = h2f(d->s8[isv][row * 4 + (e >> 5)]);
        char4 q = *(device const char4*)(d->q8[isv] + row * 128 + e);
        return float4(q) * s;
    }
    long row = (long)j * d->nkv + h;
    float s = h2f(d->s4[isv][row * 4 + (e >> 5)]);
    u16 b = *(device const u16*)(d->q4[isv] + row * 64 + (e >> 1));
    return float4((int)(b & 0xf) - 8, (int)((b >> 4) & 0xf) - 8, (int)((b >> 8) & 0xf) - 8, (int)(b >> 12) - 8) * s;
}

// Builtins shared by most kernels (the CUDA blockIdx.x, threadIdx.x, blockDim.x, lane, warp, warps per block).
#define TG_ARGS                                                                                                \
    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],                    \
    uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],                              \
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]

// ---------------------------------------------------------------------------------------------------------
// token embedding row of the current token + RMS norm with weight (embed_q4k of kernels.cu; any type)
template <int T>
inline void deq8c(device const u8* row, int g, thread float* v) {
    // the 64-bit grid of the type (IQ2_XXS, IQ2_XS and IQ2_S each have their own)
    deq8<T>(row, g, v, grid64(T), (constant u32*)IQ3XXS_GRID, (constant u8*)KSIGNS_IQ2XS);
}
inline void deq8_any(int type, device const u8* row, int g, thread float* v) {
    switch (type) {
        case T_F32: deq8c<T_F32>(row, g, v); break;
        case T_F16: deq8c<T_F16>(row, g, v); break;
        case T_BF16: deq8c<T_BF16>(row, g, v); break;
        case T_Q8_0: deq8c<T_Q8_0>(row, g, v); break;
        case T_Q5_K: deq8c<T_Q5_K>(row, g, v); break;
        case T_Q6_K: deq8c<T_Q6_K>(row, g, v); break;
        case T_IQ4_XS: deq8c<T_IQ4_XS>(row, g, v); break;
        case T_IQ4_NL: deq8c<T_IQ4_NL>(row, g, v); break;
        case T_Q2_0: deq8c<T_Q2_0>(row, g, v); break;
        default: deq8c<T_Q4_K>(row, g, v); break;
    }
}

struct EmbedArgs {
    device const u8* W;
    int row_bytes;
    device const int* tok;
    device const float* norm_w;
    device float* out;
    int n;
    float eps;
    int type;
};

kernel void embed_q4k(constant EmbedArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    device const u8* row = a.W + (long)a.tok[0] * a.row_bytes;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int g = tid;  // n/8 threads (288)
    float ss = 0.0f;
    if (g < a.n / 8) {
        deq8_any(a.type, row, g, v);
        for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    ss = block_sum(ss, red, lane, sg, nsg);
    float s = rsqrt(ss / a.n + a.eps);
    if (g < a.n / 8)
        for (int j = 0; j < 8; ++j) a.out[g * 8 + j] = v[j] * s * a.norm_w[g * 8 + j];
}

// ---------------------------------------------------------------------------------------------------------
// Attention over the depth (mix of kernels.cu). States: pool rows i0..i(nb-1) and cur; each RMS-normalized.
// out[q] = sum_s softmax_s(state_s . query_q / sqrt(n)) * state_s
#define MIX_MAXS 8
struct MixArgs {
    device const float* pool;
    int i0, i1, i2, i3, i4, i5;
    int nb;
    device const float* cur;
    device const float* queries;
    int nq;
    device float* out;
    int n;
};

// One pass over the states: every thread keeps the partial sums of all the norms and all the dot products (the
// same terms in the same order as one block_sum after another), then one reduction for all of them: 2 barriers
// in place of 2 per sum (up to 40 sums, one after the other, in a single threadgroup).
kernel void mix(constant MixArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[(MIX_MAXS + 4 * MIX_MAXS) * 32];
    threadgroup float inv[MIX_MAXS];
    threadgroup float sc[MIX_MAXS * 4];
    int idx[6] = {a.i0, a.i1, a.i2, a.i3, a.i4, a.i5};
    int n = a.n, S = a.nb + 1, NQ = a.nq;
    device const float* st[MIX_MAXS];
    for (int s = 0; s < MIX_MAXS; ++s) st[s] = a.cur;
    for (int s = 0; s < a.nb; ++s) st[s] = a.pool + (long)idx[s] * n;
    st[a.nb] = a.cur;
    float ss[MIX_MAXS], dt[4][MIX_MAXS];
    for (int s = 0; s < MIX_MAXS; ++s) {
        ss[s] = 0.0f;
        for (int q = 0; q < 4; ++q) dt[q][s] = 0.0f;
    }
    for (int i = tid; i < n; i += nt) {
        float qv[4];
        for (int q = 0; q < 4; ++q) qv[q] = q < NQ ? a.queries[q * n + i] : 0.0f;
        for (int s = 0; s < MIX_MAXS; ++s) {
            if (s < S) {
                float x = st[s][i];
                ss[s] += x * x;
                for (int q = 0; q < 4; ++q) dt[q][s] += x * qv[q];
            }
        }
    }
    // the reduction of block_sum, for every value at once: simd_sum, one partial per simdgroup, simd_sum of those
    for (int s = 0; s < MIX_MAXS; ++s) {
        if (s < S) {
            float v = simd_sum(ss[s]);
            if (lane == 0) red[s * 32 + sg] = v;
            for (int q = 0; q < 4; ++q) {
                if (q < NQ) {
                    float w = simd_sum(dt[q][s]);
                    if (lane == 0) red[(MIX_MAXS + q * MIX_MAXS + s) * 32 + sg] = w;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float scale = rsqrt((float)n);
        for (int s = 0; s < MIX_MAXS; ++s) {
            if (s < S) {
                float t = simd_sum(lane < nsg ? red[s * 32 + lane] : 0.0f);
                float iv = rsqrt(t / n + 1e-6f);
                if (lane == 0) inv[s] = iv;
                for (int q = 0; q < 4; ++q) {
                    if (q < NQ) {
                        float d = simd_sum(lane < nsg ? red[(MIX_MAXS + q * MIX_MAXS + s) * 32 + lane] : 0.0f);
                        if (lane == 0) sc[q * MIX_MAXS + s] = d * iv * scale;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int q = 0; q < a.nq; ++q) {
            float m = -1e30f;
            for (int s = 0; s < S; ++s) m = fmax(m, sc[q * MIX_MAXS + s]);
            float z = 0.0f;
            for (int s = 0; s < S; ++s) { float e = exp(sc[q * MIX_MAXS + s] - m); sc[q * MIX_MAXS + s] = e; z += e; }
            for (int s = 0; s < S; ++s) sc[q * MIX_MAXS + s] *= inv[s] / z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < a.nq; ++q)
        for (int i = tid; i < n; i += nt) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) acc += sc[q * MIX_MAXS + s] * st[s][i];
            a.out[q * n + i] = acc;
        }
}

// cat = [rms(cur), rms(msg)] for the loop controller
struct CtlCatArgs { device const float* cur; device const float* msg; device float* cat; int n; };
kernel void ctl_cat(constant CtlCatArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    for (int k = 0; k < 2; ++k) {
        device const float* x = k ? a.msg : a.cur;
        float ss = 0.0f;
        for (int i = tid; i < a.n; i += nt) ss += x[i] * x[i];
        ss = block_sum(ss, red, lane, sg, nsg);
        float s = rsqrt(ss / a.n + 1e-6f);
        for (int i = tid; i < a.n; i += nt) a.cat[k * a.n + i] = x[i] * s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// out = cur - tanh(forget)*cur + tanh(gain)*msg
struct CtlCombineArgs {
    device const float* cur; device const float* msg; device const float* gain; device const float* forget;
    device float* out; int n;
};
kernel void ctl_combine(constant CtlCombineArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < a.n) a.out[i] = a.cur[i] - tanh(a.forget[i]) * a.cur[i] + tanh(a.gain[i]) * a.msg[i];
}

// causal short convolution (4 taps) with residual and optional input-dependent taps per head;
// out = resid + (cur + conv)/div ; hist keeps the last 3 inputs [3][C]
struct ConvArgs {
    device const float* cur; device const float* w; device const float* dyn; int n_heads; device float* hist;
    device const float* resid; device float* out; int C; float div;
};
kernel void conv(constant ConvArgs& a [[buffer(0)]], uint gc [[thread_position_in_grid]]) {
    int c = gc, C = a.C;
    if (c >= C) return;
    float x0 = a.hist[c], x1 = a.hist[C + c], x2 = a.hist[2 * C + c], x3 = a.cur[c];
    device const float* wc = a.w + c * 4;
    float s = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
    if (a.dyn) {
        device const float* t = a.dyn + (c / (C / a.n_heads)) * 4;
        s += x3 * t[0] + x2 * t[1] + x1 * t[2] + x0 * t[3];
    }
    float r = (x3 + s) / a.div;
    a.hist[c] = x1;
    a.hist[C + c] = x2;
    a.hist[2 * C + c] = x3;
    a.out[c] = (a.resid ? a.resid[c] : 0.0f) + r;
}

// q, k, v, r post-processing (one simdgroup per head row) and f16 KV cache store.
// rows: [0,nh) q (128, clip with qscale, x tau if full), [nh,nh+nkv) k (clip), [.., +nkv) v (rmsnorm),
//       [.., +nh) r (16, clip with rscale, x tau)
struct QkvrArgs {
    device float* q; device float* k; device float* v; device float* r;
    device const float* qscale; device const float* rscale;
    int nh, nkv, hd, nrel;
    float qk_clip, rel_clip, eps;
    int full;
    float log_floor, log_alpha;
    device const int* d_pos;
    device u16* kcache; device u16* vcache;
    int cache_len;
    device const KVD* kvd;  // quantized cache of a full-attention layer (null: f16 kcache/vcache)
};
kernel void qkvr_post(constant QkvrArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    int warp = gid >> 5;
    int nh = a.nh, nkv = a.nkv, hd = a.hd;
    int pos = a.d_pos[0];
    float tau = 1.0f;
    if (a.full) tau = 1.0f + a.log_alpha * log(fmax(1.0f, (float)(pos + 1) / a.log_floor));
    int cidx = pos % a.cache_len;
    if (warp < nh) {  // q
        device float* x = a.q + warp * hd;
        device const float* sc = a.qscale + warp * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j] * sc[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = simd_sum(ss);
        float f = a.qk_clip / fmax(sqrt(ss), a.qk_clip) * tau;
        for (int j = 0; j < 4; ++j) x[lane * 4 + j] = vals[j] * f;
    } else if (warp < nh + nkv) {  // k
        int h = warp - nh;
        device float* x = a.k + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = simd_sum(ss);
        float f = a.qk_clip / fmax(sqrt(ss), a.qk_clip);
        if (a.kvd) {
            for (int j = 0; j < 4; ++j) vals[j] *= f;
            kv_store(a.kvd, 0, pos, h, vals, lane);
            return;
        }
        device u16* kc = a.kcache + (long)cidx * nkv * hd + h * hd;
        for (int j = 0; j < 4; ++j) kc[lane * 4 + j] = f2h(vals[j] * f);
    } else if (warp < nh + 2 * nkv) {  // v
        int h = warp - nh - nkv;
        device float* x = a.v + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = simd_sum(ss);
        float s = rsqrt(ss / hd + a.eps);
        if (a.kvd) {
            for (int j = 0; j < 4; ++j) vals[j] *= s;
            kv_store(a.kvd, 1, pos, h, vals, lane);
            return;
        }
        device u16* vc = a.vcache + (long)cidx * nkv * hd + h * hd;
        for (int j = 0; j < 4; ++j) vc[lane * 4 + j] = f2h(vals[j] * s);
    } else if (warp < 2 * nh + 2 * nkv) {  // r
        int h = warp - nh - 2 * nkv;
        device float* x = a.r + h * a.nrel;
        float val = (int)lane < a.nrel ? x[lane] * a.rscale[h * a.nrel + lane] : 0.0f;
        float ss = simd_sum(val * val);
        float f = a.rel_clip / fmax(sqrt(ss), a.rel_clip) * tau;
        if ((int)lane < a.nrel) x[lane] = val * f;
    }
}

// decode attention over an f16 KV cache: one threadgroup per head (8 simdgroups), each simdgroup strides over
// the keys with an online softmax, the sink in the denominator, the relative bias rel_bias[d] . r_h for
// d < extent; output gated by sigmoid(gate)
#define ATT_WARPS 8
struct AttnArgs {
    device const float* q; device const float* r; device const float* sinks; device const float* gate;
    device const u16* kcache; device const u16* vcache; device const float* rel_bias; device const int* d_pos;
    device float* out;
    int nh, nkv, hd, nrel, extent, window, cache_len;
    float scale;
    device const KVD* kvd;
};
kernel void attn_decode(constant AttnArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float tab[1024];
    threadgroup float wm[ATT_WARPS], wl[ATT_WARPS];
    threadgroup float wacc[ATT_WARPS][128];
    int h = bid, kh = h / (a.nh / a.nkv);
    int warp = sg;
    int pos = a.d_pos[0];
    int first = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    int nd = min(pos + 1, a.extent);
    device const float* rh = a.r + h * a.nrel;
    for (int d = tid; d < nd; d += nt) {
        float s = 0.0f;
        for (int i = 0; i < a.nrel; ++i) s += a.rel_bias[d * a.nrel + i] * rh[i];
        tab[d] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qv[4];
    for (int j = 0; j < 4; ++j) qv[j] = a.q[h * a.hd + lane * 4 + j] * a.scale;
    float m = -1e30f, l = 0.0f, acc[4] = {0, 0, 0, 0};
    long kv_stride = (long)a.nkv * a.hd;
    for (int j = first + warp; j <= pos; j += ATT_WARPS) {
        long base = (long)(j % a.cache_len) * kv_stride + kh * a.hd + lane * 4;
        float4 kf, vf;
        if (a.kvd) {
            kf = kv_load4(a.kvd, 0, j, pos, kh, lane * 4);
            vf = kv_load4(a.kvd, 1, j, pos, kh, lane * 4);
        } else {
            device const u16* kp = a.kcache + base;
            device const u16* vp = a.vcache + base;
            kf = float4(h2f(kp[0]), h2f(kp[1]), h2f(kp[2]), h2f(kp[3]));
            vf = float4(h2f(vp[0]), h2f(vp[1]), h2f(vp[2]), h2f(vp[3]));
        }
        float s = qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3];
        s = simd_sum(s);
        int d = pos - j;
        if (d < a.extent) s += tab[d];
        float mn = fmax(m, s);
        float c = exp(m - mn), p = exp(s - mn);
        l = l * c + p;
        for (int t = 0; t < 4; ++t) acc[t] = acc[t] * c + p * vf[t];
        m = mn;
    }
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    for (int t = 0; t < 4; ++t) wacc[warp][lane * 4 + t] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float sink = a.sinks[h];
        float M = sink;
        for (int w = 0; w < ATT_WARPS; ++w) M = fmax(M, wm[w]);
        float L = exp(sink - M);
        float o[4] = {0, 0, 0, 0};
        for (int w = 0; w < ATT_WARPS; ++w) {
            float c = exp(wm[w] - M);
            L += wl[w] * c;
            for (int t = 0; t < 4; ++t) o[t] += wacc[w][lane * 4 + t] * c;
        }
        for (int t = 0; t < 4; ++t) {
            int i = h * a.hd + lane * 4 + t;
            a.out[i] = o[t] / L * sigm(a.gate[i]);
        }
    }
}

// MoE router: sigmoid probs, top-k on probs + bias, weights = probs / (sum + 1e-20) * scale. One simdgroup, 128 experts.
struct RouteArgs {
    device const float* logits; device const float* bias; device int* ids; device float* weights;
    int n_exp, k; float wscale;
};
kernel void moe_route(constant RouteArgs& a [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    float p[4], sel[4];
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        p[j] = e < a.n_exp ? sigm(a.logits[e]) : 0.0f;
        sel[j] = e < a.n_exp ? p[j] + a.bias[e] : -1e30f;
    }
    float sum = 0.0f;
    float chosen_p[16];
    int chosen[16];
    for (int t = 0; t < a.k; ++t) {
        float bv = -1e30f;
        int be = 0x7fffffff;
        for (int j = 0; j < 4; ++j) {
            int e = lane + 32 * j;
            if (sel[j] > bv || (sel[j] == bv && e < be)) { bv = sel[j]; be = e; }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(bv, o);
            int oe = simd_shuffle_xor(be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float pe = 0.0f;
        for (int j = 0; j < 4; ++j)
            if ((int)lane + 32 * j == be) { pe = p[j]; sel[j] = -1e30f; }
        pe = simd_sum(pe);
        chosen[t] = be;
        chosen_p[t] = pe;
        sum += pe;
    }
    if (lane == 0)
        for (int t = 0; t < a.k; ++t) { a.ids[t] = chosen[t]; a.weights[t] = chosen_p[t] / (sum + 1e-20f) * a.wscale; }
}

// h[e][i] = situ(gu[e][i]*s, gu[e][nff+i]*s), s = gate_up scale of expert ids[e] (or 1)
struct SituArgs {
    device const float* gu; device const float* scale; device const int* ids; device float* h;
    int nff; float beta, lb;
};
kernel void moe_situ(constant SituArgs& a [[buffer(0)]], uint2 bid2 [[threadgroup_position_in_grid]],
                     uint2 tid [[thread_position_in_threadgroup]], uint2 nt [[threads_per_threadgroup]]) {
    int e = bid2.y, i = bid2.x * nt.x + tid.x;
    if (i >= a.nff) return;
    float s = a.scale ? a.scale[a.ids[e]] : 1.0f;
    float g = a.gu[e * 2 * a.nff + i] * s, u = a.gu[e * 2 * a.nff + a.nff + i] * s;
    float act = a.beta * tanh(g / a.beta) * sigm(g);
    a.h[e * a.nff + i] = act * a.lb * tanh(u / a.lb);
}

// out[i] = sum_e w[e] * s[ids[e]] * y[e][i]
struct CombineArgs {
    device const float* y; device const float* w; device const float* scale; device const int* ids; int k;
    device float* out; int n;
};
kernel void moe_combine(constant CombineArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.n) return;
    float acc = 0.0f;
    for (int e = 0; e < a.k; ++e) acc += a.w[e] * (a.scale ? a.scale[a.ids[e]] : 1.0f) * a.y[e * a.n + i];
    a.out[i] = acc;
}

struct CopyF32Args { device const float* src; device float* dst; int n; };
kernel void copy_f32(constant CopyF32Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < a.n) a.dst[i] = a.src[i];
}

// softcap the logits in place and pick the argmax; writes the next token and records it at gen[pos]; pos++
struct ArgmaxArgs { device float* logits; int n; float cap; device int* d_tok; device int* d_pos; device int* gen; };
kernel void logits_argmax(constant ArgmaxArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float bv[32];
    threadgroup int bi[32];
    float best = -1e30f;
    int bidx = 0;
    for (int i = tid; i < a.n; i += nt) {
        float v = a.logits[i];
        if (a.cap > 0.0f) { v = a.cap * tanh(v / a.cap); a.logits[i] = v; }
        if (v > best) { best = v; bidx = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(best, o);
        int oi = simd_shuffle_xor(bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int k = 1; k < (int)nsg; ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        int pos = a.d_pos[0];
        a.d_tok[0] = bidx;
        a.gen[pos] = bidx;
        a.d_pos[0] = pos + 1;
    }
}

// softcap the logits, then greedy (temp <= 0) or sample from softmax(logits / temp) with a counter-based RNG;
// writes the next token, records it at gen[pos], pos++. One threadgroup of 1024 threads (kernels6.cu).
inline u64 splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ul;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
    return x ^ (x >> 31);
}

struct SampleArgs {
    device float* logits; int n; float cap; device const float* temp_p; device u64* rng;
    device int* d_tok; device int* d_pos; device int* gen;
};
kernel void logits_sample(constant SampleArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup float wsum[32];
    threadgroup float s_best, s_u;
    threadgroup int s_idx;
    const float temp = a.temp_p[0];
    int n = a.n;
    float best = -1e30f;
    int bidx = 0;
    for (int i = tid; i < n; i += nt) {
        float v = a.logits[i];
        if (a.cap > 0.0f) { v = a.cap * tanh(v / a.cap); a.logits[i] = v; }
        if (v > best) { best = v; bidx = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(best, o);
        int oi = simd_shuffle_xor(bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (int k = 1; k < (int)nsg; ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        s_best = best;
        s_idx = bidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (temp > 0.0f) {
        // each thread owns a contiguous chunk; a scan of the chunk sums finds the sampled index
        float mx = s_best, inv_t = 1.0f / temp;
        int per = (n + nt - 1) / nt;
        int b0 = tid * per, b1 = min(n, b0 + per);
        float local = 0.0f;
        for (int i = b0; i < b1; ++i) local += exp((a.logits[i] - mx) * inv_t);
        float x = simd_prefix_inclusive_sum(local);
        if (lane == 31) wsum[sg] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float y = lane < nsg ? wsum[lane] : 0.0f;
            y = simd_prefix_inclusive_sum(y);
            if (lane < nsg) wsum[lane] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float incl = x + (sg > 0 ? wsum[sg - 1] : 0.0f);
        float excl = incl - local;
        if (tid == 0) {
            u64 st = a.rng[0];
            a.rng[0] = st + 1;
            u64 r = splitmix64(st);
            s_u = (float)((r >> 40) * (1.0f / 16777216.0f)) * wsum[nsg - 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u = s_u;
        if (u >= excl && u < incl && b0 < b1) {
            float acc = excl;
            int pick = b1 - 1;
            for (int i = b0; i < b1; ++i) {
                acc += exp((a.logits[i] - mx) * inv_t);
                if (acc > u) { pick = i; break; }
            }
            s_idx = pick;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        int pos = a.d_pos[0];
        a.d_tok[0] = s_idx;
        a.gen[pos] = s_idx;
        a.d_pos[0] = pos + 1;
    }
}

// =========================================================================================================
// Batched prompt reading (kernels5.cu): a chunk of T tokens through every layer visit at once. Activations
// are [T][n] row after row; the pool of the depth attention is [POOL][T][n].
// =========================================================================================================

// tokens -> normalized embeddings, one threadgroup per token
struct EmbedBArgs {
    device const u8* W; int row_bytes; device const int* toks; device const float* norm_w; device float* out;
    int n; float eps; int type;
};
kernel void embed_b(constant EmbedBArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    int t = bid;
    device const u8* row = a.W + (long)a.toks[t] * a.row_bytes;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int g = tid;
    float ss = 0.0f;
    if (g < a.n / 8) {
        deq8_any(a.type, row, g, v);
        for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    ss = block_sum(ss, red, lane, sg, nsg);
    float s = rsqrt(ss / a.n + a.eps);
    if (g < a.n / 8)
        for (int j = 0; j < 8; ++j) a.out[(long)t * a.n + g * 8 + j] = v[j] * s * a.norm_w[g * 8 + j];
}

// depth mix of the one-token kernel `mix`, one threadgroup per token: states pool[i][t], cur[t]; out [nq][T][n]
struct MixBArgs {
    device const float* pool;
    int i0, i1, i2, i3, i4, i5;
    int nb;
    device const float* cur;
    device const float* queries;
    int nq;
    device float* out;
    int n;
    int T;
};
kernel void mix_b(constant MixBArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float inv[MIX_MAXS];
    threadgroup float sc[MIX_MAXS * 4];
    int idx[6] = {a.i0, a.i1, a.i2, a.i3, a.i4, a.i5};
    int n = a.n, S = a.nb + 1, t = bid;
    long tn = (long)a.T * n;
    device const float* st[MIX_MAXS];
    for (int s = 0; s < a.nb; ++s) st[s] = a.pool + (long)idx[s] * tn + (long)t * n;
    st[a.nb] = a.cur + (long)t * n;
    for (int s = 0; s < S; ++s) {
        float ss = 0.0f;
        for (int i = tid; i < n; i += nt) ss += st[s][i] * st[s][i];
        ss = block_sum(ss, red, lane, sg, nsg);
        if (tid == 0) inv[s] = rsqrt(ss / n + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = rsqrt((float)n);
    for (int q = 0; q < a.nq; ++q) {
        for (int s = 0; s < S; ++s) {
            float dot = 0.0f;
            for (int i = tid; i < n; i += nt) dot += st[s][i] * a.queries[q * n + i];
            dot = block_sum(dot, red, lane, sg, nsg);
            if (tid == 0) sc[q * MIX_MAXS + s] = dot * inv[s] * scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0) {
        for (int q = 0; q < a.nq; ++q) {
            float m = -1e30f;
            for (int s = 0; s < S; ++s) m = fmax(m, sc[q * MIX_MAXS + s]);
            float z = 0.0f;
            for (int s = 0; s < S; ++s) { float e = exp(sc[q * MIX_MAXS + s] - m); sc[q * MIX_MAXS + s] = e; z += e; }
            for (int s = 0; s < S; ++s) sc[q * MIX_MAXS + s] *= inv[s] / z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < a.nq; ++q)
        for (int i = tid; i < n; i += nt) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) acc += sc[q * MIX_MAXS + s] * st[s][i];
            a.out[q * tn + (long)t * n + i] = acc;
        }
}

// cat[t] = [rms(cur[t]), rms(msg[t])] ([T][2n]), one threadgroup per token
kernel void ctl_cat_b(constant CtlCatArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    int t = bid;
    for (int k = 0; k < 2; ++k) {
        device const float* x = (k ? a.msg : a.cur) + (long)t * a.n;
        float ss = 0.0f;
        for (int i = tid; i < a.n; i += nt) ss += x[i] * x[i];
        ss = block_sum(ss, red, lane, sg, nsg);
        float s = rsqrt(ss / a.n + 1e-6f);
        for (int i = tid; i < a.n; i += nt) a.cat[(long)t * 2 * a.n + k * a.n + i] = x[i] * s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// causal short convolution over a chunk, one thread per channel walking the tokens (conv_b of kernels5.cu)
struct ConvBArgs {
    device const float* x; device const float* w; device const float* dyn; int n_heads; device float* hist;
    device const float* resid; device float* out; int C; float div; int T;
};
kernel void conv_b(constant ConvBArgs& a [[buffer(0)]], uint gc [[thread_position_in_grid]]) {
    int c = gc, C = a.C;
    if (c >= C) return;
    float h0 = a.hist[c], h1 = a.hist[C + c], h2 = a.hist[2 * C + c];
    device const float* wc = a.w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    int head = a.dyn ? c / (C / a.n_heads) : 0;
    for (int t = 0; t < a.T; ++t) {
        float x3 = a.x[(long)t * C + c];
        float s = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (a.dyn) {
            device const float* tp = a.dyn + (long)t * a.n_heads * 4 + head * 4;
            s += x3 * tp[0] + h2 * tp[1] + h1 * tp[2] + h0 * tp[3];
        }
        a.out[(long)t * C + c] = (a.resid ? a.resid[(long)t * C + c] : 0.0f) + (x3 + s) / a.div;
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
    a.hist[c] = h0;
    a.hist[C + c] = h1;
    a.hist[2 * C + c] = h2;
}

// qkvr_post for T tokens at positions pos0 + t: one simdgroup per (token, head row)
struct QkvrBArgs {
    device float* q; device float* k; device float* v; device float* r;
    device const float* qscale; device const float* rscale;
    int nh, nkv, hd, nrel;
    float qk_clip, rel_clip, eps;
    int full;
    float log_floor, log_alpha;
    device const int* d_pos;
    device u16* kcache; device u16* vcache;
    int cache_len;
    int T;
    device const KVD* kvd;
};
kernel void qkvr_post_b(constant QkvrBArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    int gw = gid >> 5;
    int nh = a.nh, nkv = a.nkv, hd = a.hd;
    int per = 2 * nh + 2 * nkv;
    int t = gw / per, warp = gw % per;
    if (t >= a.T) return;
    int pos = a.d_pos[0] + t;
    float tau = 1.0f;
    if (a.full) tau = 1.0f + a.log_alpha * log(fmax(1.0f, (float)(pos + 1) / a.log_floor));
    int cidx = pos % a.cache_len;
    int C = nkv * hd;
    if (warp < nh) {
        device float* x = a.q + (long)t * nh * hd + warp * hd;
        device const float* sc = a.qscale + warp * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j] * sc[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = simd_sum(ss);
        float f = a.qk_clip / fmax(sqrt(ss), a.qk_clip) * tau;
        for (int j = 0; j < 4; ++j) x[lane * 4 + j] = vals[j] * f;
    } else if (warp < nh + 2 * nkv) {
        int isv = warp >= nh + nkv;
        int h = warp - nh - (isv ? nkv : 0);
        device const float* x = (isv ? a.v : a.k) + (long)t * C + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = simd_sum(ss);
        float f = isv ? rsqrt(ss / hd + a.eps) : a.qk_clip / fmax(sqrt(ss), a.qk_clip);
        if (a.kvd) {
            for (int j = 0; j < 4; ++j) vals[j] *= f;
            kv_store(a.kvd, isv, pos, h, vals, lane);
            return;
        }
        device u16* dst = (isv ? a.vcache : a.kcache) + (long)cidx * C + h * hd;
        for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = f2h(vals[j] * f);
    } else {
        int h = warp - nh - 2 * nkv;
        device float* x = a.r + (long)t * nh * a.nrel + h * a.nrel;
        float val = (int)lane < a.nrel ? x[lane] * a.rscale[h * a.nrel + lane] : 0.0f;
        float ss = simd_sum(val * val);
        float f = a.rel_clip / fmax(sqrt(ss), a.rel_clip) * tau;
        if ((int)lane < a.nrel) x[lane] = val * f;
    }
}

// attention for T queries at positions pos0 + t: grid (nh, T), the math of attn_decode
kernel void attn_b(constant AttnArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],
                   uint2 tid2 [[thread_position_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]],
                   uint2 ntg [[threadgroups_per_grid]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tab[1024];
    threadgroup float wm[ATT_WARPS], wl[ATT_WARPS];
    threadgroup float wacc[ATT_WARPS][128];
    int h = bid.x, t = bid.y, kh = h / (a.nh / a.nkv);
    int tid = tid2.x, nt = nt2.x, warp = sg;
    int pos = a.d_pos[0] + t;
    int first = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    int nd = min(pos + 1, a.extent);
    device const float* rh = a.r + (long)t * a.nh * a.nrel + h * a.nrel;
    for (int d = tid; d < nd; d += nt) {
        float s = 0.0f;
        for (int i = 0; i < a.nrel; ++i) s += a.rel_bias[d * a.nrel + i] * rh[i];
        tab[d] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long qo = (long)t * a.nh * a.hd + h * a.hd;
    float qv[4];
    for (int j = 0; j < 4; ++j) qv[j] = a.q[qo + lane * 4 + j] * a.scale;
    float m = -1e30f, l = 0.0f, acc[4] = {0, 0, 0, 0};
    long kv_stride = (long)a.nkv * a.hd;
    const int last = a.d_pos[0] + (int)ntg.y - 1;  // the whole chunk is written before its attention
    for (int j = first + warp; j <= pos; j += ATT_WARPS) {
        long base = (long)(j % a.cache_len) * kv_stride + kh * a.hd + lane * 4;
        float4 kf, vf;
        if (a.kvd) {
            kf = kv_load4(a.kvd, 0, j, last, kh, lane * 4);
            vf = kv_load4(a.kvd, 1, j, last, kh, lane * 4);
        } else {
            device const u16* kp = a.kcache + base;
            device const u16* vp = a.vcache + base;
            kf = float4(h2f(kp[0]), h2f(kp[1]), h2f(kp[2]), h2f(kp[3]));
            vf = float4(h2f(vp[0]), h2f(vp[1]), h2f(vp[2]), h2f(vp[3]));
        }
        float s = qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3];
        s = simd_sum(s);
        int d = pos - j;
        if (d < a.extent) s += tab[d];
        float mn = fmax(m, s);
        float c = exp(m - mn), p = exp(s - mn);
        l = l * c + p;
        for (int u = 0; u < 4; ++u) acc[u] = acc[u] * c + p * vf[u];
        m = mn;
    }
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    for (int u = 0; u < 4; ++u) wacc[warp][lane * 4 + u] = acc[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        float sink = a.sinks[(long)t * a.nh + h];
        float M = sink;
        for (int w = 0; w < ATT_WARPS; ++w) M = fmax(M, wm[w]);
        float L = exp(sink - M);
        float o[4] = {0, 0, 0, 0};
        for (int w = 0; w < ATT_WARPS; ++w) {
            float c = exp(wm[w] - M);
            L += wl[w] * c;
            for (int u = 0; u < 4; ++u) o[u] += wacc[w][lane * 4 + u] * c;
        }
        for (int u = 0; u < 4; ++u) {
            long i = qo + lane * 4 + u;
            a.out[i] = o[u] / L * sigm(a.gate[i]);
        }
    }
}

// router top-k for T tokens, one simdgroup per token
kernel void moe_route_b(constant RouteArgs& a [[buffer(0)]], uint bid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    int t = bid;
    device const float* logits = a.logits + (long)t * a.n_exp;
    float p[4], sel[4];
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        p[j] = e < a.n_exp ? sigm(logits[e]) : 0.0f;
        sel[j] = e < a.n_exp ? p[j] + a.bias[e] : -1e30f;
    }
    float sum = 0.0f;
    float chosen_p[16];
    int chosen[16];
    for (int s = 0; s < a.k; ++s) {
        float bv = -1e30f;
        int be = 0x7fffffff;
        for (int j = 0; j < 4; ++j) {
            int e = lane + 32 * j;
            if (sel[j] > bv || (sel[j] == bv && e < be)) { bv = sel[j]; be = e; }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(bv, o);
            int oe = simd_shuffle_xor(be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float pe = 0.0f;
        for (int j = 0; j < 4; ++j)
            if ((int)lane + 32 * j == be) { pe = p[j]; sel[j] = -1e30f; }
        pe = simd_sum(pe);
        chosen[s] = be;
        chosen_p[s] = pe;
        sum += pe;
    }
    if (lane == 0)
        for (int s = 0; s < a.k; ++s) {
            a.ids[t * a.k + s] = chosen[s];
            a.weights[t * a.k + s] = chosen_p[s] / (sum + 1e-20f) * a.wscale;
        }
}

// group the T*k assignments by expert: off [n_exp + 1] then the count and list of the active experts;
// alist = assignment ids a = t*k + slot, sorted by expert (any order inside an expert). One threadgroup.
struct SortArgs { device const int* ids; int na; int n_exp; device int* off; device int* alist; device int* tiles; };
kernel void moe_sort(constant SortArgs& a [[buffer(0)]], uint tid [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_int cnt[256];
    threadgroup atomic_int pos[256];
    for (int e = tid; e < a.n_exp; e += nt) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < a.na; i += nt) atomic_fetch_add_explicit(&cnt[a.ids[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int s = 0, na2 = 0;
        for (int e = 0; e < a.n_exp; ++e) {
            int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            a.off[e] = s;
            atomic_store_explicit(&pos[e], s, memory_order_relaxed);
            s += c;
            if (c > 0) a.off[a.n_exp + 2 + na2++] = e;
        }
        a.off[a.n_exp] = s;
        a.off[a.n_exp + 1] = na2;
        // the GEMM tiles of the grouped matrices: tiles[0] = count, then expert | (tile << 16), GM rows a tile
        if (a.tiles) {
            int nt = 0;
            for (int e = 0; e < a.n_exp; ++e) {
                int c = a.off[e + 1] - a.off[e];
                for (int t = 0; t * 32 < c; ++t) a.tiles[1 + nt++] = e | (t << 16);
            }
            a.tiles[0] = nt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < a.na; i += nt) {
        int p = atomic_fetch_add_explicit(&pos[a.ids[i]], 1, memory_order_relaxed);
        a.alist[p] = i;
    }
}

// moe[t][c] = sum_s w[t*k+s] * dscale[ids] * y[t*k+s][c]; grid (n/256, T)
struct CombineBArgs {
    device const float* y; device const float* w; device const float* scale; device const int* ids; int k;
    device float* out; int n; int T;
};
kernel void moe_combine_b(constant CombineBArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]], uint2 nt [[threads_per_threadgroup]]) {
    int t = bid.y, i = bid.x * nt.x + tid.x;
    if (i >= a.n) return;
    float acc = 0.0f;
    for (int s = 0; s < a.k; ++s) {
        int e = t * a.k + s;
        acc += a.w[e] * (a.scale ? a.scale[a.ids[e]] : 1.0f) * a.y[(long)e * a.n + i];
    }
    a.out[(long)t * a.n + i] = acc;
}

struct PosAddArgs { device int* d_pos; int n; };
kernel void pos_add(constant PosAddArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) a.d_pos[0] += a.n;
}

// ---------------------------------------------------------------------------------------------------------
// GEMM with dequantization on the fly: Y[a][r] = sum_k W[mat][r][k] * X[a / x_div][k], on the simdgroup
// 8x8 matrix units in f32. Tile: GM activation rows x GN weight rows, K step GK; 128 threads = 4
// simdgroups, each one owns GN/4 = 16 weight rows of the tile for all GM activation rows.
// dense: one matrix, a = 0..N-1. grouped (alist != 0): z = expert, a = alist[off[e] + i].
#define GM 32
#define GN 64
#define GK 32
struct GemmArgs {
    device const u8* W; long ms; int rb; int rows; int cols;
    device const float* X; int x_div; device float* Y; int N;
    device const int* alist; device const int* off; device const int* tiles;
};
template <int T>
inline void gemm_impl(constant GemmArgs& a, threadgroup float* Xs, threadgroup float* Ws, threadgroup int* arow,
                      threadgroup u64* s64, threadgroup u32* s32, threadgroup u8* ssg, uint3 bid, uint tid, uint sg) {
    // grouped: y walks the list of tiles of the active experts written by moe_sort (no empty threadgroups for
    // the experts no token chose); dense: y = tile of GM activation rows
    int e = 0, n0 = bid.y * GM, r0 = bid.x * GN;
    int cnt = a.N, base = 0;
    if (a.alist) {
        if ((int)bid.y >= a.tiles[0]) return;
        int tl = a.tiles[1 + bid.y];
        e = tl & 0xffff;
        n0 = (tl >> 16) * GM;
        base = a.off[e];
        cnt = a.off[e + 1] - base;
    }
    if (n0 >= cnt) return;
    int nn = min(GM, cnt - n0);
    if (tid < GM) arow[tid] = (int)tid < nn ? (a.alist ? a.alist[base + n0 + tid] : n0 + (int)tid) : -1;
    // the IQ grids in threadgroup memory, as in the GEMV: lookups with a different index in every thread are
    // slow from the constant address space
    if (n64(T) > 1) {
        constant u64* src = grid64(T);
        for (int i = tid; i < n64(T); i += 128) s64[i] = src[i];
    }
    if (n32(T) > 1) for (int i = tid; i < 256; i += 128) s32[i] = IQ3XXS_GRID[i];
    if (nsg(T) > 1) for (int i = tid; i < 128; i += 128) ssg[i] = KSIGNS_IQ2XS[i];
    device const u8* Wm = expert_w(a.W, a.ms, a.alist ? e : 0);
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 eye = simdgroup_float8x8(1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k0 = 0; k0 < a.cols; k0 += GK) {
        // weights: GN rows x GK columns, row after row (8 consecutive values per group, two float4 stores)
        for (int gi = tid; gi < GN * (GK / 8); gi += 128) {
            int rr = gi >> 2, gg = gi & 3;
            float v[8];
            int r = r0 + rr;
            if (r < a.rows)
                deq8<T>(Wm + (long)r * a.rb, (k0 >> 3) + gg, v, (threadgroup const u64*)s64,
                        (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
            else for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            threadgroup float4* dst = (threadgroup float4*)(Ws + rr * GK + gg * 8);
            dst[0] = float4(v[0], v[1], v[2], v[3]);
            dst[1] = float4(v[4], v[5], v[6], v[7]);
        }
        // activations: GM rows x GK columns
        for (int i = tid; i < GM * GK / 4; i += 128) {
            int c = i / (GK / 4), k4 = i % (GK / 4);
            int ar = arow[c];
            ((threadgroup float4*)Xs)[i] = ar >= 0 ? ((device const float4*)(a.X + (long)(ar / a.x_div) * a.cols + k0))[k4]
                                                   : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // the GK columns of this step into fresh partial sums, then added to the totals once: a long running
        // sum of every column one after the other rounds about as many times as there are columns (2e-6 of the
        // output with 2304 columns, 20x the GEMV, which sums in 32 lanes), blocked sums round far less
        simdgroup_float8x8 part[4][2];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) part[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < GK; kk += 8) {
            simdgroup_float8x8 A[4], B[2];
            for (int i = 0; i < 4; ++i) simdgroup_load(A[i], Xs + i * 8 * GK + kk, GK);
            // weight rows are stored row after row: load the 8x8 block transposed (k x row)
            for (int j = 0; j < 2; ++j) simdgroup_load(B[j], Ws + (sg * 16 + j * 8) * GK + kk, GK, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(part[i][j], A[i], B[j], part[i][j]);
        }
        // acc += part, as part x identity + acc (exact: every product is by 1 or 0)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], part[i][j], eye, acc[i][j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the results through threadgroup memory (the weight tile is free now), then to their rows of Y
    threadgroup float* Cs = Ws;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], Cs + i * 8 * GN + sg * 16 + j * 8, GN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < GM * GN; i += 128) {
        int c = i / GN, rr = i % GN;
        int ar = arow[c], r = r0 + rr;
        if (ar >= 0 && r < a.rows) a.Y[(long)ar * a.rows + r] = Cs[c * GN + rr];
    }
}

#define GEMM_KERNEL(NAME, T)                                                                                   \
    kernel void NAME(constant GemmArgs& a [[buffer(0)]], uint3 bid [[threadgroup_position_in_grid]],           \
                     uint3 tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
        threadgroup float Xs[GM * GK];                                                                         \
        threadgroup float Ws[GN * GK > GM * GN ? GN * GK : GM * GN];                                           \
        threadgroup int arow[GM];                                                                              \
        threadgroup u64 s64[n64(T)];                                                                           \
        threadgroup u32 s32[n32(T)];                                                                           \
        threadgroup u8 ssg[nsg(T)];                                                                            \
        gemm_impl<T>(a, Xs, Ws, arow, s64, s32, ssg, bid, tid.x, sg);                                          \
    }
GEMM_KERNEL(gemm_f32, T_F32)
GEMM_KERNEL(gemm_f16, T_F16)
GEMM_KERNEL(gemm_bf16, T_BF16)
GEMM_KERNEL(gemm_q8_0, T_Q8_0)
GEMM_KERNEL(gemm_q4_k, T_Q4_K)
GEMM_KERNEL(gemm_q5_k, T_Q5_K)
GEMM_KERNEL(gemm_q6_k, T_Q6_K)
GEMM_KERNEL(gemm_iq2_xxs, T_IQ2_XXS)
GEMM_KERNEL(gemm_iq2_xs, T_IQ2_XS)
GEMM_KERNEL(gemm_iq2_s, T_IQ2_S)
GEMM_KERNEL(gemm_iq3_xxs, T_IQ3_XXS)
GEMM_KERNEL(gemm_iq4_nl, T_IQ4_NL)
GEMM_KERNEL(gemm_nvfp4, T_NVFP4)
GEMM_KERNEL(gemm_q2_0, T_Q2_0)
GEMM_KERNEL(gemm_iq1_s, T_IQ1_S)
GEMM_KERNEL(gemm_iq4_xs, T_IQ4_XS)

#ifdef INKWELL_TENSOR
// ---------------------------------------------------------------------------------------------------------
// The GEMM above on the matrix units of Metal 4 (M5 and later: the neural accelerators of the GPU cores), as
// llama.cpp does on these chips (kernel_mul_mm_id_tensor of ggml-metal, llama.cpp v1.1.0,
// ggml/src/ggml-metal/kernels/mul_mm_tensor.metal): weights and activations in half in threadgroup memory,
// products summed in f32 by mpp::tensor_ops::matmul2d. Same tiles, grid and arguments as gemm_impl; the token
// tile runs as two halves of 16, the second skipped when the expert has no more than 16 tokens in it.
// SPLIT (the default): each operand as two halves, v = hi + lo (lo = the rounding error of hi), and the product
// as hi.hi + lo.hi + hi.lo (three matmuls into the same f32 sums; one matmul over K = 3 GK with the halves side
// by side read prompts slower on the M5 Pro).
// The dropped lo.lo term is about 2^-22 of a product, so the sums come out as close to the f32 GEMM as the f32
// GEMM is to the one-token path. Without SPLIT (INKWELL_METAL_TENSOR_HALF=1) plain half operands: faster, with
// a larger difference from the one-token path. Compiled only in the second library (language 4.0).
template <int T, bool SPLIT>
inline void gemmt_impl(constant GemmArgs& a, threadgroup half* sa, threadgroup half* sb, threadgroup int* arow,
                       threadgroup u64* s64, threadgroup u32* s32, threadgroup u8* ssg, uint3 bid, uint tid) {
    int e = 0, n0 = bid.y * GM, r0 = bid.x * GN;
    int cnt = a.N, base = 0;
    if (a.alist) {
        if ((int)bid.y >= a.tiles[0]) return;
        int tl = a.tiles[1 + bid.y];
        e = tl & 0xffff;
        n0 = (tl >> 16) * GM;
        base = a.off[e];
        cnt = a.off[e + 1] - base;
    }
    if (n0 >= cnt) return;
    int nn = min(GM, cnt - n0);
    if (tid < GM) arow[tid] = (int)tid < nn ? (a.alist ? a.alist[base + n0 + tid] : n0 + (int)tid) : -1;
    if (n64(T) > 1) {
        constant u64* src = grid64(T);
        for (int i = tid; i < n64(T); i += 128) s64[i] = src[i];
    }
    if (n32(T) > 1) for (int i = tid; i < 256; i += 128) s32[i] = IQ3XXS_GRID[i];
    if (nsg(T) > 1) for (int i = tid; i < 128; i += 128) ssg[i] = KSIGNS_IQ2XS[i];
    device const u8* Wm = expert_w(a.W, a.ms, a.alist ? e : 0);
    // sa: GN weight rows x GK, then (SPLIT) their lo halves; sb: GM activation rows x GK, then their lo halves
    threadgroup half* sal = sa + GN * GK;
    threadgroup half* sbl = sb + GM * GK;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(GK, GN));
    auto tAl = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sal, dextents<int32_t, 2>(GK, GN));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb, dextents<int32_t, 2>(GK, GM / 2));
    auto tB1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + GM / 2 * GK, dextents<int32_t, 2>(GK, GM / 2));
    auto tB0l = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sbl, dextents<int32_t, 2>(GK, GM / 2));
    auto tB1l = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sbl + GM / 2 * GK, dextents<int32_t, 2>(GK, GM / 2));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(GM / 2, GN, GK, false, true, false,
                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto c0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto c1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    for (short i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    for (short i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;
    const bool hi = nn > GM / 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k0 = 0; k0 < a.cols; k0 += GK) {
        for (int gi = tid; gi < GN * (GK / 8); gi += 128) {
            int rr = gi >> 2, gg = gi & 3;
            float v[8];
            int r = r0 + rr;
            if (r < a.rows)
                deq8<T>(Wm + (long)r * a.rb, (k0 >> 3) + gg, v, (threadgroup const u64*)s64,
                        (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
            else for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            float4 v0 = float4(v[0], v[1], v[2], v[3]), v1 = float4(v[4], v[5], v[6], v[7]);
            half4 h0 = half4(v0), h1 = half4(v1);
            threadgroup half4* dst = (threadgroup half4*)(sa + rr * GK + gg * 8);
            dst[0] = h0;
            dst[1] = h1;
            if (SPLIT) {
                threadgroup half4* dl = (threadgroup half4*)(sal + rr * GK + gg * 8);
                dl[0] = half4(v0 - float4(h0));
                dl[1] = half4(v1 - float4(h1));
            }
        }
        for (int i = tid; i < GM * GK / 4; i += 128) {
            int c = i / (GK / 4), k4 = i % (GK / 4);
            int ar = arow[c];
            float4 x = ar >= 0 ? ((device const float4*)(a.X + (long)(ar / a.x_div) * a.cols + k0))[k4] : float4(0.0f);
            half4 xh = half4(x);
            ((threadgroup half4*)sb)[i] = xh;
            if (SPLIT) ((threadgroup half4*)sbl)[i] = half4(x - float4(xh));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tB0, tA, c0);
        if (SPLIT) {
            mm.run(tB0l, tA, c0);
            mm.run(tB0, tAl, c0);
        }
        if (hi) {
            mm.run(tB1, tA, c1);
            if (SPLIT) {
                mm.run(tB1l, tA, c1);
                mm.run(tB1, tAl, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // sc (over sa, free now): GM activation rows x GN weight rows
    threadgroup float* sc = (threadgroup float*)sa;
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(GN, GM / 2));
    c0.store(tC0);
    if (hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + GM / 2 * GN, dextents<int32_t, 2>(GN, GM / 2));
        c1.store(tC1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < nn * GN; i += 128) {
        int c = i / GN, rr = i % GN;
        int ar = arow[c], r = r0 + rr;
        if (r < a.rows) a.Y[(long)ar * a.rows + r] = sc[c * GN + rr];
    }
}

// sa holds the weight tile (GN x GK halves, twice with SPLIT) and later the result (GM x GN floats)
#define GEMMT_KERNEL1(NAME, T, SPLIT)                                                                          \
    kernel void NAME(constant GemmArgs& a [[buffer(0)]], uint3 bid [[threadgroup_position_in_grid]],           \
                     uint3 tid [[thread_position_in_threadgroup]]) {                                           \
        constexpr int NS = SPLIT ? 2 : 1;                                                                      \
        threadgroup half sa[NS * GN * GK > 2 * GM * GN ? NS * GN * GK : 2 * GM * GN];                          \
        threadgroup half sb[NS * GM * GK];                                                                     \
        threadgroup int arow[GM];                                                                              \
        threadgroup u64 s64[n64(T)];                                                                           \
        threadgroup u32 s32[n32(T)];                                                                           \
        threadgroup u8 ssg[nsg(T)];                                                                            \
        gemmt_impl<T, SPLIT>(a, sa, sb, arow, s64, s32, ssg, bid, tid.x);                                      \
    }
#define GEMMT_KERNEL(NAME, T) GEMMT_KERNEL1(NAME, T, true) GEMMT_KERNEL1(NAME##_half, T, false)
GEMMT_KERNEL(gemmt_f32, T_F32)
GEMMT_KERNEL(gemmt_f16, T_F16)
GEMMT_KERNEL(gemmt_bf16, T_BF16)
GEMMT_KERNEL(gemmt_q8_0, T_Q8_0)
GEMMT_KERNEL(gemmt_q4_k, T_Q4_K)
GEMMT_KERNEL(gemmt_q5_k, T_Q5_K)
GEMMT_KERNEL(gemmt_q6_k, T_Q6_K)
GEMMT_KERNEL(gemmt_iq2_xxs, T_IQ2_XXS)
GEMMT_KERNEL(gemmt_iq2_xs, T_IQ2_XS)
GEMMT_KERNEL(gemmt_iq2_s, T_IQ2_S)
GEMMT_KERNEL(gemmt_iq3_xxs, T_IQ3_XXS)
GEMMT_KERNEL(gemmt_iq4_nl, T_IQ4_NL)
GEMMT_KERNEL(gemmt_nvfp4, T_NVFP4)
GEMMT_KERNEL(gemmt_q2_0, T_Q2_0)
GEMMT_KERNEL(gemmt_iq1_s, T_IQ1_S)
GEMMT_KERNEL(gemmt_iq4_xs, T_IQ4_XS)
#endif

// out[a][i] = x[a / rep][i] (the input of every expert assignment, for the GEMV fallback of the experts)
struct RepeatArgs { device const float* x; device float* out; int n; int rep; int rows; };
kernel void rows_repeat(constant RepeatArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]], uint2 nt [[threads_per_threadgroup]]) {
    int r = bid.y, i = bid.x * nt.x + tid.x;
    if (r >= a.rows || i >= a.n) return;
    a.out[(long)r * a.n + i] = a.x[(long)(r / a.rep) * a.n + i];
}

// ---------------------------------------------------------------------------------------------------------
// Prompt attention on the simdgroup matrix units: one threadgroup per (kv head, 8 tokens), one simdgroup per
// query head of the group (8 heads share a kv head), so every K/V row read from memory serves 64 queries
// instead of 1. Same math as attn_b / attn_decode: scores q.k*scale + rel_bias[d].r_h for d < extent, online
// softmax with the sink in the denominator, output gated by sigmoid(gate). Blocks of 16 keys staged in f32.
#define AK 16
struct AttnMmaArgs {
    device const float* q; device const float* r; device const float* sinks; device const float* gate;
    device const u16* kcache; device const u16* vcache; device const float* rel_bias; device const int* d_pos;
    device float* out;
    int nh, nkv, hd, nrel, extent, window, cache_len;
    float scale;
    int T;
    device const KVD* kvd;
};
kernel void attn_mma_b(constant AttnMmaArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],
                       uint2 tid2 [[thread_position_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Ks[AK * 128];
    threadgroup float Vs[AK * 128];
    threadgroup float Ss[8][8 * AK];
    threadgroup float Ds[8][64];
    // G query heads share a kv head; NB blocks of 8 tokens per threadgroup so that G * NB simdgroups (<= 8)
    // share each K/V block: simdgroup sg = (token block sg / G, head sg % G)
    const int T = a.T;
    const int hd = 128, nh = a.nh, G = nh / a.nkv, NB = max(1, 8 / G);
    const int kh = bid.x, tid = tid2.x, nt = nt2.x;
    const int tg0 = bid.y * 8 * NB;
    const int t0 = tg0 + (sg / G) * 8, h = kh * G + sg % G;
    const int pos0 = a.d_pos[0];
    const int row = lane / 4, cq = lane % 4;
    const int t = min(t0 + row, T - 1);
    const int pos = pos0 + t;
    const int first = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    // the keys of the whole threadgroup (every simdgroup walks the same blocks)
    const int posmax = pos0 + min(tg0 + 8 * NB - 1, T - 1);
    const int jlo = a.window > 0 ? max(0, pos0 + tg0 - a.window + 1) : 0;
    const long qs = (long)nh * hd;
    float rh[16];
    for (int i = 0; i < a.nrel && i < 16; ++i) rh[i] = a.r[(long)t * nh * a.nrel + h * a.nrel + i];
    simdgroup_float8x8 Qf[16], O[16];
    for (int i = 0; i < 16; ++i) {
        simdgroup_load(Qf[i], a.q + (long)t0 * qs + h * hd + i * 8, qs);
        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -1e30f, l = 0.0f;
    const long kv_stride = (long)a.nkv * hd;
    for (int jb = jlo; jb <= posmax; jb += AK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < AK * 32; i += nt) {
            int key = i / 32, d4 = i % 32, j = jb + key;
            float4 kv = float4(0.0f), vv = float4(0.0f);
            if (j <= posmax && a.kvd) {
                kv = kv_load4(a.kvd, 0, j, pos0 + T - 1, kh, d4 * 4);
                vv = kv_load4(a.kvd, 1, j, pos0 + T - 1, kh, d4 * 4);
            } else if (j <= posmax) {
                long base = (long)(j % a.cache_len) * kv_stride + kh * hd + d4 * 4;
                kv = float4(h2f(a.kcache[base]), h2f(a.kcache[base + 1]), h2f(a.kcache[base + 2]), h2f(a.kcache[base + 3]));
                vv = float4(h2f(a.vcache[base]), h2f(a.vcache[base + 1]), h2f(a.vcache[base + 2]), h2f(a.vcache[base + 3]));
            }
            ((threadgroup float4*)Ks)[i] = kv;
            ((threadgroup float4*)Vs)[i] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S = Q K^T for the 16 keys (two 8x8 blocks)
        for (int kb = 0; kb < AK / 8; ++kb) {
            simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 Kf;
                simdgroup_load(Kf, Ks + kb * 8 * 128 + i * 8, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S, Qf[i], Kf, S);
            }
            simdgroup_store(S, &Ss[sg][kb * 8], AK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax of the row: 4 lanes per row, 4 keys each
        float sv[4], bm = -1e30f;
        bool ok[4];
        for (int c = 0; c < 4; ++c) {
            int col = cq * 4 + c, j = jb + col, d = pos - j;
            ok[c] = j >= first && j <= pos;
            float s = Ss[sg][row * AK + col] * a.scale;
            if (ok[c] && d < a.extent) {
                device const float* rb = a.rel_bias + (long)d * a.nrel;
                float bsum = 0.0f;
                for (int i = 0; i < a.nrel && i < 16; ++i) bsum += rb[i] * rh[i];
                s += bsum;
            }
            sv[c] = s;
            if (ok[c]) bm = fmax(bm, s);
        }
        bm = fmax(bm, simd_shuffle_xor(bm, 1));
        bm = fmax(bm, simd_shuffle_xor(bm, 2));
        float mn = fmax(m, bm);
        float cf = exp(m - mn);
        float ps = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float p = ok[c] ? exp(sv[c] - mn) : 0.0f;
            Ss[sg][row * AK + cq * 4 + c] = p;
            ps += p;
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * cf + ps;
        m = mn;
        // rescale the rows of O by cf: diag(cf) x O
        Ds[sg][lane] = 0.0f;
        Ds[sg][lane + 32] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (cq == 0) Ds[sg][row * 9] = cf;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D, P[AK / 8];
        simdgroup_load(D, Ds[sg], 8);
        for (int kb = 0; kb < AK / 8; ++kb) simdgroup_load(P[kb], &Ss[sg][kb * 8], AK);
        for (int i = 0; i < 16; ++i) {
            simdgroup_multiply(O[i], D, O[i]);
            for (int kb = 0; kb < AK / 8; ++kb) {
                simdgroup_float8x8 Vf;
                simdgroup_load(Vf, Vs + kb * 8 * 128 + i * 8, 128);
                simdgroup_multiply_accumulate(O[i], P[kb], Vf, O[i]);
            }
        }
    }
    // the sink in the denominator: out = O exp(m - M) / (l exp(m - M) + exp(sink - M)), M = max(m, sink)
    float sink = a.sinks[(long)t * nh + h];
    float M = fmax(m, sink);
    float e = exp(m - M);
    float f = e / (l * e + exp(sink - M));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    Ds[sg][lane] = 0.0f;
    Ds[sg][lane + 32] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (cq == 0) Ds[sg][row * 9] = f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 D;
    simdgroup_load(D, Ds[sg], 8);
    for (int i = 0; i < 16; ++i) {
        simdgroup_multiply(O[i], D, O[i]);
        simdgroup_store(O[i], a.out + (long)t0 * qs + h * hd + i * 8, qs);
    }
    simdgroup_barrier(mem_flags::mem_device);
    // the gate, element by element, on the rows of real tokens
    for (int i = lane; i < 8 * hd; i += 32) {
        int rr = i / hd, dd = i % hd;
        if (t0 + rr >= T) continue;
        long o = (long)(t0 + rr) * qs + h * hd + dd;
        a.out[o] = a.out[o] * sigm(a.gate[o]);
    }
}

#ifdef INKWELL_TENSOR
// ---------------------------------------------------------------------------------------------------------
// attn_mma_b with its two products on the matrix units of Metal 4 (issue #65): S = Q K^T and P V by
// mpp::tensor_ops::matmul2d with f32 operands and f32 sums (no half: the half attempts of
// docs/measurements/2026-12-12_metal-tensor-gemm/attention-attempts.md lost quality), the online softmax, the
// sink and the gate unchanged. Same arguments, grid and threads as attn_mma_b; named gemmt_ so it comes from the
// library compiled with language 4.0 (dev.rs `pipe`). The default on M5 and later; INKWELL_METAL_ATTN_T=0 runs attn_mma_b.
kernel void gemmt_attn_b(constant AttnMmaArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],
                       uint2 tid2 [[thread_position_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Ks[AK * 128];
    threadgroup float Vs[AK * 128];
    threadgroup float Ss[8][8 * AK];
    threadgroup float Ds[8][64];
    // P.V of one 32-column quarter of the head, per simdgroup (8 rows x 32)
    threadgroup float Ts[8][8 * 32];
    // G query heads share a kv head; NB blocks of 8 tokens per threadgroup so that G * NB simdgroups (<= 8)
    // share each K/V block: simdgroup sg = (token block sg / G, head sg % G)
    const int T = a.T;
    const int hd = 128, nh = a.nh, G = nh / a.nkv, NB = max(1, 8 / G);
    const int kh = bid.x, tid = tid2.x, nt = nt2.x;
    const int tg0 = bid.y * 8 * NB;
    const int t0 = tg0 + (sg / G) * 8, h = kh * G + sg % G;
    const int pos0 = a.d_pos[0];
    const int row = lane / 4, cq = lane % 4;
    const int t = min(t0 + row, T - 1);
    const int pos = pos0 + t;
    const int first = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    // the keys of the whole threadgroup (every simdgroup walks the same blocks)
    const int posmax = pos0 + min(tg0 + 8 * NB - 1, T - 1);
    const int jlo = a.window > 0 ? max(0, pos0 + tg0 - a.window + 1) : 0;
    const long qs = (long)nh * hd;
    float rh[16];
    for (int i = 0; i < a.nrel && i < 16; ++i) rh[i] = a.r[(long)t * nh * a.nrel + h * a.nrel + i];
    simdgroup_float8x8 O[16];
    for (int i = 0; i < 16; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // Q (8 rows of this simdgroup, read where it is), K (16 keys) and V (16 keys, a quarter of the columns) as f32
    // tensors; S = Q K^T and the quarters of P V on the matrix units, f32 operands and sums
    auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>((device float*)(a.q + (long)t0 * qs + h * hd),
                                                                          dextents<int32_t, 2>(hd, 8), array<int32_t, 2>({1, (int32_t)qs}));
    auto tK = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ks, dextents<int32_t, 2>(hd, AK));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&Ss[sg][0], dextents<int32_t, 2>(AK, 8));
    auto tT = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&Ts[sg][0], dextents<int32_t, 2>(32, 8));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, AK, 128, false, true, false,
                                                                   mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
                              execution_simdgroups<1>> mqk;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, 32, AK, false, false, false,
                                                                   mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
                              execution_simdgroups<1>> mpv;
    float m = -1e30f, l = 0.0f;
    const long kv_stride = (long)a.nkv * hd;
    for (int jb = jlo; jb <= posmax; jb += AK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < AK * 32; i += nt) {
            int key = i / 32, d4 = i % 32, j = jb + key;
            float4 kv = float4(0.0f), vv = float4(0.0f);
            if (j <= posmax && a.kvd) {
                kv = kv_load4(a.kvd, 0, j, pos0 + T - 1, kh, d4 * 4);
                vv = kv_load4(a.kvd, 1, j, pos0 + T - 1, kh, d4 * 4);
            } else if (j <= posmax) {
                long base = (long)(j % a.cache_len) * kv_stride + kh * hd + d4 * 4;
                kv = float4(h2f(a.kcache[base]), h2f(a.kcache[base + 1]), h2f(a.kcache[base + 2]), h2f(a.kcache[base + 3]));
                vv = float4(h2f(a.vcache[base]), h2f(a.vcache[base + 1]), h2f(a.vcache[base + 2]), h2f(a.vcache[base + 3]));
            }
            ((threadgroup float4*)Ks)[i] = kv;
            ((threadgroup float4*)Vs)[i] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S = Q K^T for the 16 keys
        {
            auto cS = mqk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
            mqk.run(tQ, tK, cS);
            cS.store(tS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax of the row: 4 lanes per row, 4 keys each
        float sv[4], bm = -1e30f;
        bool ok[4];
        for (int c = 0; c < 4; ++c) {
            int col = cq * 4 + c, j = jb + col, d = pos - j;
            ok[c] = j >= first && j <= pos;
            float s = Ss[sg][row * AK + col] * a.scale;
            if (ok[c] && d < a.extent) {
                device const float* rb = a.rel_bias + (long)d * a.nrel;
                float bsum = 0.0f;
                for (int i = 0; i < a.nrel && i < 16; ++i) bsum += rb[i] * rh[i];
                s += bsum;
            }
            sv[c] = s;
            if (ok[c]) bm = fmax(bm, s);
        }
        bm = fmax(bm, simd_shuffle_xor(bm, 1));
        bm = fmax(bm, simd_shuffle_xor(bm, 2));
        float mn = fmax(m, bm);
        float cf = exp(m - mn);
        float ps = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float p = ok[c] ? exp(sv[c] - mn) : 0.0f;
            Ss[sg][row * AK + cq * 4 + c] = p;
            ps += p;
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * cf + ps;
        m = mn;
        // rescale the rows of O by cf: diag(cf) x O
        Ds[sg][lane] = 0.0f;
        Ds[sg][lane + 32] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (cq == 0) Ds[sg][row * 9] = cf;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D;
        simdgroup_load(D, Ds[sg], 8);
        // O = diag(cf) O + P V, a quarter of the columns at a time: P V on the matrix units into Ts, then one
        // simdgroup product per 8x8 block of O for the rescaling and the sum
        auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&Ss[sg][0], dextents<int32_t, 2>(AK, 8));
        for (int qq = 0; qq < 4; ++qq) {
            auto tV = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Vs + qq * 32, dextents<int32_t, 2>(32, AK),
                                                                                     array<int32_t, 2>({1, 128}));
            auto cT = mpv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
            mpv.run(tP, tV, cT);
            cT.store(tT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < 4; ++i) {
                simdgroup_float8x8 Tf;
                simdgroup_load(Tf, &Ts[sg][i * 8], 32);
                simdgroup_multiply_accumulate(O[qq * 4 + i], D, O[qq * 4 + i], Tf);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // the sink in the denominator: out = O exp(m - M) / (l exp(m - M) + exp(sink - M)), M = max(m, sink)
    float sink = a.sinks[(long)t * nh + h];
    float M = fmax(m, sink);
    float e = exp(m - M);
    float f = e / (l * e + exp(sink - M));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    Ds[sg][lane] = 0.0f;
    Ds[sg][lane + 32] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (cq == 0) Ds[sg][row * 9] = f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 D;
    simdgroup_load(D, Ds[sg], 8);
    for (int i = 0; i < 16; ++i) {
        simdgroup_multiply(O[i], D, O[i]);
        simdgroup_store(O[i], a.out + (long)t0 * qs + h * hd + i * 8, qs);
    }
    simdgroup_barrier(mem_flags::mem_device);
    // the gate, element by element, on the rows of real tokens
    for (int i = lane; i < 8 * hd; i += 32) {
        int rr = i / hd, dd = i % hd;
        if (t0 + rr >= T) continue;
        long o = (long)(t0 + rr) * qs + h * hd + dd;
        a.out[o] = a.out[o] * sigm(a.gate[o]);
    }
}

#endif

// ---------------------------------------------------------------------------------------------------------
// Self-test of the quantized KV (metal-test): kv_store of rows src[isv][pos][h][128] for positions pos0 .. pos0+npos,
// and kv_load4 of every row back, one simdgroup per (position, head, K or V)
struct KvTestArgs {
    device const KVD* kvd;
    device const float* src;
    device float* out;
    int pos0, npos, nkv, last, ntot;
};
kernel void selftest_kv_store(constant KvTestArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    int w = gid >> 5;
    if (w >= 2 * a.npos * a.nkv) return;
    int isv = w & 1, ph = w >> 1, pos = a.pos0 + ph / a.nkv, h = ph % a.nkv;
    float v[4];
    for (int j = 0; j < 4; ++j) v[j] = a.src[(((long)isv * a.ntot + pos) * a.nkv + h) * 128 + lane * 4 + j];
    kv_store(a.kvd, isv, pos, h, v, lane);
}
kernel void selftest_kv_load(constant KvTestArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    int w = gid >> 5;
    if (w >= 2 * a.npos * a.nkv) return;
    int isv = w & 1, ph = w >> 1, pos = a.pos0 + ph / a.nkv, h = ph % a.nkv;
    float4 f = kv_load4(a.kvd, isv, pos, a.last, h, lane * 4);
    for (int j = 0; j < 4; ++j) a.out[(((long)isv * a.ntot + pos) * a.nkv + h) * 128 + lane * 4 + j] = f[j];
}

// ---------------------------------------------------------------------------------------------------------
// telemetry for the console (/console), kernels12.cu: encoded only while a console polls (Engine::set_trace),
// so serving and benchmarks without a console run exactly the kernels they ran before.

// decode: copy the experts chosen at one visit (slot) and their weights out of the per-layer scratch
struct RouteTraceArgs { device const int* ids; device const float* w; device int* tids; device float* tw; int slot, k; };
kernel void route_trace(constant RouteTraceArgs& a [[buffer(0)]], uint tid [[thread_position_in_threadgroup]]) {
    if ((int)tid < a.k) {
        a.tids[a.slot * a.k + tid] = a.ids[tid];
        a.tw[a.slot * a.k + tid] = a.w[tid];
    }
}

// prefill: count how many (token, expert) assignments of a chunk go to each expert of one visit
struct RouteHistArgs { device const int* ids; int n, n_exp; device atomic_int* hist; };
kernel void route_hist_b(constant RouteHistArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                         uint gsz [[threads_per_grid]]) {
    for (int i = gid; i < a.n; i += gsz) {
        int e = a.ids[i];
        if (e >= 0 && e < a.n_exp) atomic_fetch_add_explicit(&a.hist[e], 1, memory_order_relaxed);
    }
}

// the 5 most likely next tokens and their probabilities (softcapped logits, temperature 1), before sampling
// (logits_sample softcaps the logits in place, so this runs first). out: 5 ids (as int) then 5 probabilities.
struct AltsArgs { device const float* logits; int n; float cap; device float* out; };
kernel void top_alts(constant AltsArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float sv[32];
    threadgroup int si[32];
    threadgroup float s_mx, s_sum;
    threadgroup int picked[5];
    int n = a.n;
    float mx = -1e30f;
    for (int i = tid; i < n; i += nt) {
        float v = a.logits[i];
        if (a.cap > 0.0f) v = a.cap * tanh(v / a.cap);
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    if (lane == 0) sv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = sv[0];
        for (int j = 1; j < (int)nsg; ++j) m = max(m, sv[j]);
        s_mx = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (int i = tid; i < n; i += nt) {
        float v = a.logits[i];
        if (a.cap > 0.0f) v = a.cap * tanh(v / a.cap);
        sum += exp(v - s_mx);
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sv[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (int j = 0; j < (int)nsg; ++j) s += sv[j];
        s_sum = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // five rounds of argmax, skipping the ids already picked
    for (int r = 0; r < 5; ++r) {
        float best = -1e30f;
        int bi = 0x7fffffff;
        for (int i = tid; i < n; i += nt) {
            bool skip = false;
            for (int j = 0; j < r; ++j) skip |= picked[j] == i;
            if (skip) continue;
            float v = a.logits[i];
            if (a.cap > 0.0f) v = a.cap * tanh(v / a.cap);
            if (v > best || (v == best && i < bi)) { best = v; bi = i; }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(best, o);
            int oi = simd_shuffle_xor(bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { sv[sg] = best; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float b = sv[0];
            int ib = si[0];
            for (int j = 1; j < (int)nsg; ++j)
                if (sv[j] > b || (sv[j] == b && si[j] < ib)) { b = sv[j]; ib = si[j]; }
            picked[r] = ib;
            ((device int*)a.out)[r] = ib;
            a.out[5 + r] = exp(b - s_mx) / s_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// LoRA on the attention output projection (lora.rs, lora_add of kernels16.cu): y += B (A x), rank r <= 16, one
// threadgroup per token. A is [r][n_in], B is [n_out][r] with the scale in it. *on == 0: off, nothing is done
// (the kernel stays in a recorded token, so a request can switch it without recording again).
struct LoraArgs {
    device const float* x;
    device const float* A;
    device const float* B;
    device float* y;
    device const float* on;
    int n_in;
    int r;
    int n_out;
};
kernel void lora_add(constant LoraArgs& a [[buffer(0)]], TG_ARGS) {
    if (*a.on == 0.0f) return;
    device const float* xt = a.x + (long)bid * a.n_in;
    device float* yt = a.y + (long)bid * a.n_out;
    threadgroup float red[16][32];
    threadgroup float u[16];
    float acc[16];
    for (int j = 0; j < 16; j++) acc[j] = 0.0f;
    for (int i = tid; i < a.n_in; i += nt) {
        float xi = xt[i];
        for (int j = 0; j < 16; j++)
            if (j < a.r) acc[j] += a.A[(long)j * a.n_in + i] * xi;
    }
    for (int j = 0; j < 16; j++) {
        if (j < a.r) {
            float v = simd_sum(acc[j]);
            if (lane == 0) red[j][sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < a.r) {
        float s = 0.0f;
        for (uint w = 0; w < nsg; w++) s += red[tid][w];
        u[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = tid; o < a.n_out; o += nt) {
        float s = 0.0f;
        for (int j = 0; j < a.r; j++) s += a.B[(long)o * a.r + j] * u[j];
        yt[o] += s;
    }
}
