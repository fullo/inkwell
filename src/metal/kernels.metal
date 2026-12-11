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

// @TABLES@ (the lookup tables of src/tables.rs, inserted by metal/mod.rs)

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

template <int T>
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
    for (int r = bid.x * a.rpc + warp; r < r_end; r += nw) {
        device const u8* rowp = base + (long)r * a.row_bytes;
        float acc = 0.0f;
        for (int g = lane; g < G; g += 32) {
            float v[8];
            deq8<T>(rowp, g, v, (threadgroup const u64*)s64, (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
            threadgroup const float4* xp = (threadgroup const float4*)(xs + g * 8);
            float4 p = xp[0], c = xp[1];
            acc += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
        }
        acc = simd_sum(acc);
        if (lane == 0) a.y[(long)slot * a.y_stride + r] = acc;
    }
}

#define GEMV_KERNEL(NAME, T)                                                                                   \
    kernel void NAME(constant GemvArgs& a [[buffer(0)]], threadgroup float* xs [[threadgroup(0)]],             \
                     uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],  \
                     uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],             \
                     uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {   \
        threadgroup u64 s64[n64(T)];                                                                     \
        threadgroup u32 s32[n32(T)];                                                                     \
        threadgroup u8 ssg[nsg(T)];                                                                      \
        gemv_impl<T>(a, xs, s64, s32, ssg, bid, tid, nt, lane, warp, nw);                                      \
    }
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
