// Inkling-2-Mini decode kernels for sm_120 (RTX 5060 Ti), compiled at runtime with NVRTC.
// The lookup tables (iq2xxs_grid, ...) are prepended by the host from src/tables.rs.
// No CUDA headers are used: NVRTC alone, no toolkit needed.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

// Base of expert e in an expert tensor. ms >= 0: the experts are contiguous, ms bytes apart (W + e*ms).
// ms < 0: W points to a table of one address per expert, so that each expert can live in VRAM or in pinned
// host memory (the most used ones in VRAM, the rarely used ones in RAM, read over PCIe).
__device__ __forceinline__ const u8* expert_w(const u8* W, long long ms, int e) {
    return ms < 0 ? ((const u8* const*)W)[e] : W + (long long)e * ms;
}

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ .reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ u16 ld16(const u8* p) { return (u16)p[0] | ((u16)p[1] << 8); }
__device__ __forceinline__ u32 ld32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float ue4m3(u8 x) {
    if (x == 0 || x == 0x7f) return 0.0f;
    int e = (x >> 3) & 0xf, m = x & 7;
    float raw = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return raw * 0.5f;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block-wide sum, any blockDim multiple of 32 up to 1024; red has >= 32 floats
__device__ float block_sum(float v, float* red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}

// ---------------------------------------------------------------------------------------------
// dequantize the g-th group of 8 consecutive elements of a row
// ---------------------------------------------------------------------------------------------
enum { T_F32 = 0, T_F16 = 1, T_BF16 = 2, T_Q8_0 = 3, T_Q4_K = 4, T_Q5_K = 5, T_Q6_K = 6,
       T_IQ2_XXS = 7, T_IQ2_XS = 8, T_IQ2_S = 9, T_IQ3_XXS = 10, T_IQ4_NL = 11, T_NVFP4 = 12,
       T_Q2_0 = 13, T_IQ1_S = 14, T_IQ4_XS = 15, T_IQ3_S = 16 };

__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int* d, int* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <int T>
__device__ __forceinline__ void deq8(const u8* __restrict__ row, int g, float* v, const u64* G64 = 0, const u32* G32 = 0, const u8* SG = 0) {
    if (T == T_F32) {
        const float* p = (const float*)row + g * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = p[j];
    } else if (T == T_F16) {
        const u16* p = (const u16*)row + g * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = h2f(p[j]);
    } else if (T == T_BF16) {
        const u16* p = (const u16*)row + g * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bf2f(p[j]);
    } else if (T == T_Q8_0) {
        const u8* b = row + (g >> 2) * 34;
        float d = h2f(ld16(b));
        const signed char* q = (const signed char*)(b + 2 + (g & 3) * 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * q[j];
    } else if (T == T_Q4_K || T == T_Q5_K) {
        const int bs = T == T_Q4_K ? 144 : 176;
        const u8* b = row + (g >> 5) * bs;
        int e0 = (g & 31) * 8, j64 = e0 >> 6, hi = (e0 >> 5) & 1, l0 = e0 & 31;
        float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(2 * j64 + hi, b + 4, &sc, &m);
        float d1 = d * sc, m1 = dmin * m;
        if (T == T_Q4_K) {
            const u8* qs = b + 16 + j64 * 32 + l0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d1 * ((qs[j] >> (4 * hi)) & 0xf) - m1;
        } else {
            const u8* qh = b + 16 + l0;
            const u8* ql = b + 48 + j64 * 32 + l0;
            u8 mask = 1 << (2 * j64 + hi);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                v[j] = d1 * (((ql[j] >> (4 * hi)) & 0xf) + ((qh[j] & mask) ? 16 : 0)) - m1;
        }
    } else if (T == T_Q6_K) {
        const u8* b = row + (g >> 5) * 210;
        int e0 = (g & 31) * 8, n = e0 >> 7, ee = e0 & 127, quad = ee >> 5, l0 = ee & 31;
        const u8* ql = b + n * 64 + l0 + (quad & 1) * 32;
        const u8* qh = b + 128 + n * 32 + l0;
        const signed char* sc = (const signed char*)(b + 192 + n * 8);
        float d = h2f(ld16(b + 208)) * sc[(l0 >> 4) + 2 * quad];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = ((ql[j] >> (4 * (quad >> 1))) & 0xf) | (((qh[j] >> (2 * quad)) & 3) << 4);
            v[j] = d * (q - 32);
        }
    } else if (T == T_IQ2_XXS) {
        const u8* b = row + (g >> 5) * 66;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u32 a0 = ld32(b + 2 + ib * 8), a1 = ld32(b + 6 + ib * 8);
        float db = d * (0.5f + (a1 >> 28)) * 0.25f;
        const u32* G32v = (const u32*)(G64 ? G64 : IQ2XXS_GRID); int gix = (a0 >> (8 * l)) & 0xff; u32 glo = G32v[2 * gix], ghi = G32v[2 * gix + 1];
        u8 signs = (SG ? SG : KSIGNS_IQ2XS)[(a1 >> (7 * l)) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ2_XS) {
        const u8* b = row + (g >> 5) * 74;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u16 q = ld16(b + 2 + 2 * (4 * ib + l));
        float db = d * (0.5f + ((b[66 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        const u32* G32v = (const u32*)(G64 ? G64 : IQ2XS_GRID); int gix = q & 511; u32 glo = G32v[2 * gix], ghi = G32v[2 * gix + 1];
        u8 signs = (SG ? SG : KSIGNS_IQ2XS)[q >> 9];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ2_S) {
        const u8* b = row + (g >> 5) * 82;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        float db = d * (0.5f + ((b[74 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        int gi = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
        const u32* G32v = (const u32*)(G64 ? G64 : IQ2S_GRID); int gix = gi; u32 glo = G32v[2 * gix], ghi = G32v[2 * gix + 1];
        u8 signs = b[34 + 4 * ib + l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = db * (float)(((j < 4 ? glo : ghi) >> (8 * (j & 3))) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
    } else if (T == T_IQ3_XXS) {
        const u8* b = row + (g >> 5) * 98;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        u32 a = ld32(b + 66 + 4 * ib);
        float db = d * (0.5f + (a >> 28)) * 0.5f;
        u8 signs = (SG ? SG : KSIGNS_IQ2XS)[(a >> (7 * l)) & 127];
        const u32* G3 = G32 ? G32 : IQ3XXS_GRID;
        u32 g1 = G3[b[2 + 8 * ib + 2 * l]], g2 = G3[b[2 + 8 * ib + 2 * l + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = db * (float)((g1 >> (8 * j)) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
            v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xff) * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    } else if (T == T_IQ3_S) {
        // 256 values in 110 bytes: f16 d, 64 low index bytes, 8 bytes of index high bits, 32 sign bytes, 4 bytes of
        // 4-bit scales (llama.cpp dequantize_row_iq3_s, quant.rs); not an Inkling type: only the Qwen4 path reads it
        const u8* b = row + (g >> 5) * 110;
        int ib = (g & 31) >> 2, l = g & 3;
        float d = h2f(ld16(b));
        int sc = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf;
        float db = d * (float)(1 + 2 * sc);
        int h = b[66 + ib];
        const u32* G3 = G32 ? G32 : IQ3S_GRID;
        u32 g1 = G3[b[2 + 8 * ib + 2 * l] | ((h << (8 - 2 * l)) & 256)];
        u32 g2 = G3[b[2 + 8 * ib + 2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
        u8 signs = b[74 + 4 * ib + l];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = db * (float)((g1 >> (8 * j)) & 0xff) * ((signs >> j) & 1 ? -1.f : 1.f);
            v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xff) * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    } else if (T == T_IQ4_NL) {
        const u8* b = row + (g >> 2) * 18;
        int e0 = (g & 3) * 8;
        float d = h2f(ld16(b));
        const u8* qs = b + 2 + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    } else if (T == T_NVFP4) {
        const u8* b = row + (g >> 3) * 36;
        int s = (g & 7) >> 1, half = g & 1;
        float d = ue4m3(b[s]);
        const u8* q = b + 4 + s * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = KVALUES_FP4[(q[j] >> (4 * half)) & 0xf] * d;
    } else if (T == T_Q2_0) {
        // 64 values in 18 bytes: f16 scale, 4 codes per byte from the low bits, value (q - 1) * d
        const u8* b = row + (g >> 3) * 18;
        float d = h2f(ld16(b));
        u32 q = ld16(b + 2 + (g & 7) * 2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = d * (float)((int)((q >> (2 * j)) & 3) - 1);
    } else if (T == T_IQ1_S) {
        // 256 values in 50 bytes: f16 scale, 32 low index bytes, 8 x u16 (high index bits, 3-bit scale, delta sign)
        const u8* b = row + (g >> 5) * 50;
        int ib = (g & 31) >> 2, l = g & 3;
        u32 qh = ld16(b + 34 + 2 * ib);
        float dl = h2f(ld16(b)) * (float)(2 * ((qh >> 12) & 7) + 1);
        float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        const u32* G = (const u32*)IQ1S_GRID;
        int gi = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
        u32 lo = G[2 * gi], hi = G[2 * gi + 1];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = dl * ((float)(signed char)(((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xff) + delta);
    } else if (T == T_IQ4_XS) {
        // 256 values in 136 bytes: f16 scale, u16 high scale bits, 4 bytes of low scale nibbles, IQ4_NL codes
        const u8* b = row + (g >> 5) * 136;
        int ib = (g & 31) >> 2, e0 = (g & 3) * 8;
        int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((ld16(b + 2) >> (2 * ib)) & 3) << 4);
        float dl = h2f(ld16(b)) * (float)(ls - 32);
        const u8* qs = b + 8 + 16 * ib + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = dl * KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    }
}

// ---------------------------------------------------------------------------------------------
// GEMV: y[slot][r] = W[mat(slot)][r] . x[slot]   (mat = ids ? ids[slot] : 0)
// one warp per row, x staged in shared memory, ROWS rows per CTA
// ---------------------------------------------------------------------------------------------
#define GEMV_ROWS 32
template <int T>
__device__ void gemv_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, const int* __restrict__ ids,
                          const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                          int rows, int cols, int rpc) {
    extern __shared__ float xs[];
    __shared__ u64 s64[(T == T_IQ2_S) ? 1024 : (T == T_IQ2_XS) ? 512 : (T == T_IQ2_XXS) ? 256 : 1];
    __shared__ u32 s32[(T == T_IQ3_XXS) ? 256 : (T == T_IQ3_S) ? 512 : 1];
    __shared__ u8 ssg[(T >= T_IQ2_XXS && T <= T_IQ3_XXS) ? 128 : 1];
    int slot = blockIdx.y;
    int mat = ids ? ids[slot] : 0;
    const float* xin = x + (long long)slot * x_stride;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = xin[i];
    if constexpr (T == T_IQ2_S) for (int i = threadIdx.x; i < 1024; i += blockDim.x) s64[i] = IQ2S_GRID[i];
    if constexpr (T == T_IQ2_XS) for (int i = threadIdx.x; i < 512; i += blockDim.x) s64[i] = IQ2XS_GRID[i];
    if constexpr (T == T_IQ2_XXS) for (int i = threadIdx.x; i < 256; i += blockDim.x) s64[i] = IQ2XXS_GRID[i];
    if constexpr (T == T_IQ3_XXS) for (int i = threadIdx.x; i < 256; i += blockDim.x) s32[i] = IQ3XXS_GRID[i];
    if constexpr (T == T_IQ3_S) for (int i = threadIdx.x; i < 512; i += blockDim.x) s32[i] = IQ3S_GRID[i];
    if constexpr (T >= T_IQ2_XXS && T <= T_IQ3_XXS) for (int i = threadIdx.x; i < 128; i += blockDim.x) ssg[i] = KSIGNS_IQ2XS[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int G = cols >> 3;
    int r_end = min(rows, (int)(blockIdx.x + 1) * rpc);
    for (int r = blockIdx.x * rpc + warp; r < r_end; r += nw) {
        const u8* rowp = expert_w(W, mat_stride, mat) + (long long)r * row_bytes;
        float acc = 0.0f;
        #pragma unroll 4
        for (int g = lane; g < G; g += 32) {
            float v[8];
            deq8<T>(rowp, g, v, s64, s32, ssg);
            const float4* xp = (const float4*)(xs + g * 8);
            float4 a = xp[0], c = xp[1];
            acc += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(long long)slot * y_stride + r] = acc;
    }
}

#define GEMV_KERNEL(NAME, T)                                                                                   \
    extern "C" __global__ void NAME(const u8* W, long long mat_stride, int row_bytes, const int* ids,          \
                                    const float* x, int x_stride, float* y, int y_stride, int rows, int cols, int rpc) { \
        gemv_impl<T>(W, mat_stride, row_bytes, ids, x, x_stride, y, y_stride, rows, cols, rpc);                    \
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
GEMV_KERNEL(gemv_iq3_s, T_IQ3_S)

// token embedding (Q4_K row of the current token) + RMS norm with weight
__device__ __forceinline__ void deq8_any(int type, const u8* row, int g, float* v) {
    switch (type) {
        case T_F32: deq8<T_F32>(row, g, v); break;
        case T_F16: deq8<T_F16>(row, g, v); break;
        case T_BF16: deq8<T_BF16>(row, g, v); break;
        case T_Q8_0: deq8<T_Q8_0>(row, g, v); break;
        case T_Q5_K: deq8<T_Q5_K>(row, g, v); break;
        case T_Q6_K: deq8<T_Q6_K>(row, g, v); break;
        case T_IQ4_XS: deq8<T_IQ4_XS>(row, g, v); break;
        case T_IQ4_NL: deq8<T_IQ4_NL>(row, g, v); break;
        case T_Q2_0: deq8<T_Q2_0>(row, g, v); break;
        default: deq8<T_Q4_K>(row, g, v); break;
    }
}

extern "C" __global__ void embed_q4k(const u8* W, int row_bytes, const int* tok, const float* norm_w, float* out,
                                     int n, float eps, int type) {
    __shared__ float red[32];
    const u8* row = W + (long long)tok[0] * row_bytes;
    float v[8] = {0};
    int g = threadIdx.x;  // n/8 threads (288)
    float ss = 0.0f;
    if (g < n / 8) {
        deq8_any(type, row, g, v);
        for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    ss = block_sum(ss, red);
    float s = rsqrtf(ss / n + eps);
    if (g < n / 8)
        for (int j = 0; j < 8; ++j) out[g * 8 + j] = v[j] * s * norm_w[g * 8 + j];
}

// y[i] = rms_norm(x[i]) * w   for blockIdx.x vectors of n elements (w may be null)
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float red[32];
    const float* xi = x + (long long)blockIdx.x * n;
    float* yi = y + (long long)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xi[i] * xi[i];
    ss = block_sum(ss, red);
    float s = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yi[i] = xi[i] * s * (w ? w[i] : 1.0f);
}

// Attention over the depth. States: pool rows i0..i(nb-1) and cur; each RMS-normalized (eps 1e-6).
// out[q] = sum_s softmax_s(state_s . query_q / sqrt(n)) * state_s
#define MIX_MAXS 8
extern "C" __global__ void mix(const float* pool, int i0, int i1, int i2, int i3, int i4, int i5, int nb,
                               const float* cur, const float* queries, int nq, float* out, int n) {
    __shared__ float red[32];
    __shared__ float inv[MIX_MAXS];
    __shared__ float sc[MIX_MAXS * 4];
    int idx[6] = {i0, i1, i2, i3, i4, i5};
    int S = nb + 1;
    const float* st[MIX_MAXS];
    for (int s = 0; s < nb; ++s) st[s] = pool + (long long)idx[s] * n;
    st[nb] = cur;
    for (int s = 0; s < S; ++s) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += st[s][i] * st[s][i];
        ss = block_sum(ss, red);
        if (threadIdx.x == 0) inv[s] = rsqrtf(ss / n + 1e-6f);
        __syncthreads();
    }
    float scale = rsqrtf((float)n);
    for (int q = 0; q < nq; ++q) {
        for (int s = 0; s < S; ++s) {
            float dot = 0.0f;
            for (int i = threadIdx.x; i < n; i += blockDim.x) dot += st[s][i] * queries[q * n + i];
            dot = block_sum(dot, red);
            if (threadIdx.x == 0) sc[q * MIX_MAXS + s] = dot * inv[s] * scale;
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        for (int q = 0; q < nq; ++q) {
            float m = -1e30f;
            for (int s = 0; s < S; ++s) m = fmaxf(m, sc[q * MIX_MAXS + s]);
            float z = 0.0f;
            for (int s = 0; s < S; ++s) { float e = __expf(sc[q * MIX_MAXS + s] - m); sc[q * MIX_MAXS + s] = e; z += e; }
            for (int s = 0; s < S; ++s) sc[q * MIX_MAXS + s] *= inv[s] / z;
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; ++q)
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) acc += sc[q * MIX_MAXS + s] * st[s][i];
            out[q * n + i] = acc;
        }
}

// cat = [rms(cur), rms(msg)] for the loop controller
extern "C" __global__ void ctl_cat(const float* cur, const float* msg, float* cat, int n) {
    __shared__ float red[32];
    for (int k = 0; k < 2; ++k) {
        const float* x = k ? msg : cur;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss, red);
        float s = rsqrtf(ss / n + 1e-6f);
        for (int i = threadIdx.x; i < n; i += blockDim.x) cat[k * n + i] = x[i] * s;
        __syncthreads();
    }
}

// out = cur - tanh(forget)*cur + tanh(gain)*msg
extern "C" __global__ void ctl_combine(const float* cur, const float* msg, const float* gain, const float* forget,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cur[i] - tanhf(forget[i]) * cur[i] + tanhf(gain[i]) * msg[i];
}

// causal short convolution (4 taps) with residual and optional input-dependent taps per head;
// out = resid + (cur + conv)/div ; hist keeps the last 3 inputs [3][C]
extern "C" __global__ void conv(const float* cur, const float* w, const float* dyn, int n_heads, float* hist,
                                const float* resid, float* out, int C, float div) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float x0 = hist[c], x1 = hist[C + c], x2 = hist[2 * C + c], x3 = cur[c];
    const float* wc = w + c * 4;
    float s = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
    if (dyn) {
        const float* t = dyn + (c / (C / n_heads)) * 4;
        s += x3 * t[0] + x2 * t[1] + x1 * t[2] + x0 * t[3];
    }
    float r = (x3 + s) / div;
    hist[c] = x1;
    hist[C + c] = x2;
    hist[2 * C + c] = x3;
    out[c] = (resid ? resid[c] : 0.0f) + r;
}

// q, k, v, r post-processing (one warp per head row) and KV cache store.
// rows: [0,nh) q (128, clip with qscale, x tau if full), [nh,nh+nkv) k (clip), [.., +nkv) v (rmsnorm),
//       [.., +nh) r (16, clip with rscale, x tau)
extern "C" __global__ void qkvr_post(float* q, float* k, float* v, float* r, const float* qscale, const float* rscale,
                                     int nh, int nkv, int hd, int nrel, float qk_clip, float rel_clip, float eps,
                                     int full, float log_floor, float log_alpha, const int* d_pos,
                                     u16* kcache, u16* vcache, int cache_len) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int pos = d_pos[0];
    float tau = 1.0f;
    if (full) tau = 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_floor));
    int cidx = pos % cache_len;
    if (warp < nh) {  // q
        float* x = q + warp * hd;
        const float* sc = qscale + warp * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j] * sc[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float f = qk_clip / fmaxf(sqrtf(ss), qk_clip) * tau;
        for (int j = 0; j < 4; ++j) x[lane * 4 + j] = vals[j] * f;
    } else if (warp < nh + nkv) {  // k
        int h = warp - nh;
        float* x = k + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float f = qk_clip / fmaxf(sqrtf(ss), qk_clip);
        u16* kc = kcache + (long long)cidx * nkv * hd + h * hd;
        for (int j = 0; j < 4; ++j) kc[lane * 4 + j] = f2h(vals[j] * f);
    } else if (warp < nh + 2 * nkv) {  // v
        int h = warp - nh - nkv;
        float* x = v + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float s = rsqrtf(ss / hd + eps);
        u16* vc = vcache + (long long)cidx * nkv * hd + h * hd;
        for (int j = 0; j < 4; ++j) vc[lane * 4 + j] = f2h(vals[j] * s);
    } else if (warp < 2 * nh + 2 * nkv) {  // r
        int h = warp - nh - 2 * nkv;
        float* x = r + h * nrel;
        float val = lane < nrel ? x[lane] * rscale[h * nrel + lane] : 0.0f;
        float ss = warp_sum(val * val);
        float f = rel_clip / fmaxf(sqrtf(ss), rel_clip) * tau;
        if (lane < nrel) x[lane] = val * f;
    }
}

// decode attention: one CTA per head, warps stride over keys with an online softmax, the sink in the denominator,
// the relative bias rel_bias[d] . r_h for d < extent; output gated by sigmoid(gate)
#define ATT_WARPS 8
extern "C" __global__ void attn_decode(const float* q, const float* r, const float* sinks, const float* gate,
                                       const u16* kcache, const u16* vcache, const float* rel_bias, const int* d_pos,
                                       float* out, int nh, int nkv, int hd, int nrel, int extent, int window,
                                       int cache_len, float scale) {
    __shared__ float tab[1024];
    __shared__ float wm[ATT_WARPS], wl[ATT_WARPS];
    __shared__ float wacc[ATT_WARPS][128];
    int h = blockIdx.x, kh = h / (nh / nkv);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int pos = d_pos[0];
    int first = window > 0 ? max(0, pos - window + 1) : 0;
    int nd = min(pos + 1, extent);
    const float* rh = r + h * nrel;
    for (int d = threadIdx.x; d < nd; d += blockDim.x) {
        float s = 0.0f;
        for (int i = 0; i < nrel; ++i) s += rel_bias[d * nrel + i] * rh[i];
        tab[d] = s;
    }
    __syncthreads();
    float qv[4];
    for (int j = 0; j < 4; ++j) qv[j] = q[h * hd + lane * 4 + j] * scale;
    float m = -1e30f, l = 0.0f, acc[4] = {0, 0, 0, 0};
    long long kv_stride = (long long)nkv * hd;
    for (int j = first + warp; j <= pos; j += ATT_WARPS) {
        long long base = (long long)(j % cache_len) * kv_stride + kh * hd + lane * 4;
        const u16* kp = kcache + base;
        float s = qv[0] * h2f(kp[0]) + qv[1] * h2f(kp[1]) + qv[2] * h2f(kp[2]) + qv[3] * h2f(kp[3]);
        s = warp_sum(s);
        int d = pos - j;
        if (d < extent) s += tab[d];
        float mn = fmaxf(m, s);
        float c = __expf(m - mn), p = __expf(s - mn);
        const u16* vp = vcache + base;
        l = l * c + p;
        for (int t = 0; t < 4; ++t) acc[t] = acc[t] * c + p * h2f(vp[t]);
        m = mn;
    }
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    for (int t = 0; t < 4; ++t) wacc[warp][lane * 4 + t] = acc[t];
    __syncthreads();
    if (warp == 0) {
        float sink = sinks[h];
        float M = sink;
        for (int w = 0; w < ATT_WARPS; ++w) M = fmaxf(M, wm[w]);
        float L = __expf(sink - M);
        float o[4] = {0, 0, 0, 0};
        for (int w = 0; w < ATT_WARPS; ++w) {
            float c = __expf(wm[w] - M);
            L += wl[w] * c;
            for (int t = 0; t < 4; ++t) o[t] += wacc[w][lane * 4 + t] * c;
        }
        for (int t = 0; t < 4; ++t) {
            int i = h * hd + lane * 4 + t;
            out[i] = o[t] / L * sigm(gate[i]);
        }
    }
}

// MoE router: sigmoid probs, top-k on probs + bias, weights = probs / (sum + 1e-20) * scale. One warp, 128 experts.
extern "C" __global__ void moe_route(const float* logits, const float* bias, int* ids, float* weights, int n_exp,
                                     int k, float wscale) {
    int lane = threadIdx.x;
    float p[4], sel[4];
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        p[j] = e < n_exp ? sigm(logits[e]) : 0.0f;
        sel[j] = e < n_exp ? p[j] + bias[e] : -1e30f;
    }
    float sum = 0.0f;
    float chosen_p[16];
    int chosen[16];
    for (int t = 0; t < k; ++t) {
        float bv = -1e30f;
        int be = 0x7fffffff;
        for (int j = 0; j < 4; ++j) {
            int e = lane + 32 * j;
            if (sel[j] > bv || (sel[j] == bv && e < be)) { bv = sel[j]; be = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float pe = 0.0f;
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == be) { pe = p[j]; sel[j] = -1e30f; }
        pe = warp_sum(pe);
        chosen[t] = be;
        chosen_p[t] = pe;
        sum += pe;
    }
    if (lane == 0)
        for (int t = 0; t < k; ++t) { ids[t] = chosen[t]; weights[t] = chosen_p[t] / (sum + 1e-20f) * wscale; }
}

// h[e][i] = situ(gu[e][i]*s, gu[e][nff+i]*s), s = gate_up scale of expert ids[e] (or 1)
extern "C" __global__ void moe_situ(const float* gu, const float* scale, const int* ids, float* h, int nff, float beta,
                                    float lb) {
    int e = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nff) return;
    float s = scale ? scale[ids[e]] : 1.0f;
    float g = gu[e * 2 * nff + i] * s, u = gu[e * 2 * nff + nff + i] * s;
    float act = beta * tanhf(g / beta) * sigm(g);
    h[e * nff + i] = act * lb * tanhf(u / lb);
}

// out[i] = sum_e w[e] * s[ids[e]] * y[e][i]
extern "C" __global__ void moe_combine(const float* y, const float* w, const float* scale, const int* ids, int k,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int e = 0; e < k; ++e) acc += w[e] * (scale ? scale[ids[e]] : 1.0f) * y[e * n + i];
    out[i] = acc;
}

extern "C" __global__ void copy_f32(const float* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// softcap the logits in place and pick the argmax; writes the next token and records it at gen[pos]; pos++
extern "C" __global__ void logits_argmax(float* logits, int n, float cap, int* d_tok, int* d_pos, int* gen) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float best = -1e30f;
    int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (cap > 0.0f) { v = cap * tanhf(v / cap); logits[i] = v; }
        if (v > best) { best = v; bidx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { bv[w] = best; bi[w] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        int pos = d_pos[0];
        d_tok[0] = bidx;
        gen[pos] = bidx;
        d_pos[0] = pos + 1;
    }
}
