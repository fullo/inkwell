// =============================================================================================
// integer-dot (dp4a) expert GEMVs. The input is quantized once to int8 per 32 elements (global
// memory), the weights are expanded to int8 and multiplied 4 at a time. No per-CTA staging:
// tables and inputs are read through the L1 cache.
// =============================================================================================

// 16-entry int8 table lookup of the 8 nibbles of q4 (ported from llama.cpp, MIT):
// .x = the values of the low nibbles of the 4 bytes, .y = the values of the high nibbles
__device__ __forceinline__ int2 table16(int q4, u32 t0, u32 t1, u32 t2, u32 t3) {
    u32 tmp[2];
    const u32 sel = (0x32103210 | (((u32)q4 & 0x88888888) >> 1));
    #pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        const u32 shift = 16 * i;
        const u32 lo = __byte_perm(t0, t1, (u32)q4 >> shift);
        const u32 hi = __byte_perm(t2, t3, (u32)q4 >> shift);
        tmp[i] = __byte_perm(lo, hi, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// negate the bytes of (lo, hi) whose bit is set in the 8-bit sign mask
__device__ __forceinline__ void apply_signs(u32& lo, u32& hi, u32 bits) {
    u32 mlo = ((bits & 0x0f) * 0x00204081u) & 0x01010101u;
    u32 mhi = (((bits >> 4) & 0x0f) * 0x00204081u) & 0x01010101u;
    mlo *= 0xffu;
    mhi *= 0xffu;
    lo = __vsub4(lo ^ mlo, mlo);
    hi = __vsub4(hi ^ mhi, mhi);
}

// quantize n floats to int8 with one scale per 32 values. One CTA; blockIdx.y selects a vector.
extern "C" __global__ void quant_q8(const float* x, signed char* xq, float* xd, int n) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    x += (long long)blockIdx.y * n;
    xq += (long long)blockIdx.y * n;
    xd += (long long)blockIdx.y * (n / 32);
    for (int b = w; b < n / 32; b += nw) {
        float v = x[b * 32 + lane];
        float d = warp_max(fabsf(v)) / 127.0f;
        xq[b * 32 + lane] = (signed char)(d > 0.0f ? __float2int_rn(v / d) : 0);
        if (lane == 0) xd[b] = d;
    }
}

// SITU of the gate/up outputs of each selected expert, quantized: grid (1, k)
extern "C" __global__ void situ_q8(const float* gu, const float* gscale, const int* ids, float beta, float lb,
                                   signed char* xq, float* xd, int nff) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int slot = blockIdx.y;
    float s = gscale ? gscale[ids[slot]] : 1.0f;
    const float* gp = gu + (long long)slot * 2 * nff;
    xq += (long long)slot * nff;
    xd += (long long)slot * (nff / 32);
    for (int b = w; b < nff / 32; b += nw) {
        int i = b * 32 + lane;
        float g = gp[i] * s, u = gp[nff + i] * s;
        float v = beta * tanhf(g / beta) * sigm(g) * lb * tanhf(u / lb);
        float d = warp_max(fabsf(v)) / 127.0f;
        xq[i] = (signed char)(d > 0.0f ? __float2int_rn(v / d) : 0);
        if (lane == 0) xd[b] = d;
    }
}

// contribution of the u-th unit of a row: IQ types: a group of 8 elements; NVFP4: a sub-block of 16; IQ4_NL: a block of 32
template <int T>
__device__ __forceinline__ float unit_dot(const u8* __restrict__ row, int u, const int* __restrict__ xq,
                                          const float* __restrict__ xd) {
    if constexpr (T == T_IQ3_XXS) {
        const u8* b = row + (u >> 5) * 98;
        int ib = (u & 31) >> 2, l = u & 3;
        u32 a = ld32(b + 66 + 4 * ib);
        float db = h2f(ld16(b)) * (0.5f + (a >> 28)) * 0.5f;
        u32 lo = __ldg(&IQ3XXS_GRID[b[2 + 8 * ib + 2 * l]]), hi = __ldg(&IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1]]);
        apply_signs(lo, hi, __ldg(&KSIGNS_IQ2XS[(a >> (7 * l)) & 127]));
        int s = __dp4a((int)lo, __ldg(&xq[2 * u]), __dp4a((int)hi, __ldg(&xq[2 * u + 1]), 0));
        return s * db * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_IQ2_XXS) {
        const u8* b = row + (u >> 5) * 66;
        int ib = (u & 31) >> 2, l = u & 3;
        u32 a0 = ld32(b + 2 + ib * 8), a1 = ld32(b + 6 + ib * 8);
        float db = h2f(ld16(b)) * (0.5f + (a1 >> 28)) * 0.25f;
        const u32* G = (const u32*)IQ2XXS_GRID;
        int gi = (a0 >> (8 * l)) & 0xff;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        apply_signs(lo, hi, __ldg(&KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127]));
        int s = __dp4a((int)lo, __ldg(&xq[2 * u]), __dp4a((int)hi, __ldg(&xq[2 * u + 1]), 0));
        return s * db * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_IQ2_XS) {
        const u8* b = row + (u >> 5) * 74;
        int ib = (u & 31) >> 2, l = u & 3;
        u16 q = ld16(b + 2 + 2 * (4 * ib + l));
        float db = h2f(ld16(b)) * (0.5f + ((b[66 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        const u32* G = (const u32*)IQ2XS_GRID;
        int gi = q & 511;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        apply_signs(lo, hi, __ldg(&KSIGNS_IQ2XS[q >> 9]));
        int s = __dp4a((int)lo, __ldg(&xq[2 * u]), __dp4a((int)hi, __ldg(&xq[2 * u + 1]), 0));
        return s * db * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_IQ2_S) {
        const u8* b = row + (u >> 5) * 82;
        int ib = (u & 31) >> 2, l = u & 3;
        float db = h2f(ld16(b)) * (0.5f + ((b[74 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        int gi = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
        const u32* G = (const u32*)IQ2S_GRID;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        apply_signs(lo, hi, b[34 + 4 * ib + l]);
        int s = __dp4a((int)lo, __ldg(&xq[2 * u]), __dp4a((int)hi, __ldg(&xq[2 * u + 1]), 0));
        return s * db * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_NVFP4) {
        const u8* b = row + (u >> 2) * 36;
        int sb = u & 3;
        float d = ue4m3(b[sb]);
        const int* q = (const int*)(b + 4 + sb * 8);
        const u32* K = (const u32*)KVALUES_FP4;
        u32 t0 = __ldg(&K[0]), t1 = __ldg(&K[1]), t2 = __ldg(&K[2]), t3 = __ldg(&K[3]);
        int2 v0 = table16(q[0], t0, t1, t2, t3), v1 = table16(q[1], t0, t1, t2, t3);
        const int* x = xq + u * 4;
        int s = __dp4a(v0.x, __ldg(&x[0]), __dp4a(v1.x, __ldg(&x[1]), __dp4a(v0.y, __ldg(&x[2]), __dp4a(v1.y, __ldg(&x[3]), 0))));
        return s * d * __ldg(&xd[u >> 1]);
    } else if constexpr (T == T_Q2_0) {
        // group of 8: two bytes of 2-bit codes, value (q - 1) * d
        const u8* b = row + (u >> 3) * 18;
        u32 q = ld16(b + 2 + (u & 7) * 2);
        u32 lo = (q & 3) | ((q >> 2) & 3) << 8 | ((q >> 4) & 3) << 16 | ((q >> 6) & 3) << 24;
        u32 hi = ((q >> 8) & 3) | ((q >> 10) & 3) << 8 | ((q >> 12) & 3) << 16 | ((q >> 14) & 3) << 24;
        lo = __vsub4(lo, 0x01010101u);
        hi = __vsub4(hi, 0x01010101u);
        int s = __dp4a((int)lo, __ldg(&xq[2 * u]), __dp4a((int)hi, __ldg(&xq[2 * u + 1]), 0));
        return s * h2f(ld16(b)) * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_IQ1_S) {
        // group of 8: ternary grid values plus a +-1/8 offset on the whole group
        const u8* b = row + (u >> 5) * 50;
        int ib = (u & 31) >> 2, l = u & 3;
        u32 qh = ld16(b + 34 + 2 * ib);
        float dl = h2f(ld16(b)) * (float)(2 * ((qh >> 12) & 7) + 1);
        float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        const u32* G = (const u32*)IQ1S_GRID;
        int gi = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        int x0 = __ldg(&xq[2 * u]), x1 = __ldg(&xq[2 * u + 1]);
        int s = __dp4a((int)lo, x0, __dp4a((int)hi, x1, 0));
        int sx = __dp4a(0x01010101, x0, __dp4a(0x01010101, x1, 0));
        return dl * ((float)s + delta * (float)sx) * __ldg(&xd[u >> 2]);
    } else if constexpr (T == T_IQ4_XS) {
        // a sub-block of 32 with its 6-bit scale
        const u8* b = row + (u >> 3) * 136;
        int ib = u & 7;
        int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((ld16(b + 2) >> (2 * ib)) & 3) << 4);
        float d = h2f(ld16(b)) * (float)(ls - 32);
        const u8* q8 = b + 8 + 16 * ib;
        const u32* K = (const u32*)KVALUES_IQ4NL;
        u32 t0 = __ldg(&K[0]), t1 = __ldg(&K[1]), t2 = __ldg(&K[2]), t3 = __ldg(&K[3]);
        const int* x = xq + u * 8;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = (int)ld32(q8 + 4 * k);
            int2 v = table16(q, t0, t1, t2, t3);
            s = __dp4a(v.x, __ldg(&x[k]), __dp4a(v.y, __ldg(&x[k + 4]), s));
        }
        return s * d * __ldg(&xd[u]);
    } else {  // IQ4_NL
        const u8* b = row + u * 18;
        float d = h2f(ld16(b));
        const u16* q16 = (const u16*)(b + 2);
        const u32* K = (const u32*)KVALUES_IQ4NL;
        u32 t0 = __ldg(&K[0]), t1 = __ldg(&K[1]), t2 = __ldg(&K[2]), t3 = __ldg(&K[3]);
        const int* x = xq + u * 8;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = (int)((u32)q16[2 * k] | ((u32)q16[2 * k + 1] << 16));
            int2 v = table16(q, t0, t1, t2, t3);
            s = __dp4a(v.x, __ldg(&x[k]), __dp4a(v.y, __ldg(&x[k + 4]), s));
        }
        return s * d * __ldg(&xd[u]);
    }
}

template <int T>
__device__ __forceinline__ int units_per_row(int cols) {
    return T == T_NVFP4 ? cols / 16 : (T == T_IQ4_NL || T == T_IQ4_XS) ? cols / 32 : cols / 8;
}

// y[slot][r] = W[ids[slot]][r] . x[slot]  with x int8 (xq, xd) and x_stride elements between slots (0: shared)
template <int T>
__device__ void moe_q8_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, const int* ids,
                            const signed char* xq, const float* xd, int x_stride, float* y, int rows, int cols, int rpc) {
    int slot = blockIdx.y, mat = ids[slot];
    const int* xs = (const int*)(xq + (long long)slot * x_stride);
    const float* ds = xd + (long long)slot * (x_stride / 32);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int U = units_per_row<T>(cols);
    int r_end = min(rows, (int)(blockIdx.x + 1) * rpc);
    for (int r = blockIdx.x * rpc + warp; r < r_end; r += nw) {
        const u8* rowp = W + (long long)mat * mat_stride + (long long)r * row_bytes;
        float acc = 0.0f;
        for (int u = lane; u < U; u += 32) acc += unit_dot<T>(rowp, u, xs, ds);
        acc = warp_sum(acc);
        if (lane == 0) y[(long long)slot * rows + r] = acc;
    }
}

// Same, with the CTA's rows (contiguous bytes) first copied to shared memory with aligned 16-byte loads,
// so that global memory sees fully coalesced wide reads whatever the block layout.
template <int T>
__device__ void moe_q8s_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, const int* ids,
                             const signed char* xq, const float* xd, int x_stride, float* y, int rows, int cols, int rpc) {
    extern __shared__ uint4 sm4[];
    int slot = blockIdx.y, mat = ids[slot];
    const int* xs = (const int*)(xq + (long long)slot * x_stride);
    const float* ds = xd + (long long)slot * (x_stride / 32);
    int r0 = blockIdx.x * rpc;
    int nr = min(rpc, rows - r0);
    const u8* src = W + (long long)mat * mat_stride + (long long)r0 * row_bytes;
    unsigned long long a0 = (unsigned long long)src & ~15ull;
    int off = (int)((unsigned long long)src - a0);
    int nvec = (off + nr * row_bytes + 15) >> 4;
    const uint4* g4 = (const uint4*)a0;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) sm4[i] = __ldg(&g4[i]);
    __syncthreads();
    const u8* base = (const u8*)sm4 + off;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int U = units_per_row<T>(cols);
    for (int r = warp; r < nr; r += nw) {
        const u8* rowp = base + (long long)r * row_bytes;
        float acc = 0.0f;
        for (int u = lane; u < U; u += 32) acc += unit_dot<T>(rowp, u, xs, ds);
        acc = warp_sum(acc);
        if (lane == 0) y[(long long)slot * rows + r0 + r] = acc;
    }
}

#define MOE_Q8S(NAME, T)                                                                                         \
    extern "C" __global__ void NAME(const u8* W, long long ms, int rb, const int* ids, const signed char* xq,     \
                                    const float* xd, int x_stride, float* y, int rows, int cols, int rpc) {     \
        moe_q8s_impl<T>(W, ms, rb, ids, xq, xd, x_stride, y, rows, cols, rpc);                                 \
    }
MOE_Q8S(moe_q8s_iq2_xxs, T_IQ2_XXS)
MOE_Q8S(moe_q8s_iq2_xs, T_IQ2_XS)
MOE_Q8S(moe_q8s_iq2_s, T_IQ2_S)
MOE_Q8S(moe_q8s_iq3_xxs, T_IQ3_XXS)
MOE_Q8S(moe_q8s_nvfp4, T_NVFP4)
MOE_Q8S(moe_q8s_iq4_nl, T_IQ4_NL)
MOE_Q8S(moe_q8s_q2_0, T_Q2_0)
MOE_Q8S(moe_q8s_iq1_s, T_IQ1_S)
MOE_Q8S(moe_q8s_iq4_xs, T_IQ4_XS)

// peak read bandwidth probe
extern "C" __global__ void readbw(const uint4* p, long long n, unsigned* out) {
    unsigned acc = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint4 v = __ldg(&p[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}

#define MOE_Q8(NAME, T)                                                                                      \
    extern "C" __global__ void NAME(const u8* W, long long ms, int rb, const int* ids, const signed char* xq,     \
                                    const float* xd, int x_stride, float* y, int rows, int cols, int rpc) {     \
        moe_q8_impl<T>(W, ms, rb, ids, xq, xd, x_stride, y, rows, cols, rpc);                                  \
    }
MOE_Q8(moe_q8_iq2_xxs, T_IQ2_XXS)
MOE_Q8(moe_q8_iq2_xs, T_IQ2_XS)
MOE_Q8(moe_q8_iq2_s, T_IQ2_S)
MOE_Q8(moe_q8_iq3_xxs, T_IQ3_XXS)
MOE_Q8(moe_q8_nvfp4, T_NVFP4)
MOE_Q8(moe_q8_iq4_nl, T_IQ4_NL)
MOE_Q8(moe_q8_q2_0, T_Q2_0)
MOE_Q8(moe_q8_iq1_s, T_IQ1_S)
MOE_Q8(moe_q8_iq4_xs, T_IQ4_XS)
