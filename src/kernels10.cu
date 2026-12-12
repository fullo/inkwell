// =============================================================================================
// multi-token GEMV for small batches (verification of drafted tokens, short prompts): each weight row
// is read once for up to 16 activation rows; int8 activations (quant_q8s) and dp4a dot products.
// Y[a][r] = W[mat][r] . X[a / x_div]; dense: a = 0..n-1; grouped: blockIdx.z = expert, a from alist.
// =============================================================================================

template <int T>
__device__ __forceinline__ float any_unit(const u8* row, int u, const int* xq, const float* xd, const float* xs) {
    if constexpr (T == T_Q8_0 || T == T_Q6_K || T == T_Q5_K || T == T_Q4_K) return kunit_dot<T>(row, u, xq, xd, xs);
    else return unit_dot<T>(row, u, xq, xd);
}
template <int T>
__device__ __forceinline__ int any_units(int cols) {
    if constexpr (T == T_Q8_0 || T == T_Q6_K || T == T_Q5_K || T == T_Q4_K) return kunits<T>(cols);
    else return units_per_row<T>(cols);
}

template <int T, int GT_MAXN>
__device__ void gemvt_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, int rows, int cols,
                           const float* X, const signed char* xq, const float* xd, const float* xs, int x_div,
                           float* Y, int n, const int* alist, const int* off, int rpc, int nexp) {
    int e = blockIdx.z;
    int cnt = n, base = 0;
    if (alist) {
        // blockIdx.z walks the active experts only
        if ((int)blockIdx.z >= off[nexp + 1]) return;
        e = off[nexp + 2 + blockIdx.z];
        base = off[e];
        cnt = off[e + 1] - base;
    }
    if (cnt <= 0) return;
    const u8* Wm = expert_w(W, mat_stride, alist ? e : 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int r_end = min(rows, (int)(blockIdx.x + 1) * rpc);
    // fewer rows per CTA than warps (small matrices: router, sinks, gates, controller): several warps share a row,
    // each one a slice of its columns, and the partial sums are added in shared memory in a fixed order
    const int wpr = rpc < nw ? nw / rpc : 1;  // warps per row
    const int rpp = nw / wpr;                 // rows per pass
    const int rl = warp / wpr, sub = warp % wpr;
    __shared__ float red[8][GT_MAXN];
    for (int r0 = blockIdx.x * rpc; r0 < r_end; r0 += rpp) {
        const int r = r0 + rl;
        const bool act = rl < rpp && r < r_end;
        const u8* rowp = Wm + (long long)(act ? r : 0) * row_bytes;
        // the activation rows in groups of GT_MAXN: a small GT_MAXN keeps few registers when most experts have one
        // or two tokens; the row is read again from L1 for the next group
        for (int g0 = 0; g0 < cnt; g0 += GT_MAXN) {
            const int gc = min(GT_MAXN, cnt - g0);
            int xr[GT_MAXN], ar[GT_MAXN];
            #pragma unroll
            for (int i = 0; i < GT_MAXN; ++i) {
                int a = i < gc ? (alist ? alist[base + g0 + i] : g0 + i) : 0;
                ar[i] = a;
                xr[i] = a / x_div;
            }
            float acc[GT_MAXN];
            #pragma unroll
            for (int i = 0; i < GT_MAXN; ++i) acc[i] = 0.0f;
            if (act) {
                if constexpr (T == T_F32 || T == T_BF16) {
                    for (int c = lane + 32 * sub; c < cols; c += 32 * wpr) {
                        float w = T == T_BF16 ? bf2f(((const u16*)rowp)[c]) : ((const float*)rowp)[c];
                        #pragma unroll
                        for (int i = 0; i < GT_MAXN; ++i)
                            if (i < gc) acc[i] += w * X[(long long)xr[i] * cols + c];
                    }
                } else {
                    int U = any_units<T>(cols);
                    for (int u = lane + 32 * sub; u < U; u += 32 * wpr) {
                        #pragma unroll
                        for (int i = 0; i < GT_MAXN; ++i)
                            if (i < gc)
                                acc[i] += any_unit<T>(rowp, u, (const int*)(xq + (long long)xr[i] * cols),
                                                      xd + (long long)xr[i] * (cols / 32), xs + (long long)xr[i] * (cols / 32));
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < GT_MAXN; ++i) acc[i] = warp_sum(acc[i]);
            if (wpr == 1) {
                if (act && lane == 0) {
                    #pragma unroll
                    for (int i = 0; i < GT_MAXN; ++i)
                        if (i < gc) Y[(long long)ar[i] * rows + r] = acc[i];
                }
            } else {
                if (lane == 0) {
                    #pragma unroll
                    for (int i = 0; i < GT_MAXN; ++i) red[warp][i] = acc[i];
                }
                __syncthreads();
                if (act && sub == 0 && lane == 0) {
                    #pragma unroll
                    for (int i = 0; i < GT_MAXN; ++i) {
                        if (i < gc) {
                            float v = 0.0f;
                            for (int s2 = 0; s2 < wpr; ++s2) v += red[warp + s2][i];
                            Y[(long long)ar[i] * rows + r] = v;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

#define GEMVT_ONE(NAME, T, NM)                                                                                     \
    extern "C" __global__ void NAME##_##NM(const u8* W, long long ms, int rb, int rows, int cols, const float* X,  \
                                           const signed char* xq, const float* xd, const float* xs, int x_div,    \
                                           float* Y, int n, const int* alist, const int* off, int rpc, int nexp) { \
        gemvt_impl<T, NM>(W, ms, rb, rows, cols, X, xq, xd, xs, x_div, Y, n, alist, off, rpc, nexp);             \
    }
#define GEMVT_KERNEL(NAME, T) GEMVT_ONE(NAME, T, 1) GEMVT_ONE(NAME, T, 2) GEMVT_ONE(NAME, T, 4) GEMVT_ONE(NAME, T, 8) GEMVT_ONE(NAME, T, 16)
GEMVT_KERNEL(gemvt_f32, T_F32)
GEMVT_KERNEL(gemvt_bf16, T_BF16)
GEMVT_KERNEL(gemvt_q8_0, T_Q8_0)
GEMVT_KERNEL(gemvt_q4_k, T_Q4_K)
GEMVT_KERNEL(gemvt_q5_k, T_Q5_K)
GEMVT_KERNEL(gemvt_q6_k, T_Q6_K)
GEMVT_KERNEL(gemvt_iq2_xxs, T_IQ2_XXS)
GEMVT_KERNEL(gemvt_iq2_xs, T_IQ2_XS)
GEMVT_KERNEL(gemvt_iq2_s, T_IQ2_S)
GEMVT_KERNEL(gemvt_iq3_xxs, T_IQ3_XXS)
GEMVT_KERNEL(gemvt_iq4_nl, T_IQ4_NL)
GEMVT_KERNEL(gemvt_nvfp4, T_NVFP4)
GEMVT_KERNEL(gemvt_q2_0, T_Q2_0)
GEMVT_KERNEL(gemvt_iq1_s, T_IQ1_S)
GEMVT_KERNEL(gemvt_iq4_xs, T_IQ4_XS)

// =============================================================================================
// Experts of a short block (verification of drafted tokens): like the decode kernel moe_q8s, the CTA's rows are
// first copied to shared memory with aligned 16-byte loads (coalesced reads whatever the block layout), then every
// warp takes one (row, group of NM tokens) pair. blockIdx.z walks the active experts (alist/off as in gemvt).
// =============================================================================================
template <int T, int NM>
__device__ void gemvts_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, int rows, int cols,
                            const signed char* xq, const float* xd, int x_div, float* Y, const int* alist,
                            const int* off, int rpc, int nexp) {
    extern __shared__ uint4 sm4[];
    if ((int)blockIdx.z >= off[nexp + 1]) return;
    const int e = off[nexp + 2 + blockIdx.z];
    const int base = off[e], cnt = off[e + 1] - base;
    const int r0 = blockIdx.x * rpc;
    const int nr = min(rpc, rows - r0);
    if (cnt <= 0 || nr <= 0) return;
    const u8* src = expert_w(W, mat_stride, e) + (long long)r0 * row_bytes;
    unsigned long long a0 = (unsigned long long)src & ~15ull;
    int offb = (int)((unsigned long long)src - a0);
    int nvec = (offb + nr * row_bytes + 15) >> 4;
    const uint4* g4 = (const uint4*)a0;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) sm4[i] = __ldg(&g4[i]);
    __syncthreads();
    const u8* sbase = (const u8*)sm4 + offb;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int U = units_per_row<T>(cols);
    const int ng = (cnt + NM - 1) / NM;
    for (int pr = warp; pr < nr * ng; pr += nw) {
        const int r = pr % nr, g0 = (pr / nr) * NM, gc = min(NM, cnt - g0);
        const u8* rowp = sbase + (long long)r * row_bytes;
        int xr[NM], ar[NM];
        float acc[NM];
        #pragma unroll
        for (int i = 0; i < NM; ++i) {
            int a = i < gc ? alist[base + g0 + i] : 0;
            ar[i] = a;
            xr[i] = a / x_div;
            acc[i] = 0.0f;
        }
        for (int u = lane; u < U; u += 32) {
            #pragma unroll
            for (int i = 0; i < NM; ++i)
                if (i < gc) acc[i] += unit_dot<T>(rowp, u, (const int*)(xq + (long long)xr[i] * cols), xd + (long long)xr[i] * (cols / 32));
        }
        #pragma unroll
        for (int i = 0; i < NM; ++i) {
            float v = warp_sum(acc[i]);
            if (lane == 0 && i < gc) Y[(long long)ar[i] * rows + r0 + r] = v;
        }
    }
}
#define GEMVTS_ONE(NAME, T, NM)                                                                                    \
    extern "C" __global__ void NAME##_##NM(const u8* W, long long ms, int rb, int rows, int cols,                  \
                                           const signed char* xq, const float* xd, int x_div, float* Y,            \
                                           const int* alist, const int* off, int rpc, int nexp) {                  \
        gemvts_impl<T, NM>(W, ms, rb, rows, cols, xq, xd, x_div, Y, alist, off, rpc, nexp);                     \
    }
#define GEMVTS_KERNEL(NAME, T) GEMVTS_ONE(NAME, T, 1) GEMVTS_ONE(NAME, T, 2) GEMVTS_ONE(NAME, T, 4)
GEMVTS_KERNEL(gemvts_iq2_xxs, T_IQ2_XXS)
GEMVTS_KERNEL(gemvts_iq2_xs, T_IQ2_XS)
GEMVTS_KERNEL(gemvts_iq2_s, T_IQ2_S)
GEMVTS_KERNEL(gemvts_iq3_xxs, T_IQ3_XXS)
GEMVTS_KERNEL(gemvts_nvfp4, T_NVFP4)
GEMVTS_KERNEL(gemvts_iq4_nl, T_IQ4_NL)
GEMVTS_KERNEL(gemvts_q2_0, T_Q2_0)
GEMVTS_KERNEL(gemvts_iq1_s, T_IQ1_S)
GEMVTS_KERNEL(gemvts_iq4_xs, T_IQ4_XS)
