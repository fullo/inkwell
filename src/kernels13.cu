// =============================================================================================
// Prefill GEMM on the int8 tensor cores. The activations are quantized to int8 with one scale per 32 values
// (quant_q8s); the weights are expanded to int8 with one scale per 16 values while they are copied to shared
// memory, then mma.sync m16n8k16 (s8 x s8 -> s32) multiplies them and every 16-value partial sum is scaled
// into a float accumulator. Same tiling contract as gemm_impl: Y[a][r] = W[e][r] . X[a / x_div], dense or
// grouped by expert (alist / off).
// =============================================================================================

#define QWARPS 8           // warps per CTA, 16 weight rows each
#define QBM (16 * QWARPS)  // weight rows per CTA
#define QBK 64             // columns per step (two 32-value activation blocks)
#define QSTR 80            // shared row stride in bytes (bank-conflict-free fragment loads)

// The g-th group of 8 values of a row as int8, and the scale of its 16-value half-block.
template <int T>
__device__ __forceinline__ void deqi8(const u8* __restrict__ row, int g, signed char* q, float& sc) {
    if constexpr (T == T_Q8_0) {
        const u8* b = row + (g >> 2) * 34;
        sc = h2f(ld16(b));
        const signed char* s = (const signed char*)(b + 2 + (g & 3) * 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = s[j];
    } else if constexpr (T == T_Q6_K) {
        const u8* b = row + (g >> 5) * 210;
        int e0 = (g & 31) * 8, n = e0 >> 7, ee = e0 & 127, quad = ee >> 5, l0 = ee & 31;
        const u8* ql = b + n * 64 + l0 + (quad & 1) * 32;
        const u8* qh = b + 128 + n * 32 + l0;
        sc = h2f(ld16(b + 208)) * (float)((const signed char*)(b + 192 + n * 8))[(l0 >> 4) + 2 * quad];
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = (signed char)((((ql[j] >> (4 * (quad >> 1))) & 0xf) | (((qh[j] >> (2 * quad)) & 3) << 4)) - 32);
    } else if constexpr (T == T_IQ2_XXS) {
        const u8* b = row + (g >> 5) * 66;
        int ib = (g & 31) >> 2, l = g & 3;
        u32 a0 = ld32(b + 2 + ib * 8), a1 = ld32(b + 6 + ib * 8);
        sc = h2f(ld16(b)) * (0.5f + (a1 >> 28)) * 0.25f;
        const u32* G = (const u32*)IQ2XXS_GRID;
        int gi = (a0 >> (8 * l)) & 0xff;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        u8 s = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { int v = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xff; q[j] = (signed char)((s >> j) & 1 ? -v : v); }
    } else if constexpr (T == T_IQ2_XS) {
        const u8* b = row + (g >> 5) * 74;
        int ib = (g & 31) >> 2, l = g & 3;
        u16 qq = ld16(b + 2 + 2 * (4 * ib + l));
        sc = h2f(ld16(b)) * (0.5f + ((b[66 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        const u32* G = (const u32*)IQ2XS_GRID;
        int gi = qq & 511;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        u8 s = KSIGNS_IQ2XS[qq >> 9];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { int v = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xff; q[j] = (signed char)((s >> j) & 1 ? -v : v); }
    } else if constexpr (T == T_IQ2_S) {
        const u8* b = row + (g >> 5) * 82;
        int ib = (g & 31) >> 2, l = g & 3;
        sc = h2f(ld16(b)) * (0.5f + ((b[74 + ib] >> (4 * (l >> 1))) & 0xf)) * 0.25f;
        int gi = b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300);
        const u32* G = (const u32*)IQ2S_GRID;
        u32 lo = __ldg(&G[2 * gi]), hi = __ldg(&G[2 * gi + 1]);
        u8 s = b[34 + 4 * ib + l];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { int v = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xff; q[j] = (signed char)((s >> j) & 1 ? -v : v); }
    } else if constexpr (T == T_IQ3_XXS) {
        const u8* b = row + (g >> 5) * 98;
        int ib = (g & 31) >> 2, l = g & 3;
        u32 a = ld32(b + 66 + 4 * ib);
        sc = h2f(ld16(b)) * (0.5f + (a >> 28)) * 0.5f;
        u8 s = KSIGNS_IQ2XS[(a >> (7 * l)) & 127];
        u32 g1 = __ldg(&IQ3XXS_GRID[b[2 + 8 * ib + 2 * l]]), g2 = __ldg(&IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1]]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { int v = ((j < 4 ? g1 : g2) >> (8 * (j & 3))) & 0xff; q[j] = (signed char)((s >> j) & 1 ? -v : v); }
    } else if constexpr (T == T_IQ4_NL) {
        const u8* b = row + (g >> 2) * 18;
        int e0 = (g & 3) * 8;
        sc = h2f(ld16(b));
        const u8* qs = b + 2 + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    } else if constexpr (T == T_IQ4_XS) {
        const u8* b = row + (g >> 5) * 136;
        int ib = (g & 31) >> 2, e0 = (g & 3) * 8;
        int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((ld16(b + 2) >> (2 * ib)) & 3) << 4);
        sc = h2f(ld16(b)) * (float)(ls - 32);
        const u8* qs = b + 8 + 16 * ib + (e0 & 15);
        int sh = e0 >= 16 ? 4 : 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = KVALUES_IQ4NL[(qs[j] >> sh) & 0xf];
    } else if constexpr (T == T_NVFP4) {
        const u8* b = row + (g >> 3) * 36;
        int s4 = (g & 7) >> 1, half = g & 1;
        sc = ue4m3(b[s4]);
        const u8* qq = b + 4 + s4 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = KVALUES_FP4[(qq[j] >> (4 * half)) & 0xf];
    } else if constexpr (T == T_Q2_0) {
        const u8* b = row + (g >> 3) * 18;
        sc = h2f(ld16(b));
        u32 qq = ld16(b + 2 + (g & 7) * 2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = (signed char)((int)((qq >> (2 * j)) & 3) - 1);
    }
}

template <int T, int QBN>
__device__ void gemmq_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, int rows, int cols,
                           const signed char* __restrict__ xq, const float* __restrict__ xd, int x_div,
                           float* __restrict__ Y, int N, const int* __restrict__ alist, const int* __restrict__ off,
                           int nexp) {
    // two stages: the weights and activations of step kb+1 are expanded while the tensor cores work on step kb
    __shared__ __align__(16) signed char Ws[2][QBM * QSTR];
    __shared__ __align__(16) signed char Xs[2][QBN * QSTR];
    __shared__ float Wsc[2][QBM][QBK / 16];
    __shared__ float Xsc[2][QBN][QBK / 32];
    __shared__ int arow[QBN];
    constexpr int NTH = 32 * QWARPS;
    int e = 0;
    int n0 = blockIdx.y * QBN, r0 = blockIdx.x * QBM;
    int cnt = N, base = 0;
    if (alist) {
        // grouped: blockIdx.y walks the tiles of the active experts only (off[nexp + 2 ..] lists them)
        int t = blockIdx.y, na = off[nexp + 1];
        e = -1;
        for (int i = 0; i < na; ++i) {
            int ex = off[nexp + 2 + i];
            int nt = (off[ex + 1] - off[ex] + QBN - 1) / QBN;
            if (t < nt) { e = ex; break; }
            t -= nt;
        }
        if (e < 0) return;
        base = off[e];
        cnt = off[e + 1] - base;
        n0 = t * QBN;
    }
    if (n0 >= cnt) return;
    int nn = min(QBN, cnt - n0);
    if (threadIdx.x < QBN) arow[threadIdx.x] = threadIdx.x < nn ? (alist ? alist[base + n0 + threadIdx.x] : n0 + threadIdx.x) : -1;
    const u8* Wm = W + (long long)(alist ? e : 0) * mat_stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    constexpr int NT = QBN / 8;  // n-tiles of 8 activation rows per warp
    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    __syncthreads();
    const int nkb = cols / QBK;  // callers guarantee cols % 64 == 0
    auto load = [&](int kb, int st) {
        // weights: QBM rows x 8 groups of 8; the iterations are independent, so their loads overlap
        #pragma unroll
        for (int it = 0; it < QBM * (QBK / 8) / NTH; ++it) {
            int gi = threadIdx.x + it * NTH;
            int rr = gi / (QBK / 8), gg = gi % (QBK / 8), r = r0 + rr;
            signed char q[8];
            float sc = 0.0f;
            if (r < rows) deqi8<T>(Wm + (long long)r * row_bytes, kb * (QBK / 8) + gg, q, sc);
            else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q[j] = 0;
            }
            int2 v;
            v.x = (q[0] & 0xff) | ((q[1] & 0xff) << 8) | ((q[2] & 0xff) << 16) | ((q[3] & 0xff) << 24);
            v.y = (q[4] & 0xff) | ((q[5] & 0xff) << 8) | ((q[6] & 0xff) << 16) | ((q[7] & 0xff) << 24);
            *(int2*)&Ws[st][rr * QSTR + gg * 8] = v;
            if ((gg & 1) == 0) Wsc[st][rr][gg >> 1] = sc;
        }
        // activations: QBN rows x 64 int8 (16 words per row)
        #pragma unroll
        for (int it = 0; it < (QBN * (QBK / 4) + NTH - 1) / NTH; ++it) {
            int i = threadIdx.x + it * NTH;
            if (i < QBN * (QBK / 4)) {
                int c = i / (QBK / 4), wd = i % (QBK / 4), a = arow[c];
                int v = 0;
                if (a >= 0) v = __ldg((const int*)(xq + (long long)(a / x_div) * cols + kb * QBK) + wd);
                *(int*)&Xs[st][c * QSTR + wd * 4] = v;
            }
        }
        if (threadIdx.x < QBN * (QBK / 32)) {
            int c = threadIdx.x / (QBK / 32), h = threadIdx.x % (QBK / 32), a = arow[c];
            Xsc[st][c][h] = a >= 0 ? __ldg(&xd[(long long)(a / x_div) * (cols / 32) + kb * (QBK / 32) + h]) : 0.0f;
        }
    };
    load(0, 0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < nkb) load(kb + 1, st ^ 1);
        const int wr = warp * 16;
        // types with one scale per 32 values: one k32 product per scale; the others: k16
        constexpr bool SC32 = T == T_Q8_0 || T == T_IQ2_XXS || T == T_IQ3_XXS || T == T_IQ4_NL || T == T_IQ4_XS || T == T_Q2_0;
        if constexpr (SC32) {
            #pragma unroll
            for (int k2 = 0; k2 < QBK / 32; ++k2) {
                const signed char* w0 = &Ws[st][(wr + gid) * QSTR + k2 * 32 + tig * 4];
                const signed char* w1 = &Ws[st][(wr + gid + 8) * QSTR + k2 * 32 + tig * 4];
                int a0 = *(const int*)w0, a1 = *(const int*)w1, a2 = *(const int*)(w0 + 16), a3 = *(const int*)(w1 + 16);
                float s0 = Wsc[st][wr + gid][2 * k2], s1 = Wsc[st][wr + gid + 8][2 * k2];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const signed char* xp = &Xs[st][(nt * 8 + gid) * QSTR + k2 * 32 + tig * 4];
                    int b0 = *(const int*)xp, b1 = *(const int*)(xp + 16);
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    float x0 = Xsc[st][nt * 8 + tig * 2][k2], x1 = Xsc[st][nt * 8 + tig * 2 + 1][k2];
                    acc[nt][0] = fmaf((float)c0, s0 * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c1, s0 * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c2, s1 * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c3, s1 * x1, acc[nt][3]);
                }
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < QBK / 16; ++ks) {
                int a0 = *(const int*)&Ws[st][(wr + gid) * QSTR + ks * 16 + tig * 4];
                int a1 = *(const int*)&Ws[st][(wr + gid + 8) * QSTR + ks * 16 + tig * 4];
                float s0 = Wsc[st][wr + gid][ks], s1 = Wsc[st][wr + gid + 8][ks];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int b0 = *(const int*)&Xs[st][(nt * 8 + gid) * QSTR + ks * 16 + tig * 4];
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                                 : "r"(a0), "r"(a1), "r"(b0));
                    float x0 = Xsc[st][nt * 8 + tig * 2][ks >> 1], x1 = Xsc[st][nt * 8 + tig * 2 + 1][ks >> 1];
                    acc[nt][0] = fmaf((float)c0, s0 * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c1, s0 * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c2, s1 * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c3, s1 * x1, acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int c = nt * 8 + tig * 2 + h, a = arow[c];
            if (a < 0) continue;
            int ra = r0 + warp * 16 + gid, rb = ra + 8;
            if (ra < rows) Y[(long long)a * rows + ra] = acc[nt][h];
            if (rb < rows) Y[(long long)a * rows + rb] = acc[nt][2 + h];
        }
    }
}

#define GEMMQ_ONE(NAME, T, BN) extern "C" __global__ void NAME##_##BN(const u8* W, long long ms, int rb, int rows, int cols, const signed char* xq, const float* xd, int x_div, float* Y, int N, const int* alist, const int* off, int nexp) { gemmq_impl<T, BN>(W, ms, rb, rows, cols, xq, xd, x_div, Y, N, alist, off, nexp); }
#define GEMMQ_KERNEL(NAME, T) GEMMQ_ONE(NAME, T, 32) GEMMQ_ONE(NAME, T, 64) GEMMQ_ONE(NAME, T, 128)
GEMMQ_KERNEL(gemmq_q8_0, T_Q8_0)
GEMMQ_KERNEL(gemmq_q6_k, T_Q6_K)
GEMMQ_KERNEL(gemmq_iq2_xxs, T_IQ2_XXS)
GEMMQ_KERNEL(gemmq_iq2_xs, T_IQ2_XS)
GEMMQ_KERNEL(gemmq_iq2_s, T_IQ2_S)
GEMMQ_KERNEL(gemmq_iq3_xxs, T_IQ3_XXS)
GEMMQ_KERNEL(gemmq_iq4_nl, T_IQ4_NL)
GEMMQ_KERNEL(gemmq_iq4_xs, T_IQ4_XS)
GEMMQ_KERNEL(gemmq_nvfp4, T_NVFP4)
GEMMQ_KERNEL(gemmq_q2_0, T_Q2_0)
