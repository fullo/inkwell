// =============================================================================================
// Prefill GEMM for the grouped experts, v0.6: 64 weight rows x 64 assigned tokens per CTA, 128 threads (2x2 warps of
// 32x32), K staged 128 at a time, every thread expanding whole 32-value groups. Compared with gemmq (128 rows x 32
// tokens, groups of 8 per thread), each expanded weight serves twice the tokens and the per-group work (block header,
// scale, signs) is done once per 32 values instead of four times. The tile shape and the "decode a group of 32 in
// commit" scheme follow InklingEngine's moe_gemm (crates/inkling-cuda/kernels/prefill_ops.cu, MIT); the data and the
// arithmetic are Inkwell's own: int8 activations with one scale per 32, int32 products per 32 (or per 16 for formats
// with a scale per 16) scaled into f32 in ascending K order, so the result is the same as gemmq's.
// Y[a][r] = W[e][r] . X[alist[a] / x_div], grouped by expert through off[] (as gemmq).
// =============================================================================================

#define G2_BM 64   // weight rows per CTA
// assigned tokens per CTA: the template parameter G2_BN (64, or 128 for experts with many tokens)
#define G2_KC 128  // K per step
#ifndef G2_MINB
#define G2_MINB 4  // CTAs per SM the register budget must allow (3 without the cap: 138-168 registers)
#endif
#define G2_RS 144  // shared row stride in bytes

// 32 consecutive values (group g32 of a row) as 32 int8 in q[0..7], with the scale of each 16-value half
template <int T>
__device__ __forceinline__ void deq32(const u8* __restrict__ row, int g32, int* q, float& s0, float& s1) {
    if constexpr (T == T_IQ3_XXS) {
        const u8* b = row + (g32 >> 3) * 98;
        const int ib = g32 & 7;
        const u32 a = ldu16(b + 66 + 4 * ib) | (ldu16(b + 68 + 4 * ib) << 16);
        s0 = s1 = h2f((u16)ldu16(b)) * (0.5f + (a >> 28)) * 0.5f;
        const u8* qs = b + 2 + 8 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 gi = ldu16(qs + 2 * l);
            const u64 m = __ldg(&KSIGNS64[(a >> (7 * l)) & 127]);
            q[2 * l] = (int)sgn4(__ldg(&IQ3XXS_GRID[gi & 0xff]), (u32)m);
            q[2 * l + 1] = (int)sgn4(__ldg(&IQ3XXS_GRID[gi >> 8]), (u32)(m >> 32));
        }
    } else {
        // generic: four groups of 8 through deqi8p; the scale of a 16-value half is that of its first group
        float sc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int2 v;
            deqi8p<T>(row, g32 * 4 + k, v, sc[k]);
            q[2 * k] = v.x;
            q[2 * k + 1] = v.y;
        }
        s0 = sc[0];
        s1 = sc[2];
    }
}

template <int T, int G2_BN>
__device__ void gemmq2_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, int rows, int cols,
                            const signed char* __restrict__ xq, const float* __restrict__ xd, int x_div,
                            float* __restrict__ Y, int N, const int* __restrict__ alist, const int* __restrict__ off,
                            int nexp) {
    constexpr bool SC32 = T == T_Q8_0 || T == T_IQ2_XXS || T == T_IQ3_XXS || T == T_IQ4_NL || T == T_IQ4_XS || T == T_Q2_0;
    __shared__ __align__(16) signed char Xs[G2_BN * G2_RS];
    __shared__ __align__(16) signed char Ws[G2_BM * G2_RS];
    __shared__ float Xsc[G2_BN][G2_KC / 32];
    __shared__ float Wsc[G2_BM][G2_KC / 16];
    __shared__ int arow[G2_BN];
    int e = 0;
    int n0 = blockIdx.y * G2_BN, r0 = blockIdx.x * G2_BM;
    int cnt = N, base = 0;
    if (alist) {
        int t = blockIdx.y, na = off[nexp + 1];
        e = -1;
        for (int i = 0; i < na; ++i) {
            int ex = off[nexp + 2 + i];
            int nt = (off[ex + 1] - off[ex] + G2_BN - 1) / G2_BN;
            if (t < nt) { e = ex; break; }
            t -= nt;
        }
        if (e < 0) return;
        base = off[e];
        cnt = off[e + 1] - base;
        n0 = t * G2_BN;
    }
    if (n0 >= cnt) return;
    const int nn = min(G2_BN, cnt - n0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;  // warp tile: rows wm*32.., tokens wn*(G2_BN/2)..
    constexpr int NJ = G2_BN / 16;            // 8-token MMA tiles per warp
    for (int i = tid; i < G2_BN; i += 128) arow[i] = i < nn ? (alist ? alist[base + n0 + i] : n0 + i) : -1;
    const u8* Wm = expert_w(W, mat_stride, alist ? e : 0);
    float acc[2][NJ][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;
    __syncthreads();
    const int nkb = cols / G2_KC;  // callers guarantee cols % 128 == 0
    // activations of the next step, fetched into registers while the current one multiplies
    uint4 rx[G2_BN / 16];
    float rxd[G2_BN / 32];
    auto fetch = [&](int kb) {
#pragma unroll
        for (int i = 0; i < G2_BN / 16; ++i) {
            const int idx = tid + 128 * i, c = idx >> 3, w16 = idx & 7, a = arow[c];
            rx[i] = a >= 0 ? __ldg((const uint4*)(xq + (long long)(a / x_div) * cols + kb * G2_KC) + w16) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < G2_BN / 32; ++i) {
            const int idx = tid + 128 * i, c = idx >> 2, h = idx & 3, a = arow[c];
            rxd[i] = a >= 0 ? __ldg(&xd[(long long)(a / x_div) * (cols / 32) + kb * (G2_KC / 32) + h]) : 0.0f;
        }
    };
    auto commit = [&](int kb) {
#pragma unroll
        for (int i = 0; i < G2_BN / 16; ++i) {
            const int idx = tid + 128 * i, c = idx >> 3, w16 = idx & 7;
            *(uint4*)&Xs[c * G2_RS + w16 * 16] = rx[i];
        }
#pragma unroll
        for (int i = 0; i < G2_BN / 32; ++i) {
            const int idx = tid + 128 * i, c = idx >> 2, h = idx & 3;
            Xsc[c][h] = rxd[i];
        }
        // weights: 64 rows x 4 groups of 32, two groups per thread
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 128 * i, rr = idx >> 2, g = idx & 3, r = r0 + rr;
            int q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float s0 = 0.0f, s1 = 0.0f;
            if (r < rows) deq32<T>(Wm + (long long)r * row_bytes, kb * (G2_KC / 32) + g, q, s0, s1);
            int4* dst = (int4*)&Ws[rr * G2_RS + g * 32];
            dst[0] = make_int4(q[0], q[1], q[2], q[3]);
            dst[1] = make_int4(q[4], q[5], q[6], q[7]);
            Wsc[rr][2 * g] = s0;
            Wsc[rr][2 * g + 1] = s1;
        }
    };
    fetch(0);
    for (int kb = 0; kb < nkb; ++kb) {
        commit(kb);
        __syncthreads();
        if (kb + 1 < nkb) fetch(kb + 1);
#pragma unroll
        for (int k2 = 0; k2 < G2_KC / 32; ++k2) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ra = wm * 32 + mi * 16 + gid, rb = ra + 8;
                const signed char* w0 = &Ws[ra * G2_RS + k2 * 32 + tig * 4];
                const signed char* w1 = &Ws[rb * G2_RS + k2 * 32 + tig * 4];
                const int a0 = *(const int*)w0, a1 = *(const int*)w1, a2 = *(const int*)(w0 + 16), a3 = *(const int*)(w1 + 16);
                const float sa0 = Wsc[ra][2 * k2], sb0 = Wsc[rb][2 * k2], sa1 = Wsc[ra][2 * k2 + 1], sb1 = Wsc[rb][2 * k2 + 1];
#pragma unroll
                for (int nj = 0; nj < NJ; ++nj) {
                    const int cc = wn * (G2_BN / 2) + nj * 8;
                    if (G2_BN > 64 && cc >= nn) break;  // no tokens left in this warp's columns (warp-uniform)
                    const signed char* xp = &Xs[(cc + gid) * G2_RS + k2 * 32 + tig * 4];
                    const int b0 = *(const int*)xp, b1 = *(const int*)(xp + 16);
                    const float x0 = Xsc[cc + tig * 2][k2], x1 = Xsc[cc + tig * 2 + 1][k2];
                    if constexpr (SC32) {
                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        acc[mi][nj][0] = fmaf((float)c0, sa0 * x0, acc[mi][nj][0]);
                        acc[mi][nj][1] = fmaf((float)c1, sa0 * x1, acc[mi][nj][1]);
                        acc[mi][nj][2] = fmaf((float)c2, sb0 * x0, acc[mi][nj][2]);
                        acc[mi][nj][3] = fmaf((float)c3, sb0 * x1, acc[mi][nj][3]);
                    } else {
                        // a scale per 16: two k16 products, first and second half of the group
                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(b0));
                        acc[mi][nj][0] = fmaf((float)c0, sa0 * x0, acc[mi][nj][0]);
                        acc[mi][nj][1] = fmaf((float)c1, sa0 * x1, acc[mi][nj][1]);
                        acc[mi][nj][2] = fmaf((float)c2, sb0 * x0, acc[mi][nj][2]);
                        acc[mi][nj][3] = fmaf((float)c3, sb0 * x1, acc[mi][nj][3]);
                        c0 = c1 = c2 = c3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a2), "r"(a3), "r"(b1));
                        acc[mi][nj][0] = fmaf((float)c0, sa1 * x0, acc[mi][nj][0]);
                        acc[mi][nj][1] = fmaf((float)c1, sa1 * x1, acc[mi][nj][1]);
                        acc[mi][nj][2] = fmaf((float)c2, sb1 * x0, acc[mi][nj][2]);
                        acc[mi][nj][3] = fmaf((float)c3, sb1 * x1, acc[mi][nj][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c = wn * (G2_BN / 2) + nj * 8 + tig * 2 + h, a = arow[c];
                if (a < 0) continue;
                const int ra = r0 + wm * 32 + mi * 16 + gid, rb = ra + 8;
                if (ra < rows) Y[(long long)a * rows + ra] = acc[mi][nj][h];
                if (rb < rows) Y[(long long)a * rows + rb] = acc[mi][nj][2 + h];
            }
}

#define GEMMQ2_KERNEL(NAME, T) \
    extern "C" __global__ void __launch_bounds__(128, G2_MINB) NAME(const u8* W, long long ms, int rb, int rows, int cols, const signed char* xq, const float* xd, int x_div, float* Y, int N, const int* alist, const int* off, int nexp) { gemmq2_impl<T, 64>(W, ms, rb, rows, cols, xq, xd, x_div, Y, N, alist, off, nexp); } \
    extern "C" __global__ void __launch_bounds__(128) NAME##_n128(const u8* W, long long ms, int rb, int rows, int cols, const signed char* xq, const float* xd, int x_div, float* Y, int N, const int* alist, const int* off, int nexp) { gemmq2_impl<T, 128>(W, ms, rb, rows, cols, xq, xd, x_div, Y, N, alist, off, nexp); }
GEMMQ2_KERNEL(gemmq2_iq3_xxs, T_IQ3_XXS)
GEMMQ2_KERNEL(gemmq2_iq2_xxs, T_IQ2_XXS)
GEMMQ2_KERNEL(gemmq2_iq2_xs, T_IQ2_XS)
GEMMQ2_KERNEL(gemmq2_iq2_s, T_IQ2_S)
GEMMQ2_KERNEL(gemmq2_nvfp4, T_NVFP4)
GEMMQ2_KERNEL(gemmq2_q8_0, T_Q8_0)

// Causal short convolution over a chunk, parallel in time: the same output as conv_b (x[t-3..t-1] come from x or,
// for the first tokens, from hist), but each thread computes CB_T consecutive tokens of one channel instead of one
// thread walking the whole chunk, so a 2048-token chunk uses (C/128) x (T/16) blocks instead of C/128. hist is
// updated by conv_b_hist afterwards. Not used when the per-token states (hseq) are needed.
#define CB_T 16
extern "C" __global__ void conv_b2(const float* x, const float* w, const float* dyn, int n_heads, const float* hist,
                                   const float* resid, float* out, int C, float div, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t0 = blockIdx.y * CB_T;
    if (t0 >= T) return;
    const float* wc = w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    int head = dyn ? c / (C / n_heads) : 0;
    auto xin = [&](int t) -> float { return t >= 0 ? x[(long long)t * C + c] : hist[(3 + t) * C + c]; };
    float h0 = xin(t0 - 3), h1 = xin(t0 - 2), h2 = xin(t0 - 1);
    const int t1 = min(T, t0 + CB_T);
    for (int t = t0; t < t1; ++t) {
        float x3 = x[(long long)t * C + c];
        float s = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
        if (dyn) {
            const float* tp = dyn + (long long)t * n_heads * 4 + head * 4;
            s += x3 * tp[0] + h2 * tp[1] + h1 * tp[2] + h0 * tp[3];
        }
        out[(long long)t * C + c] = (resid ? resid[(long long)t * C + c] : 0.0f) + (x3 + s) / div;
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }
}
// hist <- the last three inputs of the chunk (after conv_b2 has read it)
extern "C" __global__ void conv_b_hist(const float* x, float* hist, int C, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int t = T - 3 + k;
        h[k] = t >= 0 ? x[(long long)t * C + c] : hist[(3 + t) * C + c];
    }
    hist[c] = h[0];
    hist[C + c] = h[1];
    hist[2 * C + c] = h[2];
}

// Dense f32 GEMM for the small f32 matrices of the prefill (loop controller 64x4608 and 2304x64, router 128x2304):
// Y[t][r] = W[r] . X[t / x_div]. 64 rows x 64 tokens per CTA (gemm_f32 uses 128 rows, half of them empty for the
// 64-row matrices), 4x4 outputs per thread, float4 loads with the next K step fetched into registers while the current
// one multiplies. Each (split of the) sum runs over k in ascending order as in gemm_impl: without split-K the result is
// the same as gemm_f32's. gridDim.z > 1: split-K, the partial sum of split z goes to Y + z * N * rows (no split may be
// empty), splitk_sum adds them in order: the same bits at every run. cols % 32 == 0.
extern "C" __global__ void __launch_bounds__(256) gemm_f32b(const float* __restrict__ W, int rows, int cols,
                                                            const float* __restrict__ X, int x_div, float* __restrict__ Y, int N) {
    __shared__ __align__(16) float Ws[32][64 + 4];
    __shared__ __align__(16) float Xs[32][64 + 4];
    const int r0 = blockIdx.x * 64, n0 = blockIdx.y * 64, tid = threadIdx.x;
    const int tr = tid >> 4, tc = tid & 15;
    const bool splitk = gridDim.z > 1;
    int kbeg = 0, kend = cols;
    if (splitk) {
        int per = ((cols / 32 + gridDim.z - 1) / gridDim.z) * 32;
        kbeg = blockIdx.z * per;
        kend = min(cols, kbeg + per);
    }
    if (kbeg >= kend) return;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    float4 rw[2], rx[2];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 256 * i, rr = idx >> 3, k4 = idx & 7;
            const int r = r0 + rr, t = n0 + rr;
            rw[i] = r < rows ? __ldg((const float4*)(W + (long long)r * cols + k0) + k4) : make_float4(0, 0, 0, 0);
            rx[i] = t < N ? __ldg((const float4*)(X + (long long)(t / x_div) * cols + k0) + k4) : make_float4(0, 0, 0, 0);
        }
    };
    fetch(kbeg);
    for (int k0 = kbeg; k0 < kend; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 256 * i, rr = idx >> 3, k4 = (idx & 7) * 4;
            Ws[k4][rr] = rw[i].x; Ws[k4 + 1][rr] = rw[i].y; Ws[k4 + 2][rr] = rw[i].z; Ws[k4 + 3][rr] = rw[i].w;
            Xs[k4][rr] = rx[i].x; Xs[k4 + 1][rr] = rx[i].y; Xs[k4 + 2][rr] = rx[i].z; Xs[k4 + 3][rr] = rx[i].w;
        }
        __syncthreads();
        if (k0 + 32 < kend) fetch(k0 + 32);
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 wv = *(const float4*)&Ws[k][tr * 4];
            const float4 xv = *(const float4*)&Xs[k][tc * 4];
            const float w4[4] = {wv.x, wv.y, wv.z, wv.w}, x4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += w4[i] * x4[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = n0 + tc * 4 + j;
        if (t >= N) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + tr * 4 + i;
            if (r < rows) {
                if (splitk) Y[((long long)blockIdx.z * N + t) * rows + r] = acc[i][j];
                else Y[(long long)t * rows + r] = acc[i][j];
            }
        }
    }
}

// Loop controller, down projection, as ctl_down (g[j][r] = W_j[r] . [rms(in_j), rms(msg_j)]) but one CTA of 256
// threads per output row with float4 loads: ctl_down's one warp per row left 192 warps for 3.5 MB of weights.
// grid (rows, njobs). n % 4 == 0.
extern "C" __global__ void __launch_bounds__(256) ctl_down2(const float* in0, const float* in1, const float* in2,
                                                            const float* m0, const float* m1, const float* m2,
                                                            const float* W0, const float* W1, const float* W2, float* g,
                                                            int rows, int n) {
    __shared__ float red[32];
    const int j = blockIdx.y, r = blockIdx.x;
    const float4* in = (const float4*)(j == 0 ? in0 : j == 1 ? in1 : in2);
    const float4* msg = (const float4*)(j == 0 ? m0 : j == 1 ? m1 : m2);
    const float* W = j == 0 ? W0 : j == 1 ? W1 : W2;
    const float4* w0 = (const float4*)(W + (long long)r * 2 * n);
    const float4* w1 = (const float4*)(W + (long long)r * 2 * n + n);
    const int n4 = n >> 2;
    float a = 0.0f, b = 0.0f, pa = 0.0f, pb = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 x = in[i], m = msg[i], u = __ldg(&w0[i]), v = __ldg(&w1[i]);
        a += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        b += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        pa += u.x * x.x + u.y * x.y + u.z * x.z + u.w * x.w;
        pb += v.x * m.x + v.y * m.y + v.z * m.z + v.w * m.w;
    }
    a = block_sum(a, red);
    b = block_sum(b, red);
    pa = block_sum(pa, red);
    pb = block_sum(pb, red);
    if (threadIdx.x == 0) g[j * rows + r] = pa * rsqrtf(a / n + 1e-6f) + pb * rsqrtf(b / n + 1e-6f);
}

// Grid-wide barrier for a small grid whose CTAs are all resident (bar[0] = arrivals, bar[1] = generation). The last
// CTA to arrive resets the count and bumps the generation; reusable across launches and graph replays.
__device__ __forceinline__ void mix_grid_bar(unsigned* bar) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1u) == gridDim.x - 1) {
            bar[0] = 0;
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            while (*gen == g) {}
        }
        __threadfence();
    }
    __syncthreads();
}

// mix2 (attention over the depth, optional RMS norm with a weight per query, optional short convolution that
// writes cur first) spread over gridDim.x CTAs of 256 threads instead of one CTA of 1024: each CTA owns a slice of
// the n elements, partial sums meet through `part` and a grid barrier. Same formulas as mix2; the sums over the
// slices are added in CTA order, so the result is deterministic (not bit-identical to mix2, whose order differs).
extern "C" __global__ void __launch_bounds__(256) mix3(const float* pool, int i0, int i1, int i2, int i3, int i4, int i5, int nb,
                                                       const float* cur, const float* queries, int nq, float* out, int n,
                                                       const float* w0, const float* w1, const float* w2, float eps, float* outn,
                                                       const float* cv_x, const float* cv_w, float* cv_hist,
                                                       const float* cv_resid, float cv_div, float* part, unsigned* bar) {
    constexpr int NK = MIXS * (MIXQ + 1);
    __shared__ float red[NK][8];
    __shared__ float tot[NK];
    __shared__ float p[MIXQ][MIXS];
    __shared__ float qn[MIXQ];
    (void)i5;
    const int S = nb + 1;
    const float* st[MIXS];
    st[0] = nb > 0 ? pool + (long long)i0 * n : cur;
    st[1] = nb > 1 ? pool + (long long)i1 * n : cur;
    st[2] = nb > 2 ? pool + (long long)i2 * n : cur;
    st[3] = nb > 3 ? pool + (long long)i3 * n : cur;
    st[4] = nb > 4 ? pool + (long long)i4 * n : cur;
    st[5] = cur;
    if (nb < MIXS) st[nb] = cur;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = min(n, lo + per);
    if (cv_x) {
        for (int c = lo + threadIdx.x; c < hi; c += blockDim.x) {
            float x0 = cv_hist[c], x1 = cv_hist[n + c], x2 = cv_hist[2 * n + c], x3 = cv_x[c];
            const float* wc = cv_w + c * 4;
            float s = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
            float r = (x3 + s) / cv_div;
            cv_hist[c] = x1;
            cv_hist[n + c] = x2;
            cv_hist[2 * n + c] = x3;
            ((float*)cur)[c] = (cv_resid ? cv_resid[c] : 0.0f) + r;
        }
    }
    float acc[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) acc[k] = 0.0f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float qv[MIXQ];
#pragma unroll
        for (int q = 0; q < MIXQ; ++q) qv[q] = q < nq ? queries[q * n + i] : 0.0f;
#pragma unroll
        for (int s = 0; s < MIXS; ++s) {
            if (s < S) {
                float x = st[s][i];
                acc[s] += x * x;
#pragma unroll
                for (int q = 0; q < MIXQ; ++q) acc[MIXS * (q + 1) + s] += x * qv[q];
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) {
        float v = warp_sum(acc[k]);
        if (lane == 0) red[k][w] = v;
    }
    __syncthreads();
    if (threadIdx.x < NK) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) v += red[threadIdx.x][j];
        part[blockIdx.x * NK + threadIdx.x] = v;
    }
    mix_grid_bar(bar);
    if (threadIdx.x < NK) {
        float v = 0.0f;
        for (int b = 0; b < gridDim.x; ++b) v += __ldcg(&part[b * NK + threadIdx.x]);
        tot[threadIdx.x] = v;
    }
    __syncthreads();
    if (threadIdx.x < nq) {
        int q = threadIdx.x;
        float scale = rsqrtf((float)n), m = -1e30f, sc[MIXS];
        for (int s = 0; s < S; ++s) {
            sc[s] = tot[MIXS * (q + 1) + s] * rsqrtf(tot[s] / n + 1e-6f) * scale;
            m = fmaxf(m, sc[s]);
        }
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { sc[s] = __expf(sc[s] - m); z += sc[s]; }
        for (int s = 0; s < MIXS; ++s) p[q][s] = s < S ? sc[s] / z * rsqrtf(tot[s] / n + 1e-6f) : 0.0f;
    }
    __syncthreads();
    float ss[MIXQ] = {0, 0, 0, 0};
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float xv[MIXS];
#pragma unroll
        for (int s = 0; s < MIXS; ++s) xv[s] = s < S ? st[s][i] : 0.0f;
#pragma unroll
        for (int q = 0; q < MIXQ; ++q) {
            if (q < nq) {
                float a = 0.0f;
#pragma unroll
                for (int s = 0; s < MIXS; ++s) a += p[q][s] * xv[s];
                out[q * n + i] = a;
                ss[q] += a * a;
            }
        }
    }
    if (!outn) return;
#pragma unroll
    for (int q = 0; q < MIXQ; ++q) {
        float v = warp_sum(ss[q]);
        if (lane == 0) red[q][w] = v;
    }
    __syncthreads();
    float* part2 = part + gridDim.x * NK;
    if (threadIdx.x < nq) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) v += red[threadIdx.x][j];
        part2[blockIdx.x * MIXQ + threadIdx.x] = v;
    }
    mix_grid_bar(bar);
    if (threadIdx.x < nq) {
        float v = 0.0f;
        for (int b = 0; b < gridDim.x; ++b) v += __ldcg(&part2[b * MIXQ + threadIdx.x]);
        qn[threadIdx.x] = rsqrtf(v / n + eps);
    }
    __syncthreads();
    const float* ws[3] = {w0, w1, w2};
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
        for (int q = 0; q < nq; ++q) outn[q * n + i] = out[q * n + i] * qn[q] * ws[q][i];
}

// Split-K partials of gemm_f32b / gemm_impl added in the order of the splits: Y[i] = P[0][i] + P[1][i] + ... (no
// atomics, so the prompt reading gives the same bits at every run).
extern "C" __global__ void splitk_sum(const float* __restrict__ P, float* __restrict__ Y, int s, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        float v = P[i];
        for (int z = 1; z < s; ++z) v += P[(long long)z * n + i];
        Y[i] = v;
    }
}
