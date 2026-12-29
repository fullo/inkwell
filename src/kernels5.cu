// =============================================================================================
// batched prefill kernels: a chunk of T tokens through every layer visit at once
// =============================================================================================

// tokens -> normalized embeddings, one CTA per token
extern "C" __global__ void embed_b(const u8* W, int row_bytes, const int* toks, const float* norm_w, float* out,
                                   int n, float eps, int type) {
    __shared__ float red[32];
    int t = blockIdx.x;
    const u8* row = W + (long long)toks[t] * row_bytes;
    float v[8] = {0};
    int g = threadIdx.x;
    float ss = 0.0f;
    if (g < n / 8) {
        deq8_any(type, row, g, v);
        for (int j = 0; j < 8; ++j) ss += v[j] * v[j];
    }
    ss = block_sum(ss, red);
    float s = rsqrtf(ss / n + eps);
    if (g < n / 8)
        for (int j = 0; j < 8; ++j) out[(long long)t * n + g * 8 + j] = v[j] * s * norm_w[g * 8 + j];
}

// depth mix for T tokens: pool is [POOL][T][n], cur [T][n], out/outn [nq][T][n]; one CTA per token
extern "C" __global__ void mix2_b(const float* pool, int i0, int i1, int i2, int i3, int i4, int i5, int nb,
                                  const float* cur, const float* queries, int nq, float* out, int n,
                                  const float* w0, const float* w1, const float* w2, float eps, float* outn, int T) {
    __shared__ float red[MIXS * (MIXQ + 1)][32];
    __shared__ float tot[MIXS * (MIXQ + 1)];
    __shared__ float p[MIXQ][MIXS];
    __shared__ float qn[MIXQ];
    const int t = blockIdx.x;
    const int S = nb + 1;
    const long long tn = (long long)T * n;
    const float* curt = cur + (long long)t * n;
    const float* st[MIXS];
    int idx[5] = {i0, i1, i2, i3, i4};
    #pragma unroll
    for (int s = 0; s < MIXS; ++s) st[s] = (s < nb && s < 5) ? pool + idx[s] * tn + (long long)t * n : curt;
    (void)i5;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float acc[MIXS * (MIXQ + 1)];
    #pragma unroll
    for (int k = 0; k < MIXS * (MIXQ + 1); ++k) acc[k] = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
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
    for (int k = 0; k < MIXS * (MIXQ + 1); ++k) {
        float v = warp_sum(acc[k]);
        if (lane == 0) red[k][w] = v;
    }
    __syncthreads();
    for (int k = w; k < MIXS * (MIXQ + 1); k += nw) {
        float v = lane < nw ? red[k][lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) tot[k] = v;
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float xv[MIXS];
        #pragma unroll
        for (int s = 0; s < MIXS; ++s) xv[s] = s < S ? st[s][i] : 0.0f;
        #pragma unroll
        for (int q = 0; q < MIXQ; ++q) {
            if (q < nq) {
                float a = 0.0f;
                #pragma unroll
                for (int s = 0; s < MIXS; ++s) a += p[q][s] * xv[s];
                out[q * tn + (long long)t * n + i] = a;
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
    if (w < nq) {
        float v = lane < nw ? red[w][lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) qn[w] = rsqrtf(v / n + eps);
    }
    __syncthreads();
    const float* ws[3] = {w0, w1, w2};
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        for (int q = 0; q < nq; ++q) {
            long long o = q * tn + (long long)t * n + i;
            outn[o] = out[o] * qn[q] * ws[q][i];
        }
}

// loop controller for T tokens. in_j, msg_j are [T][n]; g is [j][T][rank]; grid (rank/4, njobs, T), 128 threads
extern "C" __global__ void ctl_down_b(const float* in0, const float* in1, const float* in2, const float* m0,
                                      const float* m1, const float* m2, const float* W0, const float* W1,
                                      const float* W2, float* g, int rows, int n, int T) {
    __shared__ float red[32];
    int j = blockIdx.y, t = blockIdx.z;
    const float* in = (j == 0 ? in0 : j == 1 ? in1 : in2) + (long long)t * n;
    const float* msg = (j == 0 ? m0 : j == 1 ? m1 : m2) + (long long)t * n;
    const float* W = j == 0 ? W0 : j == 1 ? W1 : W2;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { a += in[i] * in[i]; b += msg[i] * msg[i]; }
    a = block_sum(a, red);
    __syncthreads();
    b = block_sum(b, red);
    float sa = rsqrtf(a / n + 1e-6f), sb = rsqrtf(b / n + 1e-6f);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const float* wr = W + (long long)r * 2 * n;
    float acc = 0.0f;
    for (int i = lane; i < n; i += 32) acc += wr[i] * in[i] * sa + wr[n + i] * msg[i] * sb;
    acc = warp_sum(acc);
    if (lane == 0) g[((long long)j * T + t) * rows + r] = acc;
}

extern "C" __global__ void ctl_up_b(const float* in0, const float* in1, const float* in2, const float* m0,
                                    const float* m1, const float* m2, const float* G0, const float* G1, const float* G2,
                                    const float* F0, const float* F1, const float* F2, const float* g, float* o0,
                                    float* o1, float* o2, int rank, int n, int T) {
    int j = blockIdx.y, t = blockIdx.z;
    long long to = (long long)t * n;
    const float* in = (j == 0 ? in0 : j == 1 ? in1 : in2) + to;
    const float* msg = (j == 0 ? m0 : j == 1 ? m1 : m2) + to;
    const float* G = j == 0 ? G0 : j == 1 ? G1 : G2;
    const float* F = j == 0 ? F0 : j == 1 ? F1 : F2;
    float* out = (j == 0 ? o0 : j == 1 ? o1 : o2) + to;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + warp;
    if (i >= n) return;
    const float* gj = g + ((long long)j * T + t) * rank;
    float ga = 0.0f, fo = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        float gv = gj[k];
        ga += G[(long long)i * rank + k] * gv;
        fo += F[(long long)i * rank + k] * gv;
    }
    ga = warp_sum(ga);
    fo = warp_sum(fo);
    if (lane == 0) out[i] = in[i] - tanhf(fo) * in[i] + tanhf(ga) * msg[i];
}

// ---------------------------------------------------------------------------------------------
// tiled GEMM with on-the-fly dequantization: Y[a][r] = sum_k W[mat][r][k] * X[xrow(a)][k]
// CTA tile: 128 weight rows x BN activation rows, K step 32, 256 threads (8 rows x BN/16 cols each)
// dense: one matrix, a = 0..N-1. grouped (alist != 0): blockIdx.z = expert, a = alist[off[e] + i]
// ---------------------------------------------------------------------------------------------
#define GBM 128
#define GBK 32
template <int T, int BN>
__device__ void gemm_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, int rows, int cols,
                          const float* __restrict__ X, int x_div, float* __restrict__ Y, int N,
                          const int* __restrict__ alist, const int* __restrict__ off) {
    __shared__ float Ws[GBK][GBM + 4];
    __shared__ float Xs[GBK][BN + 4];
    __shared__ int arow[BN];
    int e = blockIdx.z;
    int n0 = blockIdx.y * BN, r0 = blockIdx.x * GBM;
    int cnt = N, base = 0;
    if (alist) { base = off[e]; cnt = off[e + 1] - base; }
    if (n0 >= cnt) return;
    int nn = min(BN, cnt - n0);
    if (threadIdx.x < BN) arow[threadIdx.x] = threadIdx.x < nn ? (alist ? alist[base + n0 + threadIdx.x] : n0 + threadIdx.x) : -1;
    const u8* Wm = expert_w(W, mat_stride, alist ? e : 0);
    const int tr = threadIdx.x >> 4, tc = threadIdx.x & 15;  // 16 x 16 threads
    constexpr int CN = BN / 16;
    float acc[8][CN];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < CN; ++j) acc[i][j] = 0.0f;
    __syncthreads();
    // dense with gridDim.z > 1: split-K, the partial sum of split z goes to Y + z * N * rows (no split may be empty;
    // splitk_sum adds them in order)
    const bool splitk = !alist && gridDim.z > 1;
    int kbeg = 0, kend = cols;
    if (splitk) {
        int per = ((cols / GBK + gridDim.z - 1) / gridDim.z) * GBK;
        kbeg = blockIdx.z * per;
        kend = min(cols, kbeg + per);
    }
    for (int k0 = kbeg; k0 < kend; k0 += GBK) {
        // weights: 128 rows x 32 cols = 512 groups of 8, 2 per thread
        for (int gi = threadIdx.x; gi < GBM * (GBK / 8); gi += blockDim.x) {
            int rr = gi >> 2, gg = gi & 3;
            float v[8];
            int r = r0 + rr;
            if (r < rows) deq8<T>(Wm + (long long)r * row_bytes, (k0 >> 3) + gg, v,
                                  (const u64*)(T == T_IQ2_S ? IQ2S_GRID : T == T_IQ2_XS ? IQ2XS_GRID : IQ2XXS_GRID),
                                  T == T_IQ3_S ? IQ3S_GRID : IQ3XXS_GRID, KSIGNS_IQ2XS);
            else for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) Ws[gg * 8 + j][rr] = v[j];
        }
        // activations: BN rows x 32 cols
        for (int i = threadIdx.x; i < BN * GBK; i += blockDim.x) {
            int c = i >> 5, k = i & 31;
            int a = arow[c];
            Xs[k][c] = a >= 0 ? X[(long long)(a / x_div) * cols + k0 + k] : 0.0f;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < GBK; ++k) {
            float wv[8], xv[CN];
            #pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] = Ws[k][tr * 8 + i];
            #pragma unroll
            for (int j = 0; j < CN; ++j) xv[j] = Xs[k][tc * CN + j];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < CN; ++j) acc[i][j] += wv[i] * xv[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < CN; ++j) {
        int a = arow[tc * CN + j];
        if (a < 0) continue;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = r0 + tr * 8 + i;
            if (r < rows) {
                if (splitk) Y[((long long)blockIdx.z * N + a) * rows + r] = acc[i][j];
                else Y[(long long)a * rows + r] = acc[i][j];
            }
        }
    }
}

#define GEMM_KERNEL(NAME, T, BN)                                                                                 \
    extern "C" __global__ void NAME(const u8* W, long long ms, int rb, int rows, int cols, const float* X,        \
                                    int x_div, float* Y, int N, const int* alist, const int* off) {             \
        gemm_impl<T, BN>(W, ms, rb, rows, cols, X, x_div, Y, N, alist, off);                                    \
    }
GEMM_KERNEL(gemm_f32, T_F32, 64)
GEMM_KERNEL(gemm_bf16, T_BF16, 64)
GEMM_KERNEL(gemm_q8_0, T_Q8_0, 64)
GEMM_KERNEL(gemm_q4_k, T_Q4_K, 64)
GEMM_KERNEL(gemm_q5_k, T_Q5_K, 64)
GEMM_KERNEL(gemm_q6_k, T_Q6_K, 64)
GEMM_KERNEL(gemm_iq2_xxs, T_IQ2_XXS, 32)
GEMM_KERNEL(gemm_iq2_xs, T_IQ2_XS, 32)
GEMM_KERNEL(gemm_iq2_s, T_IQ2_S, 32)
GEMM_KERNEL(gemm_iq3_xxs, T_IQ3_XXS, 32)
GEMM_KERNEL(gemm_iq4_nl, T_IQ4_NL, 32)
GEMM_KERNEL(gemm_nvfp4, T_NVFP4, 32)
GEMM_KERNEL(gemm_q2_0, T_Q2_0, 32)
GEMM_KERNEL(gemm_iq1_s, T_IQ1_S, 32)
GEMM_KERNEL(gemm_iq4_xs, T_IQ4_XS, 64)
GEMM_KERNEL(gemm_iq3_s, T_IQ3_S, 32)

// causal short convolution over a chunk: x [T][C], hist [3][C] (updated), dyn [T][n_heads*4] or null,
// out[t] = resid[t] + (x[t] + conv)/div. One thread per channel walking the chunk.
extern "C" __global__ void conv_b(const float* x, const float* w, const float* dyn, int n_heads, float* hist,
                                  const float* resid, float* out, int C, float div, int T, float* hseq,
                                  long long hstride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    const float* wc = w + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    int head = dyn ? c / (C / n_heads) : 0;
    for (int t = 0; t < T; ++t) {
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
        if (hseq) {
            // the state after every token of the chunk, for rolling back rejected drafted tokens
            float* hs = hseq + (long long)t * hstride;
            hs[c] = h0;
            hs[C + c] = h1;
            hs[2 * C + c] = h2;
        }
    }
    hist[c] = h0;
    hist[C + c] = h1;
    hist[2 * C + c] = h2;
}

// per-token post-processing of q, k, v, r (already convolved k, v) and KV cache store at pos0 + t.
// one warp per (token, head row); grid covers T * (2*nh + 2*nkv) warps
extern "C" __global__ void qkvr_post_b(float* q, const float* k, const float* v, float* r, const float* qscale,
                                       const float* rscale, int nh, int nkv, int hd, int nrel, float qk_clip,
                                       float rel_clip, float eps, int full, float log_floor, float log_alpha,
                                       const int* d_pos, u16* kcache, u16* vcache, int cache_len, int T,
                                       const KVD* kvd) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int per = 2 * nh + 2 * nkv;
    int t = gw / per, warp = gw % per;
    if (t >= T) return;
    int pos = d_pos[0] + t;
    float tau = 1.0f;
    if (full) tau = 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_floor));
    int cidx = pos % cache_len;
    int C = nkv * hd;
    if (warp < nh) {
        float* x = q + (long long)t * nh * hd + warp * hd;
        const float* sc = qscale + warp * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j] * sc[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float f = qk_clip / fmaxf(sqrtf(ss), qk_clip) * tau;
        for (int j = 0; j < 4; ++j) x[lane * 4 + j] = vals[j] * f;
    } else if (warp < nh + 2 * nkv) {
        int isv = warp >= nh + nkv;
        int h = warp - nh - (isv ? nkv : 0);
        const float* x = (isv ? v : k) + (long long)t * C + h * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float f = isv ? rsqrtf(ss / hd + eps) : qk_clip / fmaxf(sqrtf(ss), qk_clip);
        for (int j = 0; j < 4; ++j) vals[j] *= f;
        if (kvd) {
            kv_store(kvd, isv, pos, h, vals, lane);
        } else {
            u16* dst = (isv ? vcache : kcache) + (long long)cidx * C + h * hd;
            for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = f2h(vals[j]);
        }
    } else {
        int h = warp - nh - 2 * nkv;
        float* x = r + (long long)t * nh * nrel + h * nrel;
        float val = lane < nrel ? x[lane] * rscale[h * nrel + lane] : 0.0f;
        float ss = warp_sum(val * val);
        float f = rel_clip / fmaxf(sqrtf(ss), rel_clip) * tau;
        if (lane < nrel) x[lane] = val * f;
    }
}

// attention for T queries at positions pos0 + t: grid (nh, T); same math as attn_decode
extern "C" __global__ void attn_b(const float* q, const float* r, const float* sinks, const float* gate,
                                  const u16* kcache, const u16* vcache, const float* rel_bias, const int* d_pos,
                                  float* out, int nh, int nkv, int hd, int nrel, int extent, int window,
                                  int cache_len, float scale, const KVD* kvd) {
    __shared__ float tab[1024];
    __shared__ float wm[ATT_WARPS], wl[ATT_WARPS];
    __shared__ float wacc[ATT_WARPS][128];
    int h = blockIdx.x, t = blockIdx.y, kh = h / (nh / nkv);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int pos = d_pos[0] + t;
    int first = window > 0 ? max(0, pos - window + 1) : 0;
    int nd = min(pos + 1, extent);
    const float* rh = r + (long long)t * nh * nrel + h * nrel;
    for (int d = threadIdx.x; d < nd; d += blockDim.x) {
        float s = 0.0f;
        for (int i = 0; i < nrel; ++i) s += rel_bias[d * nrel + i] * rh[i];
        tab[d] = s;
    }
    __syncthreads();
    const float* qh = q + (long long)t * nh * hd + h * hd;
    float qv[4];
    for (int j = 0; j < 4; ++j) qv[j] = qh[lane * 4 + j] * scale;
    float m = -1e30f, l = 0.0f, acc[4] = {0, 0, 0, 0};
    long long kv_stride = (long long)nkv * hd;
    for (int j = first + warp; j <= pos; j += ATT_WARPS) {
        float kf[4], vf[4];
        if (kvd) {
            int last = d_pos[0] + (int)gridDim.y - 1;
            kv_load(kvd, 0, j, last, kh, lane * 4, 4, kf);
            kv_load(kvd, 1, j, last, kh, lane * 4, 4, vf);
        } else {
            long long base = (long long)(j % cache_len) * kv_stride + kh * hd + lane * 4;
            for (int u = 0; u < 4; ++u) { kf[u] = h2f(kcache[base + u]); vf[u] = h2f(vcache[base + u]); }
        }
        float s = qv[0] * kf[0] + qv[1] * kf[1] + qv[2] * kf[2] + qv[3] * kf[3];
        s = warp_sum(s);
        int d = pos - j;
        if (d < extent) s += tab[d];
        float mn = fmaxf(m, s);
        float c = __expf(m - mn), p = __expf(s - mn);
        l = l * c + p;
        for (int u = 0; u < 4; ++u) acc[u] = acc[u] * c + p * vf[u];
        m = mn;
    }
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    for (int u = 0; u < 4; ++u) wacc[warp][lane * 4 + u] = acc[u];
    __syncthreads();
    if (warp == 0) {
        float sink = sinks[(long long)t * nh + h];
        float M = sink;
        for (int w = 0; w < ATT_WARPS; ++w) M = fmaxf(M, wm[w]);
        float L = __expf(sink - M);
        float o[4] = {0, 0, 0, 0};
        for (int w = 0; w < ATT_WARPS; ++w) {
            float c = __expf(wm[w] - M);
            L += wl[w] * c;
            for (int u = 0; u < 4; ++u) o[u] += wacc[w][lane * 4 + u] * c;
        }
        for (int u = 0; u < 4; ++u) {
            long long i = (long long)t * nh * hd + h * hd + lane * 4 + u;
            out[i] = o[u] / L * sigm(gate[i]);
        }
    }
}

// router top-k per token: logits [T][n_exp] -> ids [T][k], weights [T][k]; one warp per token
extern "C" __global__ void moe_route_b(const float* logits, const float* bias, int* ids, float* weights, int n_exp,
                                       int k, float wscale) {
    int t = blockIdx.x, lane = threadIdx.x;
    logits += (long long)t * n_exp;
    ids += t * k;
    weights += t * k;
    float p[4], sel[4];
    for (int j = 0; j < 4; ++j) {
        int e = lane + 32 * j;
        p[j] = e < n_exp ? sigm(logits[e]) : 0.0f;
        sel[j] = e < n_exp ? p[j] + bias[e] : -1e30f;
    }
    float sum = 0.0f, cp[16];
    int ce[16];
    for (int s = 0; s < k; ++s) {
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
        ce[s] = be;
        cp[s] = pe;
        sum += pe;
    }
    if (lane == 0)
        for (int s = 0; s < k; ++s) { ids[s] = ce[s]; weights[s] = cp[s] / (sum + 1e-20f) * wscale; }
}

// group the T*k assignments by expert: off [n_exp+1], alist (assignment ids a = t*k + slot) sorted by expert
extern "C" __global__ void moe_sort(const int* ids, int na, int n_exp, int* off, int* alist) {
    __shared__ int cnt[256], pos[256];
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int a = threadIdx.x; a < na; a += blockDim.x) atomicAdd(&cnt[ids[a]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0;
        int na2 = 0;
        for (int e = 0; e < n_exp; ++e) {
            off[e] = s;
            pos[e] = s;
            s += cnt[e];
            if (cnt[e] > 0) off[n_exp + 2 + na2++] = e;  // active experts after the offsets
        }
        off[n_exp] = s;
        off[n_exp + 1] = na2;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < na; a += blockDim.x) {
        int p = atomicAdd(&pos[ids[a]], 1);
        alist[p] = a;
    }
}

// h[a][i] = situ(gu[a][i]*s, gu[a][nff+i]*s) with s = gate_up scale of the expert of assignment a
extern "C" __global__ void situ_b(const float* gu, const float* scale, const int* ids, float* h, int nff, float beta,
                                  float lb) {
    int a = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nff) return;
    float s = scale ? scale[ids[a]] : 1.0f;
    float g = gu[(long long)a * 2 * nff + i] * s, u = gu[(long long)a * 2 * nff + nff + i] * s;
    h[(long long)a * nff + i] = beta * tanhf(g / beta) * sigm(g) * lb * tanhf(u / lb);
}

// moe[t][c] = sum_s w[t][s] * dscale[ids] * y[t*k+s][c]
extern "C" __global__ void moe_combine_b(const float* y, const float* w, const float* scale, const int* ids, int k,
                                         float* out, int n, int T) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        int a = t * k + s;
        acc += w[a] * (scale ? scale[ids[a]] : 1.0f) * y[(long long)a * n + i];
    }
    out[(long long)t * n + i] = acc;
}

extern "C" __global__ void pos_add(int* d_pos, int n) { d_pos[0] += n; }

// loop controller via GEMMs: cat[t] = [rms(in[t]), rms(msg[t])] ([T][2n]); one CTA per token
extern "C" __global__ void ctl_cat_b(const float* in, const float* msg, float* cat, int n) {
    __shared__ float red[32];
    int t = blockIdx.x;
    for (int k = 0; k < 2; ++k) {
        const float* x = (k ? msg : in) + (long long)t * n;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss, red);
        float s = rsqrtf(ss / n + 1e-6f);
        for (int i = threadIdx.x; i < n; i += blockDim.x) cat[(long long)t * 2 * n + k * n + i] = x[i] * s;
        __syncthreads();
    }
}

// out = in - tanh(fo)*in + tanh(ga)*msg, all [T][n]
extern "C" __global__ void ctl_combine_b(const float* in, const float* msg, const float* ga, const float* fo,
                                         float* out, long long total) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < total) out[i] = in[i] - tanhf(fo[i]) * in[i] + tanhf(ga[i]) * msg[i];
}
