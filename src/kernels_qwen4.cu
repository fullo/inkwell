// Qwen4 (GGUF arch qwen4exp) decode kernels, compiled after kernels.cu (they use its dequantizers deq8/deq8_any,
// gemv_* and the helpers sigm, warp_sum, block_sum, h2f, f2h). One token per launch; every kernel mirrors one step
// of the CPU reference in src/qwen4.rs, whose names are given in the comments.

#define Q4_DS 128  // gated delta net: state size per head (ssm.state_size)
#define Q4_HD 256  // full attention: head size (attention.key_length)

__device__ __forceinline__ float q4_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// quantized KV cache of the full-attention layers (INKWELL_KV q8, q4, mix[:N]): an 8-bit ring of the latest r8
// positions and/or a 4-bit store of every position, groups of 32 values (one warp) with an f16 scale. A row is
// read from the ring when the ring still holds that position (tag), else from the 4-bit store; a snapshot that goes
// back in time therefore never reads a row of a later position.
struct Q4KV {
    u64 q8[2], s8[2];  // [K, V]: int8 [r8][nkv][256], f16 scales [r8][nkv][8]
    u64 q4[2], s4[2];  // [K, V]: packed int4 [c4][nkv][128], f16 scales [c4][nkv][8]
    u64 tag;           // int [r8]: the position each ring row holds
    int r8, c4, nkv, pad;
};

// store value t of row (pos, head h) of K (isv 0) or V (isv 1); every thread of the warp calls it
__device__ __forceinline__ void q4kv_store(const Q4KV* d, int isv, int pos, int h, float v, int t) {
    float am = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    int g = t >> 5, lane = t & 31;
    if (d->r8 > 0) {
        long long row = (long long)(pos % d->r8) * d->nkv + h;
        float sc = am / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        ((signed char*)d->q8[isv])[row * Q4_HD + t] = (signed char)__float2int_rn(v * inv);
        if (lane == 0) ((u16*)d->s8[isv])[row * 8 + g] = f2h(sc);
    }
    if (d->c4 > 0) {
        long long row = (long long)pos * d->nkv + h;
        float sc = am / 7.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        int q = min(7, max(-7, __float2int_rn(v * inv))) + 8;
        int qn = __shfl_down_sync(0xffffffffu, q, 1);
        if ((t & 1) == 0) ((u8*)d->q4[isv])[row * (Q4_HD / 2) + (t >> 1)] = (u8)(q | (qn << 4));
        if (lane == 0) ((u16*)d->s4[isv])[row * 8 + g] = f2h(sc);
    }
}

// the 8 values [e, e + 8) of row (j, head h)
__device__ __forceinline__ void q4kv_load8(const Q4KV* d, int isv, int j, int h, int e, float* out) {
    if (d->r8 > 0 && ((const int*)d->tag)[j % d->r8] == j) {
        long long row = (long long)(j % d->r8) * d->nkv + h;
        float sc = h2f(((const u16*)d->s8[isv])[row * 8 + (e >> 5)]);
        const signed char* q = (const signed char*)d->q8[isv] + row * Q4_HD + e;
        for (int i = 0; i < 8; i++) out[i] = q[i] * sc;
    } else {
        long long row = (long long)j * d->nkv + h;
        float sc = h2f(((const u16*)d->s4[isv])[row * 8 + (e >> 5)]);
        const u8* q = (const u8*)d->q4[isv] + row * (Q4_HD / 2) + (e >> 1);
        for (int i = 0; i < 4; i++) {
            u8 b = q[i];
            out[2 * i] = ((int)(b & 0xf) - 8) * sc;
            out[2 * i + 1] = ((int)(b >> 4) - 8) * sc;
        }
    }
}

// token embedding: the row of `tok` copied into every one of the hc streams (forward: res = hc copies of emb)
// p: the step's parameters in device memory, [pos, token] (written before each step, so that the graph is fixed)
extern "C" __global__ void q4_embed(const u8* W, int row_bytes, int type, const int* p, float* res, int d, int hc) {
    const u8* row = W + (long long)p[1] * row_bytes;
    for (int g = threadIdx.x; g < d / 8; g += blockDim.x) {
        float v[8];
        deq8_any(type, row, g, v);
        for (int s = 0; s < hc; s++)
            for (int j = 0; j < 8; j++) res[s * d + g * 8 + j] = v[j];
    }
}

// grouped_norm: rms norm over each block of n (one CTA per block), times w (the full length; w = 0: no weight)
extern "C" __global__ void q4_gnorm(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float red[32];
    const float* xb = x + (long long)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xb[i] * xb[i];
    ss = block_sum(ss, red);
    float s = rsqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        long long k = (long long)blockIdx.x * n + i;
        y[k] = xb[i] * s * (w ? w[k] : 1.0f);
    }
}

// hc_mix, after lo = down_inject . xn: lo /= hc, then silu on the first n_lo values (the rest are the inject weights)
extern "C" __global__ void q4_hc_lo(float* lo, int n_lo, int n, float inv_hc) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = lo[i] * inv_hc;
        lo[i] = i < n_lo ? q4_silu(v) : v;
    }
}

// hc_mix: mixed = mean over the streams of xn_s * sigmoid(gate_s)
extern "C" __global__ void q4_hc_mixed(const float* xn, const float* gate, float* out, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) acc += xn[s * d + i] * q4_sigm(gate[s * d + i]);
    out[i] = acc / (float)hc;
}

// hc_mix before the up projection, in one launch (decode): the grouped rms norm of res, the down/inject projection
// (Q8_0 rows), /hc and silu. lo[r] = silu(sum_s scale_s * sum_{i in s} W[r][i] res[i] nw[i] / hc), the same sum as
// gnorm + gemv + hc_lo in another order. CTAs below nrc: Q4_HC_R rows each, a partial dot per stream; the hc CTAs
// after them: the sum of squares of one stream; the last CTA to finish (done counter, reset by it) combines them.
// buf: [part n*hc | ss hc | scale hc]; scale is kept for q4_hc_mixed_n.
#define Q4_HC_R 4
#define Q4_HC_S 8
extern "C" __global__ void q4_hc_down(const float* res, const float* nw, const u8* W, int rb, float* buf, unsigned* done,
                                      float* lo, int d, int hc, int n, int n_lo, float inv_hc, float eps) {
    __shared__ float red[32];
    // one partial per warp, summed in warp order at the end: the same bits at every run (a shared atomicAdd would
    // add the warps in the order they arrive)
    __shared__ float acc[32][Q4_HC_R * Q4_HC_S];
    __shared__ int last;
    const int nrc = (n + Q4_HC_R - 1) / Q4_HC_R;
    float* part = buf;
    float* ss = buf + n * hc;
    float* scale = ss + hc;
    const int lane = threadIdx.x & 31;
    if ((int)blockIdx.x < nrc) {
        const int warp = threadIdx.x >> 5;
        for (int i = threadIdx.x; i < 32 * Q4_HC_R * Q4_HC_S; i += blockDim.x) (&acc[0][0])[i] = 0.0f;
        __syncthreads();
        const int r0 = blockIdx.x * Q4_HC_R;
        const int ng = d * hc / 8;
        // ng is a multiple of blockDim and d/8 of 32: one stream per warp and iteration
        for (int g = threadIdx.x; g < ng; g += blockDim.x) {
            const int st = g * 8 / d;
            float xv[8];
            const float4* rp = (const float4*)(res + g * 8);
            const float4* wp = (const float4*)(nw + g * 8);
            float4 a0 = rp[0], a1 = rp[1], b0 = wp[0], b1 = wp[1];
            xv[0] = a0.x * b0.x; xv[1] = a0.y * b0.y; xv[2] = a0.z * b0.z; xv[3] = a0.w * b0.w;
            xv[4] = a1.x * b1.x; xv[5] = a1.y * b1.y; xv[6] = a1.z * b1.z; xv[7] = a1.w * b1.w;
            #pragma unroll
            for (int r = 0; r < Q4_HC_R; r++) {
                const int row = r0 + r;
                float v = 0.0f;
                if (row < n) {
                    float wv[8];
                    deq8<T_Q8_0>(W + (long long)row * rb, g, wv);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) v += wv[k] * xv[k];
                }
                v = warp_sum(v);
                if (lane == 0) acc[warp][r * Q4_HC_S + st] += v;
            }
        }
        __syncthreads();
        if ((int)threadIdx.x < Q4_HC_R * hc) {
            const int r = threadIdx.x / hc, st = threadIdx.x % hc, row = r0 + r;
            float v = 0.0f;
            for (int w = 0; w < (int)(blockDim.x >> 5); w++) v += acc[w][r * Q4_HC_S + st];
            if (row < n) part[row * hc + st] = v;
        }
    } else {
        const int st = blockIdx.x - nrc;
        float q = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            float v = res[st * d + i];
            q += v * v;
        }
        q = block_sum(q, red);
        if (threadIdx.x == 0) ss[st] = q;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float sc[Q4_HC_S];
    if ((int)threadIdx.x < hc) {
        float v = rsqrtf(__ldcg(ss + threadIdx.x) / (float)d + eps);
        sc[threadIdx.x] = v;
        scale[threadIdx.x] = v;
    }
    __syncthreads();
    for (int row = threadIdx.x; row < n; row += blockDim.x) {
        float v = 0.0f;
        for (int st = 0; st < hc; st++) v += __ldcg(part + row * hc + st) * sc[st];
        v *= inv_hc;
        lo[row] = row < n_lo ? q4_silu(v) : v;
    }
    if (threadIdx.x == 0) *done = 0u;
}

// hc_mix after the up projection, with the norm of q4_hc_down: mixed = mean over the streams of
// res_s * scale_s * nw_s * sigmoid(gate_s)
extern "C" __global__ void q4_hc_mixed_n(const float* res, const float* nw, const float* scale, const float* gate, float* out,
                                         int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) acc += res[s * d + i] * scale[s] * nw[s * d + i] * q4_sigm(gate[s * d + i]);
    out[i] = acc / (float)hc;
}

// moe: the gate and up projections of a slot and swiglu in one launch, as two gemv_* plus q4_swiglu: one warp per
// row of both matrices (same type and row size), x staged once; h = silu(gate . x) * (up . x)
template <int T>
__device__ void q4_gemv2_impl(const u8* __restrict__ Wg, long long msg, const u8* __restrict__ Wu, long long msu, int row_bytes,
                              const int* __restrict__ ids, const float* __restrict__ x, int x_stride, float* __restrict__ h,
                              int h_stride, int rows, int cols, int rpc) {
    extern __shared__ float xs[];
    // the IQ3 grids (and the IQ3_XXS sign table) in shared memory, as in gemv_impl
    __shared__ u32 s32[(T == T_IQ3_XXS) ? 256 : (T == T_IQ3_S) ? 512 : 1];
    __shared__ u8 ssg[(T == T_IQ3_XXS) ? 128 : 1];
    int slot = blockIdx.y;
    int mat = ids ? ids[slot] : 0;
    const float* xin = x + (long long)slot * x_stride;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = xin[i];
    if constexpr (T == T_IQ3_XXS) for (int i = threadIdx.x; i < 256; i += blockDim.x) s32[i] = IQ3XXS_GRID[i];
    if constexpr (T == T_IQ3_XXS) for (int i = threadIdx.x; i < 128; i += blockDim.x) ssg[i] = KSIGNS_IQ2XS[i];
    if constexpr (T == T_IQ3_S) for (int i = threadIdx.x; i < 512; i += blockDim.x) s32[i] = IQ3S_GRID[i];
    __syncthreads();
    const u32* g32 = (T == T_IQ3_XXS || T == T_IQ3_S) ? s32 : 0;
    const u8* sg = (T == T_IQ3_XXS) ? ssg : 0;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int G = cols >> 3;
    int r_end = min(rows, (int)(blockIdx.x + 1) * rpc);
    const u8* gb = expert_w(Wg, msg, mat);
    const u8* ub = expert_w(Wu, msu, mat);
    for (int r = blockIdx.x * rpc + warp; r < r_end; r += nw) {
        const u8* gp = gb + (long long)r * row_bytes;
        const u8* up = ub + (long long)r * row_bytes;
        float ag = 0.0f, au = 0.0f;
        #pragma unroll 2
        for (int g = lane; g < G; g += 32) {
            float v[8], w[8];
            deq8<T>(gp, g, v, 0, g32, sg);
            deq8<T>(up, g, w, 0, g32, sg);
            const float4* xp = (const float4*)(xs + g * 8);
            float4 a = xp[0], c = xp[1];
            ag += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            au += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w;
        }
        ag = warp_sum(ag);
        au = warp_sum(au);
        if (lane == 0) h[(long long)slot * h_stride + r] = q4_silu(ag) * au;
    }
}
#define Q4_GEMV2(NAME, T)                                                                                          \
    extern "C" __global__ void NAME(const u8* Wg, long long msg, const u8* Wu, long long msu, int row_bytes,         \
                                    const int* ids, const float* x, int x_stride, float* h, int h_stride, int rows, \
                                    int cols, int rpc) {                                                            \
        q4_gemv2_impl<T>(Wg, msg, Wu, msu, row_bytes, ids, x, x_stride, h, h_stride, rows, cols, rpc);              \
    }
Q4_GEMV2(q4_gemv2_q8_0, T_Q8_0)
Q4_GEMV2(q4_gemv2_q4_k, T_Q4_K)
Q4_GEMV2(q4_gemv2_q5_k, T_Q5_K)
Q4_GEMV2(q4_gemv2_q6_k, T_Q6_K)
Q4_GEMV2(q4_gemv2_iq4_nl, T_IQ4_NL)
Q4_GEMV2(q4_gemv2_iq4_xs, T_IQ4_XS)
Q4_GEMV2(q4_gemv2_iq3_xxs, T_IQ3_XXS)
Q4_GEMV2(q4_gemv2_iq3_s, T_IQ3_S)

// hc_combine: res_s += y * 2 sigmoid(w_s)
extern "C" __global__ void q4_hc_combine(float* res, const float* y, const float* w, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float v = y[i];
    for (int s = 0; s < hc; s++) res[s * d + i] += v * 2.0f * q4_sigm(w[s]);
}

// linear_attn, causal conv of width K over [history | this token], then silu; hist: [K-1][C], oldest first
extern "C" __global__ void q4_gdn_conv(const float* qkv, const float* w, float* hist, float* mixed, int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float x = qkv[ch];
    float acc = w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) acc += w[ch * K + k] * hist[k * C + ch];
    mixed[ch] = q4_silu(acc);
    for (int k = 0; k < K - 2; k++) hist[k * C + ch] = hist[(k + 1) * C + ch];
    hist[(K - 2) * C + ch] = x;
}

// linear_attn, one CTA of Q4_DS threads per value head: l2 norm of q and k, the delta rule on the state, the output
// and its gated rms norm. S: [v_heads][i][j] = S[i][j] of the reference (thread j owns column j, reads coalesced).
// mixed = [q (kh*DS) | k (kh*DS) | v (vh*DS)], ba = [beta (vh) | alpha (vh)], z: [vh*DS]
extern "C" __global__ void __launch_bounds__(Q4_DS) q4_gdn_step(const float* mixed, const float* ba, const float* z,
                                                               const float* A, const float* dt_bias, const float* norm_w,
                                                               float* S, float* o, int kh, int vh, float eps) {
    __shared__ float red[32];
    __shared__ float qs[Q4_DS], ks[Q4_DS];
    int hv = blockIdx.x, j = threadIdx.x, hk = hv % kh;
    int nk = kh * Q4_DS;
    float q = mixed[hk * Q4_DS + j], k = mixed[nk + hk * Q4_DS + j], v = mixed[2 * nk + hv * Q4_DS + j];
    const float n = (float)Q4_DS;
    // l2_norm: x / sqrt(mean(x^2) + eps/n) / sqrt(n)
    float sq = block_sum(q * q, red);
    float sk = block_sum(k * k, red);
    q *= rsqrtf(sq / n + eps / n) * rsqrtf(n);
    k *= rsqrtf(sk / n + eps / n) * rsqrtf(n);
    qs[j] = q;
    ks[j] = k;
    __syncthreads();
    float beta = q4_sigm(ba[hv]);
    float a = ba[vh + hv] + dt_bias[hv];
    float g = (a > 20.0f ? a : log1pf(expf(a))) * A[hv];
    float decay = expf(g);
    float* Sh = S + (long long)hv * Q4_DS * Q4_DS;
    float kd = 0.0f;
    for (int i = 0; i < Q4_DS; i++) {
        float s = Sh[i * Q4_DS + j] * decay;
        Sh[i * Q4_DS + j] = s;
        kd += s * ks[i];
    }
    float delta = (v - kd) * beta;
    float out = 0.0f;
    for (int i = 0; i < Q4_DS; i++) {
        float s = Sh[i * Q4_DS + j] + ks[i] * delta;
        Sh[i * Q4_DS + j] = s;
        out += s * qs[i];
    }
    out *= rsqrtf(n);
    float so = block_sum(out * out, red);
    out = out * rsqrtf(so / n + eps) * norm_w[j] * q4_sigm(z[hv * Q4_DS + j]);
    o[hv * Q4_DS + j] = out;
}

// NEOX rotation of the first n_rot dims of xs (pairs i, i + n_rot/2) at position pos; thread t returns element t
__device__ __forceinline__ float q4_rope(const float* xs, int t, int n_rot, float base, int pos) {
    if (t >= n_rot) return xs[t];
    int half = n_rot / 2, i = t < half ? t : t - half;
    float theta = (float)pos * powf(base, -2.0f * (float)i / (float)n_rot);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    return t < half ? xs[t] * cs - xs[t + half] * sn : xs[t - half] * sn + xs[t] * cs;
}

// full_attn: CTAs [0, nh) the query heads (rms norm, q_norm, rope; the gate half copied out), CTAs [nh, nh+nkv) the
// key heads (rms norm, k_norm, rope) written with V to the f16 cache at pos. qg: [nh][q | gate] of Q4_HD each.
extern "C" __global__ void __launch_bounds__(Q4_HD) q4_qk_post(const float* qg, const float* kk, const float* vv,
                                                              const float* qn, const float* kn, float* q, float* gate,
                                                              u16* kc, u16* vc, const int* p, int nh, int nkv, int n_rot,
                                                              float base, float eps, const float* kr, float* kraw, int id,
                                                              const Q4KV* kq) {
    __shared__ float red[32];
    __shared__ float xs[Q4_HD];
    int b = blockIdx.x, t = threadIdx.x, pos = p[0];
    // the raw indexer key of this token to its row
    if (b == 0 && t < id) kraw[(long long)pos * id + t] = kr[t];
    bool isq = b < nh;
    int h = isq ? b : b - nh;
    float x = isq ? qg[h * 2 * Q4_HD + t] : kk[h * Q4_HD + t];
    float ss = block_sum(x * x, red);
    xs[t] = x * rsqrtf(ss / (float)Q4_HD + eps) * (isq ? qn[t] : kn[t]);
    __syncthreads();
    float r = q4_rope(xs, t, n_rot, base, pos);
    if (isq) {
        q[h * Q4_HD + t] = r;
        gate[h * Q4_HD + t] = qg[h * 2 * Q4_HD + Q4_HD + t];
    } else if (kq) {
        q4kv_store(kq, 0, pos, h, r, t);
        q4kv_store(kq, 1, pos, h, vv[h * Q4_HD + t], t);
        if (h == 0 && t == 0 && kq->r8 > 0) ((int*)kq->tag)[pos % kq->r8] = pos;
    } else {
        long long o = (long long)pos * nkv * Q4_HD + h * Q4_HD + t;
        kc[o] = f2h(r);
        vc[o] = f2h(vv[h * Q4_HD + t]);
    }
}

// qsa_cells, pooled key of block b: mean of its bs raw keys, rms norm, k_norm, rope at the block's first member
// (only when the token completes a block)
extern "C" __global__ void q4_qsa_pool(const float* kraw, const float* kn, float* pooled, const int* p, int bs, int id,
                                       int n_rot, float base, float eps) {
    __shared__ float red[32];
    __shared__ float xs[1024];
    int t = threadIdx.x, pos = p[0];
    if ((pos + 1) % bs != 0) return;
    int b = (pos + 1) / bs - 1;
    float m = 0.0f;
    if (t < id) {
        for (int i = 0; i < bs; i++) m += kraw[(long long)(b * bs + i) * id + t];
        m /= (float)bs;
    }
    float ss = block_sum(t < id ? m * m : 0.0f, red);
    if (t < id) xs[t] = m * rsqrtf(ss / (float)id + eps) * kn[t];
    __syncthreads();
    if (t < id) pooled[(long long)b * id + t] = q4_rope(xs, t, n_rot, base, b * bs);
}

// qsa_cells, block scores: sum over the indexer heads of relu(q_h . k_b) / sqrt(id). Every CTA first normalizes and
// rotates the query heads (qv: [nhi][id]) in shared memory; then one warp per block. blockDim = 256, id <= 128.
// Nothing while every block is kept (nb <= keep, or dense); the CTAs stride over the blocks.
extern "C" __global__ void __launch_bounds__(256) q4_qsa_score(const float* qv, const float* qn, const float* pooled,
                                                              float* score, const int* p, int keep, int bs, int dense,
                                                              int nhi, int id, int n_rot, float base, float eps) {
    __shared__ float qs[4 * 128];
    __shared__ float raw[4 * 128];
    __shared__ float ssq[4];
    int t = threadIdx.x, lane = t & 31, w = t >> 5, pos = p[0];
    int nb = (pos + 1) / bs;
    if (dense || nb <= keep) return;
    for (int i = t; i < nhi * id; i += blockDim.x) raw[i] = qv[i];
    __syncthreads();
    if (w < nhi) {
        float s = 0.0f;
        for (int i = lane; i < id; i += 32) s += raw[w * id + i] * raw[w * id + i];
        s = warp_sum(s);
        if (lane == 0) ssq[w] = rsqrtf(s / (float)id + eps);
    }
    __syncthreads();
    for (int i = t; i < nhi * id; i += blockDim.x) raw[i] *= ssq[i / id] * qn[i % id];
    __syncthreads();
    for (int i = t; i < nhi * id; i += blockDim.x) qs[i] = q4_rope(raw + (i / id) * id, i % id, n_rot, base, pos);
    __syncthreads();
    for (int b = blockIdx.x * (blockDim.x >> 5) + w; b < nb; b += gridDim.x * (blockDim.x >> 5)) {
        const float* kb = pooled + (long long)b * id;
        float tot = 0.0f;
        for (int h = 0; h < nhi; h++) {
            float s = 0.0f;
            for (int i = lane; i < id; i += 32) s += qs[h * id + i] * kb[i];
            s = warp_sum(s);
            tot += fmaxf(s, 0.0f);
        }
        if (lane == 0) score[b] = tot * rsqrtf((float)id);
    }
}

// count of x >= v (as order-preserving bits of non-negative floats) over n, reduced over the CTA
__device__ int q4_count_ge(const unsigned* x, int n, unsigned v, int* red) {
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += x[i] >= v;
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = c;
    __syncthreads();
    int tot = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += red[w];
    return tot;
}

// qsa_cells, the selection: the keep highest-scoring complete blocks (ties: lower block first, as the reference's
// sort), in ascending order, then the tail; meta = [number of cells, cells used (0: every cell 0..pos)].
// One CTA of 1024 threads. The scores are sums of relus, so their bits order as unsigned integers: the threshold
// (the keep-th largest score) is found bit by bit, then the blocks are listed with a CTA-wide scan.
extern "C" __global__ void __launch_bounds__(1024) q4_qsa_select(const float* score, const int* p, int keep, int bs,
                                                                 int dense, int* cells, int* meta) {
    __shared__ int red[32];
    __shared__ int scan[1024];
    __shared__ int base_sel, base_eq;
    int pos = p[0], nb = (pos + 1) / bs, t = threadIdx.x;
    if (dense || nb <= keep) {
        if (t == 0) {
            meta[0] = pos + 1;
            meta[1] = 0;
        }
        return;
    }
    const unsigned* x = (const unsigned*)score;
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned cand = thr | (1u << bit);
        if (q4_count_ge(x, nb, cand, red) >= keep) thr = cand;
    }
    int greater = thr == 0xffffffffu ? 0 : q4_count_ge(x, nb, thr + 1, red);
    int need_eq = keep - greater;  // blocks equal to the threshold to take, the lowest first
    if (t == 0) {
        base_sel = 0;
        base_eq = 0;
    }
    __syncthreads();
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + t;
        unsigned v = b < nb ? x[b] : 0u;
        int eq = b < nb && v == thr;
        // rank of this block among the equal ones: inclusive scan of eq
        scan[t] = eq;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int a = t >= o ? scan[t - o] : 0;
            __syncthreads();
            scan[t] += a;
            __syncthreads();
        }
        int eq_rank = base_eq + scan[t] - eq;
        int sel = b < nb && (v > thr || (eq && eq_rank < need_eq));
        __syncthreads();
        if (t == 1023) base_eq += scan[1023];
        scan[t] = sel;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int a = t >= o ? scan[t - o] : 0;
            __syncthreads();
            scan[t] += a;
            __syncthreads();
        }
        if (sel) {
            int r = base_sel + scan[t] - 1;
            for (int j = 0; j < bs; j++) cells[r * bs + j] = b * bs + j;
        }
        __syncthreads();
        if (t == 1023) base_sel += scan[1023];
        __syncthreads();
    }
    int tail0 = nb * bs, n = keep * bs;
    for (int i = t; tail0 + i <= pos; i += blockDim.x) cells[n + i] = tail0 + i;
    if (t == 0) {
        meta[0] = n + (pos + 1 - tail0);
        meta[1] = 1;
    }
}

// full_attn over the cells (cells = 0: cells 0 .. ncells-1), one CTA of 8 warps per query head, online softmax per
// warp, merged at the end; the output is gated by sigmoid(gate). Lane l holds dims [8l, 8l + 8).
extern "C" __global__ void __launch_bounds__(256) q4_attn(const float* q, const float* gate, const u16* kc, const u16* vc,
                                                         const int* cells_p, const int* meta, float* out, int nh, int nkv,
                                                         float scale, const Q4KV* kq) {
    __shared__ float sm[8], sl[8];
    __shared__ float sacc[8][Q4_HD];
    int ncells = meta[0];
    const int* cells = meta[1] ? cells_p : 0;
    int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int kh = h / (nh / nkv);
    float qv[8], acc[8];
    for (int i = 0; i < 8; i++) {
        qv[i] = q[h * Q4_HD + lane * 8 + i];
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (int j = w; j < ncells; j += 8) {
        int t = cells ? cells[j] : j;
        float kx[8], vx[8];
        if (kq) {
            q4kv_load8(kq, 0, t, kh, lane * 8, kx);
            q4kv_load8(kq, 1, t, kh, lane * 8, vx);
        } else {
            long long o = (long long)t * nkv * Q4_HD + kh * Q4_HD + lane * 8;
            for (int i = 0; i < 8; i++) {
                kx[i] = h2f(kc[o + i]);
                vx[i] = h2f(vc[o + i]);
            }
        }
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += qv[i] * kx[i];
        s = warp_sum(s) * scale;
        float mn = fmaxf(m, s);
        float c = expf(m - mn), e = expf(s - mn);
        l = l * c + e;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * c + e * vx[i];
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
    for (int i = 0; i < 8; i++) sacc[w][lane * 8 + i] = acc[i];
    __syncthreads();
    int d = threadIdx.x;  // 256 threads = Q4_HD dims
    float M = -1e30f;
    for (int i = 0; i < 8; i++) M = fmaxf(M, sm[i]);
    float L = 0.0f, a = 0.0f;
    for (int i = 0; i < 8; i++) {
        float c = sl[i] > 0.0f ? expf(sm[i] - M) : 0.0f;
        L += sl[i] * c;
        a += sacc[i][d] * c;
    }
    out[h * Q4_HD + d] = a / L * q4_sigm(gate[h * Q4_HD + d]);
}

// moe: softmax over the n router logits, the top k (ties: lower index first), weights p / max(sum of top p, 2^-14).
// One CTA of n threads (n <= 1024, a multiple of 32).
extern "C" __global__ void q4_topk(const float* logits, int n, int k, int* ids, float* w) {
    __shared__ float red[32];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float tops[64];
    int t = threadIdx.x, lane = t & 31, wid = t >> 5, nw = blockDim.x >> 5;
    float x = t < n ? logits[t] : -1e30f;
    float mx = x;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) bv[wid] = mx;
    __syncthreads();
    mx = -1e30f;
    for (int i = 0; i < nw; i++) mx = fmaxf(mx, bv[i]);
    __syncthreads();
    float e = t < n ? expf(x - mx) : 0.0f;
    float z = block_sum(e, red);
    float p = e / z;
    float cur = t < n ? p : -1.0f;
    float sum = 0.0f;
    for (int r = 0; r < k; r++) {
        float v = cur;
        int ix = t;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) {
                v = v2;
                ix = i2;
            }
        }
        __syncthreads();
        if (lane == 0) {
            bv[wid] = v;
            bi[wid] = ix;
        }
        __syncthreads();
        float bvv = bv[0];
        int bii = bi[0];
        for (int i = 1; i < nw; i++)
            if (bv[i] > bvv || (bv[i] == bvv && bi[i] < bii)) {
                bvv = bv[i];
                bii = bi[i];
            }
        if (t == 0) {
            ids[r] = bii;
            tops[r] = bvv;
        }
        sum += bvv;
        if (t == bii) cur = -1.0f;
    }
    __syncthreads();
    if (t < k) w[t] = tops[t] / fmaxf(sum, 6.103515625e-5f);
}

// h = silu(g) * u
extern "C" __global__ void q4_swiglu(const float* g, const float* u, float* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = q4_silu(g[i]) * u[i];
}

// moe output: the weighted experts plus the shared expert gated by sigmoid(sg)
extern "C" __global__ void q4_moe_out(const float* yd, const float* w, const float* ys, const float* sg, float* out,
                                      int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc = 0.0f;
    for (int e = 0; e < k; e++) acc += w[e] * yd[e * d + i];
    out[i] = acc + q4_sigm(sg[0]) * ys[i];
}

// ple: per stream s, sc = key_s . query_s / sqrt(d), gate g_s = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6)))
extern "C" __global__ void q4_ple_gate(const float* key, const float* qry, float* g, int d) {
    __shared__ float red[32];
    int s = blockIdx.x;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc += key[s * d + i] * qry[s * d + i];
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) {
        float sc = acc / sqrtf((float)d);
        g[s] = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc));
    }
}

// ple: gated_s = value * g_s
extern "C" __global__ void q4_ple_gated(const float* val, const float* g, float* gated, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    for (int s = 0; s < hc; s++) gated[s * d + i] = val[i] * g[s];
}

// ple: depthwise causal conv dilated by the n-gram size over the normalized inputs, res += gated + silu(conv).
// ring: [hist][C], the normalized input of token t at slot t % hist (zeros before the first token).
extern "C" __global__ void q4_ple_conv(float* res, const float* gated, const float* nrm, const float* w, float* ring,
                                       const int* p, int C, int K, int dil, int hist) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x, pos = p[0];
    if (ch >= C) return;
    float x = nrm[ch];
    float acc = w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) {
        int t = pos - (K - 1 - k) * dil;
        if (t >= 0) acc += w[ch * K + k] * ring[(long long)(t % hist) * C + ch];
    }
    res[ch] += gated[ch] + q4_silu(acc);
    ring[(long long)(pos % hist) * C + ch] = x;
}

// LoRA (qwen4_lora.rs): y += B (A x), A [r][n_in], B [n_out][r]; every CTA computes the r dot products (r <= 16).
// on[0] == 0: nothing (the adapter is switched per request without other changes).
extern "C" __global__ void q4_lora(const float* x, int n_in, const float* A, const float* B, int r, int n_out, float* y,
                                   const int* on) {
    __shared__ float red[32];
    __shared__ float t[16];
    if (on[0] == 0) return;
    for (int j = 0; j < r; j++) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += A[(long long)j * n_in + i] * x[i];
        acc = block_sum(acc, red);
        if (threadIdx.x == 0) t[j] = acc;
    }
    __syncthreads();
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float d = 0.0f;
    for (int j = 0; j < r; j++) d += B[o * r + j] * t[j];
    y[o] += d;
}

// LoRA on the FFN down projections of a layer: t = sum_e w_e A_{ids[e]} h_e + sigmoid(sg) A_sh h_sh, y += B t.
// eh: [k][ff] the routed experts' swiglu, Aex: [n_expert][r][ff], shh: [ff] the shared expert's swiglu.
extern "C" __global__ void q4_lora_moe(const float* eh, const int* ids, const float* w, int k, const float* Aex,
                                       const float* shh, const float* sg, const float* Ash, int ff, const float* B, int r,
                                       int n_out, float* y, const int* on) {
    __shared__ float red[32];
    __shared__ float t[16];
    if (on[0] == 0) return;
    float g = q4_sigm(sg[0]);
    for (int j = 0; j < r; j++) {
        float acc = 0.0f;
        for (int e = 0; e < k; e++) {
            const float* a = Aex + ((long long)ids[e] * r + j) * ff;
            float s = 0.0f;
            for (int i = threadIdx.x; i < ff; i += blockDim.x) s += a[i] * eh[e * ff + i];
            acc += w[e] * s;
        }
        float s = 0.0f;
        for (int i = threadIdx.x; i < ff; i += blockDim.x) s += Ash[j * ff + i] * shh[i];
        acc += g * s;
        acc = block_sum(acc, red);
        if (threadIdx.x == 0) t[j] = acc;
    }
    __syncthreads();
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float d = 0.0f;
    for (int j = 0; j < r; j++) d += B[o * r + j] * t[j];
    y[o] += d;
}

// =============================================================================================
// Expert cache managed by the GPU (as kernels15.cu for Inkling, with Qwen4's three expert tensors). Every expert of
// every layer is one block [gate | up | down]: in a VRAM slot or in a place of pinned host memory. The address
// tables of the three expert tensors of a layer (read by the GEMVs, ms = -1) point inside that block. After the
// router of a layer, q4_lru marks the picked experts as used and, for each picked expert in RAM, takes the least
// recently used slot of the same size class not picked at this visit: the two experts exchange places (q4_swap moves
// the bytes both ways), so VRAM and RAM use stay the same. No CPU work and no synchronization per token.
// =============================================================================================

struct Q4Swaps {
    unsigned long long a[16];  // VRAM address of the slot
    unsigned long long b[16];  // mapped host address of the place
    unsigned int n16[16];      // 16-byte units
    int n;
};

// loc[g] (g = layer * n_exp + expert): slot (>= 0) or -(host place) - 1; owner[s]: expert in slot s (-1 none);
// age[s]: tick of the last use; slot_cls[s], g_cls[g]: size class; cls[3c] = 16-byte units of a block of class c,
// cls[3c+1], cls[3c+2]: byte offsets of up and down in it. stats: [swaps, picks, bytes brought into VRAM].
extern "C" __global__ void q4_lru(int il, const int* ids, int k, int n_exp, int n_slots, int* loc, int* owner,
                                  unsigned* age, const int* slot_cls, const int* g_cls,
                                  const unsigned long long* slot_addr, const unsigned long long* host_addr,
                                  unsigned long long* const* tabs, const unsigned* cls, unsigned* tick_p, Q4Swaps* sw,
                                  unsigned long long* stats) {
    __shared__ unsigned tick;
    __shared__ int miss[16];
    __shared__ int nmiss;
    __shared__ unsigned long long red[32];
    if (threadIdx.x == 0) {
        tick = *tick_p + 1;
        *tick_p = tick;
        nmiss = 0;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        // the misses in pick order (k <= 16, warp 0): the same swaps at every run
        bool m = false;
        int g = 0;
        if ((int)threadIdx.x < k) {
            g = il * n_exp + ids[threadIdx.x];
            int l = loc[g];
            if (l >= 0) age[l] = tick;
            else m = true;
        }
        unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) miss[__popc(bal & ((1u << threadIdx.x) - 1))] = g;
        if (threadIdx.x == 0) nmiss = __popc(bal);
    }
    __syncthreads();
    int nm = nmiss;
    int out = 0;  // meaningful in thread 0 only
    for (int j = 0; j < nm; ++j) {
        int g = miss[j];
        int c = g_cls[g];
        unsigned long long best = ~0ull;
        for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
            unsigned a = age[s];
            if (a != tick && slot_cls[s] == c) {
                unsigned long long key = ((unsigned long long)a << 32) | (unsigned)s;
                best = key < best ? key : best;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long v = __shfl_xor_sync(0xffffffffu, best, o);
            best = v < best ? v : best;
        }
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int)(blockDim.x >> 5); ++w) best = red[w] < best ? red[w] : best;
            if (best != ~0ull) {
                int s = (int)(best & 0xffffffffu);
                int go = owner[s];
                int h = -loc[g] - 1;
                sw->a[out] = slot_addr[s];
                sw->b[out] = host_addr[h];
                sw->n16[out] = cls[3 * c];
                ++out;
                loc[g] = s;
                owner[s] = g;
                age[s] = tick;
                unsigned long long sa = slot_addr[s];
                int li = g / n_exp, ei = g % n_exp;
                tabs[3 * li][ei] = sa;
                tabs[3 * li + 1][ei] = sa + cls[3 * c + 1];
                tabs[3 * li + 2][ei] = sa + cls[3 * c + 2];
                if (go >= 0) {
                    unsigned long long ha = host_addr[h];
                    int lo = go / n_exp, eo = go % n_exp;
                    loc[go] = -h - 1;
                    tabs[3 * lo][eo] = ha;
                    tabs[3 * lo + 1][eo] = ha + cls[3 * c + 1];
                    tabs[3 * lo + 2][eo] = ha + cls[3 * c + 2];
                }
                stats[0] += 1;
                stats[2] += 16ull * cls[3 * c];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sw->n = out;
        stats[1] += k;
    }
}

// Exchange the bytes of the planned swaps: blockIdx.y = swap.
extern "C" __global__ void q4_swap(const Q4Swaps* sw) {
    int e = blockIdx.y;
    if (e >= sw->n) return;
    uint4* A = (uint4*)sw->a[e];
    uint4* B = (uint4*)sw->b[e];
    unsigned m = sw->n16[e];
    unsigned stride = gridDim.x * blockDim.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // four loads from each side in flight before the stores: the host reads are latency bound
    for (; i + 3 * stride < m; i += 4 * stride) {
        uint4 x0 = B[i], x1 = B[i + stride], x2 = B[i + 2 * stride], x3 = B[i + 3 * stride];
        uint4 y0 = A[i], y1 = A[i + stride], y2 = A[i + 2 * stride], y3 = A[i + 3 * stride];
        A[i] = x0; A[i + stride] = x1; A[i + 2 * stride] = x2; A[i + 3 * stride] = x3;
        B[i] = y0; B[i + stride] = y1; B[i + 2 * stride] = y2; B[i + 3 * stride] = y3;
    }
    for (; i < m; i += stride) {
        uint4 x = B[i], y = A[i];
        A[i] = x;
        B[i] = y;
    }
    __threadfence_system();
}

// the profile of the picks (INKWELL_Q4_COUNT): counts[il * n_exp + e] += 1 for every pick
extern "C" __global__ void q4_count(const int* ids, int k, int il, int n_exp, unsigned* counts) {
    if (threadIdx.x < k) atomicAdd(&counts[il * n_exp + ids[threadIdx.x]], 1u);
}

// =============================================================================================
// Prompt reading in chunks: the same steps over T tokens at once (blockIdx.y = token where it applies). Positions
// p0 .. p0+T-1; the matrix products are the tiled GEMMs of kernels5.cu (gemm_impl, f32 activations, so the sums
// are those of the GEMVs up to their order).
// =============================================================================================

GEMM_KERNEL(gemm_f16, T_F16, 64)

extern "C" __global__ void q4_embed_b(const u8* W, int row_bytes, int type, const int* toks, float* res, int d, int hc) {
    int t = blockIdx.x;
    const u8* row = W + (long long)toks[t] * row_bytes;
    float* r = res + (long long)t * hc * d;
    for (int g = threadIdx.x; g < d / 8; g += blockDim.x) {
        float v[8];
        deq8_any(type, row, g, v);
        for (int s = 0; s < hc; s++)
            for (int j = 0; j < 8; j++) r[s * d + g * 8 + j] = v[j];
    }
}

// lo [T][n] -> lo2 [T][n_lo] = silu(lo / hc) of the first n_lo; lo keeps the inject weights (divided by hc)
extern "C" __global__ void q4_hc_lo_b(float* lo, float* lo2, int n_lo, int n, float inv_hc) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = lo[(long long)t * n + i] * inv_hc;
        if (i < n_lo) lo2[(long long)t * n_lo + i] = q4_silu(v);
        else lo[(long long)t * n + i] = v;
    }
}

extern "C" __global__ void q4_hc_mixed_b(const float* xn, const float* gate, float* out, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    long long o = (long long)t * hc * d;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) acc += xn[o + s * d + i] * q4_sigm(gate[o + s * d + i]);
    out[(long long)t * d + i] = acc / (float)hc;
}

// res_s += y * 2 sigmoid(w_s), w = lo[t][n_lo ..]
extern "C" __global__ void q4_hc_combine_b(float* res, const float* y, const float* lo, int n, int n_lo, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    float v = y[(long long)t * d + i];
    const float* w = lo + (long long)t * n + n_lo;
    for (int s = 0; s < hc; s++) res[(long long)t * hc * d + s * d + i] += v * 2.0f * q4_sigm(w[s]);
}

// causal conv over the chunk: x [T][x_stride] (the first C channels), hist [K-1][C] updated, mixed [T][C]
extern "C" __global__ void q4_gdn_conv_b(const float* x, int x_stride, const float* w, float* hist, float* mixed, int C, int K, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float h[8];
    for (int k = 0; k < K - 1; k++) h[k] = hist[k * C + ch];
    for (int t = 0; t < T; t++) {
        float xv = x[(long long)t * x_stride + ch];
        float acc = w[ch * K + K - 1] * xv;
        for (int k = 0; k < K - 1; k++) acc += w[ch * K + k] * h[k];
        mixed[(long long)t * C + ch] = q4_silu(acc);
        for (int k = 0; k < K - 2; k++) h[k] = h[k + 1];
        h[K - 2] = xv;
    }
    for (int k = 0; k < K - 1; k++) hist[k * C + ch] = h[k];
}

// the delta rule over the chunk, one CTA per value head, the state column of thread j in registers
// mixed [T][C], ba [T][2vh], qkvz [T][qs] with z at z_off, o [T][vh*DS]
extern "C" __global__ void __launch_bounds__(Q4_DS) q4_gdn_scan(const float* mixed, int C, const float* ba, const float* qkvz,
                                                               int qs, int z_off, const float* A, const float* dt_bias,
                                                               const float* norm_w, float* S, float* o, int kh, int vh,
                                                               float eps, int T) {
    __shared__ float red[32];
    __shared__ float qs_[Q4_DS], ks_[Q4_DS];
    int hv = blockIdx.x, j = threadIdx.x, hk = hv % kh;
    int nk = kh * Q4_DS;
    const float n = (float)Q4_DS;
    float* Sh = S + (long long)hv * Q4_DS * Q4_DS;
    float s[Q4_DS];
    #pragma unroll
    for (int i = 0; i < Q4_DS; i++) s[i] = Sh[i * Q4_DS + j];
    float Ah = A[hv], dtb = dt_bias[hv], nw = norm_w[j];
    for (int t = 0; t < T; t++) {
        const float* m = mixed + (long long)t * C;
        float q = m[hk * Q4_DS + j], k = m[nk + hk * Q4_DS + j], v = m[2 * nk + hv * Q4_DS + j];
        float sq = block_sum(q * q, red);
        float sk = block_sum(k * k, red);
        q *= rsqrtf(sq / n + eps / n) * rsqrtf(n);
        k *= rsqrtf(sk / n + eps / n) * rsqrtf(n);
        __syncthreads();
        qs_[j] = q;
        ks_[j] = k;
        __syncthreads();
        const float* bat = ba + (long long)t * 2 * vh;
        float beta = q4_sigm(bat[hv]);
        float a = bat[vh + hv] + dtb;
        float decay = expf((a > 20.0f ? a : log1pf(expf(a))) * Ah);
        float kd = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q4_DS; i++) {
            s[i] *= decay;
            kd += s[i] * ks_[i];
        }
        float delta = (v - kd) * beta;
        float out = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q4_DS; i++) {
            s[i] += ks_[i] * delta;
            out += s[i] * qs_[i];
        }
        out *= rsqrtf(n);
        float so = block_sum(out * out, red);
        out = out * rsqrtf(so / n + eps) * nw * q4_sigm(qkvz[(long long)t * qs + z_off + hv * Q4_DS + j]);
        o[(long long)t * vh * Q4_DS + hv * Q4_DS + j] = out;
    }
    #pragma unroll
    for (int i = 0; i < Q4_DS; i++) Sh[i * Q4_DS + j] = s[i];
}

// q4_qk_post over the chunk: grid (nh + nkv, T); also the raw indexer key of each token to its row
extern "C" __global__ void __launch_bounds__(Q4_HD) q4_qk_post_b(const float* qg, const float* kk, const float* vv,
                                                                const float* qn, const float* kn, float* q, float* gate,
                                                                u16* kc, u16* vc, int p0, int nh, int nkv, int n_rot,
                                                                float base, float eps, const float* kr, float* kraw, int id,
                                                                const Q4KV* kq) {
    __shared__ float red[32];
    __shared__ float xs[Q4_HD];
    int b = blockIdx.x, t = threadIdx.x, tk = blockIdx.y, pos = p0 + tk;
    if (b == 0 && t < id) kraw[(long long)pos * id + t] = kr[(long long)tk * id + t];
    bool isq = b < nh;
    int h = isq ? b : b - nh;
    float x = isq ? qg[(long long)tk * nh * 2 * Q4_HD + h * 2 * Q4_HD + t] : kk[(long long)tk * nkv * Q4_HD + h * Q4_HD + t];
    float ss = block_sum(x * x, red);
    xs[t] = x * rsqrtf(ss / (float)Q4_HD + eps) * (isq ? qn[t] : kn[t]);
    __syncthreads();
    float r = q4_rope(xs, t, n_rot, base, pos);
    if (isq) {
        q[(long long)tk * nh * Q4_HD + h * Q4_HD + t] = r;
        gate[(long long)tk * nh * Q4_HD + h * Q4_HD + t] = qg[(long long)tk * nh * 2 * Q4_HD + h * 2 * Q4_HD + Q4_HD + t];
    } else if (kq) {
        q4kv_store(kq, 0, pos, h, r, t);
        q4kv_store(kq, 1, pos, h, vv[(long long)tk * nkv * Q4_HD + h * Q4_HD + t], t);
        if (h == 0 && t == 0 && kq->r8 > 0) ((int*)kq->tag)[pos % kq->r8] = pos;
    } else {
        long long o = (long long)pos * nkv * Q4_HD + h * Q4_HD + t;
        kc[o] = f2h(r);
        vc[o] = f2h(vv[(long long)tk * nkv * Q4_HD + h * Q4_HD + t]);
    }
}

// pooled keys of the blocks the chunk completes: grid T, CTA t when position p0+t ends a block
extern "C" __global__ void q4_qsa_pool_b(const float* kraw, const float* kn, float* pooled, int p0, int bs, int id,
                                         int n_rot, float base, float eps) {
    __shared__ float red[32];
    __shared__ float xs[1024];
    int t = threadIdx.x, pos = p0 + blockIdx.x;
    if ((pos + 1) % bs != 0) return;
    int b = (pos + 1) / bs - 1;
    float m = 0.0f;
    if (t < id) {
        for (int i = 0; i < bs; i++) m += kraw[(long long)(b * bs + i) * id + t];
        m /= (float)bs;
    }
    float ss = block_sum(t < id ? m * m : 0.0f, red);
    if (t < id) xs[t] = m * rsqrtf(ss / (float)id + eps) * kn[t];
    __syncthreads();
    if (t < id) pooled[(long long)b * id + t] = q4_rope(xs, t, n_rot, base, b * bs);
}

// block scores of every query of the chunk: grid (G, T), score [T][nbmax]
extern "C" __global__ void __launch_bounds__(256) q4_qsa_score_b(const float* qv, const float* qn, const float* pooled,
                                                                float* score, int nbmax, int p0, int keep, int bs,
                                                                int nhi, int id, int n_rot, float base, float eps) {
    __shared__ float qs[4 * 128];
    __shared__ float raw[4 * 128];
    __shared__ float ssq[4];
    int t = threadIdx.x, lane = t & 31, w = t >> 5, tk = blockIdx.y, pos = p0 + tk;
    int nb = (pos + 1) / bs;
    if (nb <= keep) return;
    const float* qvt = qv + (long long)tk * nhi * id;
    float* sc = score + (long long)tk * nbmax;
    for (int i = t; i < nhi * id; i += blockDim.x) raw[i] = qvt[i];
    __syncthreads();
    if (w < nhi) {
        float s = 0.0f;
        for (int i = lane; i < id; i += 32) s += raw[w * id + i] * raw[w * id + i];
        s = warp_sum(s);
        if (lane == 0) ssq[w] = rsqrtf(s / (float)id + eps);
    }
    __syncthreads();
    for (int i = t; i < nhi * id; i += blockDim.x) raw[i] *= ssq[i / id] * qn[i % id];
    __syncthreads();
    for (int i = t; i < nhi * id; i += blockDim.x) qs[i] = q4_rope(raw + (i / id) * id, i % id, n_rot, base, pos);
    __syncthreads();
    for (int b = blockIdx.x * (blockDim.x >> 5) + w; b < nb; b += gridDim.x * (blockDim.x >> 5)) {
        const float* kb = pooled + (long long)b * id;
        float tot = 0.0f;
        for (int h = 0; h < nhi; h++) {
            float s = 0.0f;
            for (int i = lane; i < id; i += 32) s += qs[h * id + i] * kb[i];
            s = warp_sum(s);
            tot += fmaxf(s, 0.0f);
        }
        if (lane == 0) sc[b] = tot * rsqrtf((float)id);
    }
}

// the selection of every query of the chunk: grid T, as q4_qsa_select; cells [T][cstride], meta [T][2]
extern "C" __global__ void __launch_bounds__(1024) q4_qsa_select_b(const float* score, int nbmax, int p0, int keep, int bs,
                                                                   int dense, int* cells_all, int cstride, int* meta_all) {
    __shared__ int red[32];
    __shared__ int scan[1024];
    __shared__ int base_sel, base_eq;
    int tk = blockIdx.x, pos = p0 + tk, nb = (pos + 1) / bs, t = threadIdx.x;
    int* cells = cells_all + (long long)tk * cstride;
    int* meta = meta_all + 2 * tk;
    if (dense || nb <= keep) {
        if (t == 0) {
            meta[0] = pos + 1;
            meta[1] = 0;
        }
        return;
    }
    const unsigned* x = (const unsigned*)(score + (long long)tk * nbmax);
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned cand = thr | (1u << bit);
        if (q4_count_ge(x, nb, cand, red) >= keep) thr = cand;
    }
    int greater = thr == 0xffffffffu ? 0 : q4_count_ge(x, nb, thr + 1, red);
    int need_eq = keep - greater;
    if (t == 0) {
        base_sel = 0;
        base_eq = 0;
    }
    __syncthreads();
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + t;
        unsigned v = b < nb ? x[b] : 0u;
        int eq = b < nb && v == thr;
        scan[t] = eq;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int a = t >= o ? scan[t - o] : 0;
            __syncthreads();
            scan[t] += a;
            __syncthreads();
        }
        int eq_rank = base_eq + scan[t] - eq;
        int sel = b < nb && (v > thr || (eq && eq_rank < need_eq));
        __syncthreads();
        if (t == 1023) base_eq += scan[1023];
        scan[t] = sel;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int a = t >= o ? scan[t - o] : 0;
            __syncthreads();
            scan[t] += a;
            __syncthreads();
        }
        if (sel) {
            int r = base_sel + scan[t] - 1;
            for (int j = 0; j < bs; j++) cells[r * bs + j] = b * bs + j;
        }
        __syncthreads();
        if (t == 1023) base_sel += scan[1023];
        __syncthreads();
    }
    int tail0 = nb * bs, n = keep * bs;
    for (int i = t; tail0 + i <= pos; i += blockDim.x) cells[n + i] = tail0 + i;
    if (t == 0) {
        meta[0] = n + (pos + 1 - tail0);
        meta[1] = 1;
    }
}

// attention of every query of the chunk: grid (nh, T), as q4_attn
extern "C" __global__ void __launch_bounds__(256) q4_attn_b(const float* q, const float* gate, const u16* kc, const u16* vc,
                                                           const int* cells_all, int cstride, const int* meta_all, float* out,
                                                           int nh, int nkv, float scale, const Q4KV* kq) {
    __shared__ float sm[8], sl[8];
    __shared__ float sacc[8][Q4_HD];
    int h = blockIdx.x, tk = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int ncells = meta_all[2 * tk];
    const int* cells = meta_all[2 * tk + 1] ? cells_all + (long long)tk * cstride : 0;
    int kh = h / (nh / nkv);
    const float* qt = q + (long long)tk * nh * Q4_HD;
    float qv[8], acc[8];
    for (int i = 0; i < 8; i++) {
        qv[i] = qt[h * Q4_HD + lane * 8 + i];
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (int j = w; j < ncells; j += 8) {
        int c = cells ? cells[j] : j;
        float kx[8], vx[8];
        if (kq) {
            q4kv_load8(kq, 0, c, kh, lane * 8, kx);
            q4kv_load8(kq, 1, c, kh, lane * 8, vx);
        } else {
            long long o = (long long)c * nkv * Q4_HD + kh * Q4_HD + lane * 8;
            for (int i = 0; i < 8; i++) {
                kx[i] = h2f(kc[o + i]);
                vx[i] = h2f(vc[o + i]);
            }
        }
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += qv[i] * kx[i];
        s = warp_sum(s) * scale;
        float mn = fmaxf(m, s);
        float cc = expf(m - mn), e = expf(s - mn);
        l = l * cc + e;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * cc + e * vx[i];
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
    for (int i = 0; i < 8; i++) sacc[w][lane * 8 + i] = acc[i];
    __syncthreads();
    int d = threadIdx.x;
    float M = -1e30f;
    for (int i = 0; i < 8; i++) M = fmaxf(M, sm[i]);
    float L = 0.0f, a = 0.0f;
    for (int i = 0; i < 8; i++) {
        float c = sl[i] > 0.0f ? expf(sm[i] - M) : 0.0f;
        L += sl[i] * c;
        a += sacc[i][d] * c;
    }
    out[(long long)tk * nh * Q4_HD + h * Q4_HD + d] = a / L * q4_sigm(gate[(long long)tk * nh * Q4_HD + h * Q4_HD + d]);
}

// q4_topk per token: grid T, ids/w [T][k]
extern "C" __global__ void q4_topk_b(const float* logits, int n, int k, int* ids, float* w) {
    // the same as q4_topk on row blockIdx.x
    __shared__ float red[32];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float tops[64];
    int row = blockIdx.x;
    logits += (long long)row * n;
    ids += row * k;
    w += row * k;
    int t = threadIdx.x, lane = t & 31, wid = t >> 5, nw = blockDim.x >> 5;
    float x = t < n ? logits[t] : -1e30f;
    float mx = x;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) bv[wid] = mx;
    __syncthreads();
    mx = -1e30f;
    for (int i = 0; i < nw; i++) mx = fmaxf(mx, bv[i]);
    __syncthreads();
    float e = t < n ? expf(x - mx) : 0.0f;
    float z = block_sum(e, red);
    float p = e / z;
    float cur = t < n ? p : -1.0f;
    float sum = 0.0f;
    for (int r = 0; r < k; r++) {
        float v = cur;
        int ix = t;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) {
                v = v2;
                ix = i2;
            }
        }
        __syncthreads();
        if (lane == 0) {
            bv[wid] = v;
            bi[wid] = ix;
        }
        __syncthreads();
        float bvv = bv[0];
        int bii = bi[0];
        for (int i = 1; i < nw; i++)
            if (bv[i] > bvv || (bv[i] == bvv && bi[i] < bii)) {
                bvv = bv[i];
                bii = bi[i];
            }
        if (t == 0) {
            ids[r] = bii;
            tops[r] = bvv;
        }
        sum += bvv;
        if (t == bii) cur = -1.0f;
    }
    __syncthreads();
    if (t < k) w[t] = tops[t] / fmaxf(sum, 6.103515625e-5f);
}

// moe output over the chunk: grid (d/256, T); yd [T*k][d], w [T][k], ys [T][d], sg [T]
extern "C" __global__ void q4_moe_out_b(const float* yd, const float* w, const float* ys, const float* sg, float* out, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    float acc = 0.0f;
    for (int e = 0; e < k; e++) acc += w[t * k + e] * yd[((long long)t * k + e) * d + i];
    out[(long long)t * d + i] = acc + q4_sigm(sg[t]) * ys[(long long)t * d + i];
}

// ple over the chunk
extern "C" __global__ void q4_ple_gate_b(const float* key, const float* qry, float* g, int d, int hc) {
    __shared__ float red[32];
    int s = blockIdx.x, t = blockIdx.y;
    long long o = (long long)t * hc * d + (long long)s * d;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc += key[o + i] * qry[o + i];
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) {
        float sc = acc / sqrtf((float)d);
        g[t * hc + s] = q4_sigm(copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc));
    }
}

extern "C" __global__ void q4_ple_gated_b(const float* val, const float* g, float* gated, int d, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= d) return;
    for (int s = 0; s < hc; s++) gated[(long long)t * hc * d + s * d + i] = val[(long long)t * d + i] * g[t * hc + s];
}

// the dilated causal conv over the chunk: inputs before the chunk from the ring, inside it from nrm; ring updated
extern "C" __global__ void q4_ple_conv_b(float* res, const float* gated, const float* nrm, const float* w, float* ring,
                                         int p0, int C, int K, int dil, int hist, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    for (int tk = 0; tk < T; tk++) {
        int pos = p0 + tk;
        float acc = w[ch * K + K - 1] * nrm[(long long)tk * C + ch];
        for (int k = 0; k < K - 1; k++) {
            int tp = pos - (K - 1 - k) * dil;
            if (tp < 0) continue;
            float v = tp >= p0 ? nrm[(long long)(tp - p0) * C + ch] : ring[(long long)(tp % hist) * C + ch];
            acc += w[ch * K + k] * v;
        }
        res[(long long)tk * C + ch] += gated[(long long)tk * C + ch] + q4_silu(acc);
    }
    int from = max(p0, p0 + T - hist);
    for (int tp = from; tp < p0 + T; tp++) ring[(long long)(tp % hist) * C + ch] = nrm[(long long)(tp - p0) * C + ch];
}

// LoRA over the chunk: grid (n_out/256, T); x [T][n_in], y [T][n_out]
extern "C" __global__ void q4_lora_b(const float* x, int n_in, const float* A, const float* B, int r, int n_out, float* y,
                                     const int* on) {
    __shared__ float red[32];
    __shared__ float tt[16];
    if (on[0] == 0) return;
    int tk = blockIdx.y;
    x += (long long)tk * n_in;
    for (int j = 0; j < r; j++) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += A[(long long)j * n_in + i] * x[i];
        acc = block_sum(acc, red);
        if (threadIdx.x == 0) tt[j] = acc;
    }
    __syncthreads();
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float d = 0.0f;
    for (int j = 0; j < r; j++) d += B[o * r + j] * tt[j];
    y[(long long)tk * n_out + o] += d;
}

extern "C" __global__ void q4_lora_moe_b(const float* eh, const int* ids, const float* w, int k, const float* Aex,
                                         const float* shh, const float* sg, const float* Ash, int ff, const float* B, int r,
                                         int n_out, float* y, const int* on) {
    __shared__ float red[32];
    __shared__ float tt[16];
    if (on[0] == 0) return;
    int tk = blockIdx.y;
    eh += (long long)tk * k * ff;
    ids += tk * k;
    w += tk * k;
    shh += (long long)tk * ff;
    float g = q4_sigm(sg[tk]);
    for (int j = 0; j < r; j++) {
        float acc = 0.0f;
        for (int e = 0; e < k; e++) {
            const float* a = Aex + ((long long)ids[e] * r + j) * ff;
            float s = 0.0f;
            for (int i = threadIdx.x; i < ff; i += blockDim.x) s += a[i] * eh[e * ff + i];
            acc += w[e] * s;
        }
        float s = 0.0f;
        for (int i = threadIdx.x; i < ff; i += blockDim.x) s += Ash[j * ff + i] * shh[i];
        acc += g * s;
        acc = block_sum(acc, red);
        if (threadIdx.x == 0) tt[j] = acc;
    }
    __syncthreads();
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float d = 0.0f;
    for (int j = 0; j < r; j++) d += B[o * r + j] * tt[j];
    y[(long long)tk * n_out + o] += d;
}

// q4_gnorm over T copies: the weight repeats every wblocks blocks
extern "C" __global__ void q4_gnorm_b(const float* x, const float* w, float* y, int n, float eps, int wblocks) {
    __shared__ float red[32];
    const float* xb = x + (long long)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xb[i] * xb[i];
    ss = block_sum(ss, red);
    float s = rsqrtf(ss / (float)n + eps);
    int wb = blockIdx.x % wblocks;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        long long k = (long long)blockIdx.x * n + i;
        y[k] = xb[i] * s * (w ? w[wb * n + i] : 1.0f);
    }
}
