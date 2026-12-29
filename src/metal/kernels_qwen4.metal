// Qwen4 (GGUF arch qwen4exp) decode kernels for Apple GPUs: the Metal port of src/kernels_qwen4.cu, one kernel per
// step of the CPU reference in src/qwen4.rs (names in the comments). Appended after kernels.metal only in the source
// of the Qwen4 path (metal/qwen4.rs): the Inkling engine compiles kernels.metal alone, unchanged. Uses its helpers
// (block_sum, h2f, ld16, f2h, deq8c, deq8_any, expert_w, GemvArgs, the IQ tables) and the IQ3S_GRID table that
// metal/qwen4.rs inserts in place of the next line.
// @Q4TABLES@

#define Q4_DS 128  // gated delta net: state size per head (ssm.state_size)
#define Q4_HD 256  // full attention: head size (attention.key_length)
#define T_IQ3_S 16 // not an Inkling type: only this path reads it (the down experts of Unsloth's UD-IQ3_XXS)

inline float q4_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4_sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// quantized KV of the full-attention layers (INKWELL_KV q8, q4, mix[:N]), Q4KV of kernels_qwen4.cu with the same
// layout and rounding: an 8-bit ring of the latest r8 positions and/or a 4-bit store of every position, groups of
// 32 values (one simdgroup) with an f16 scale. A row is read from the ring when the ring still holds that position
// (tag), else from the 4-bit store; a snapshot that goes back in time therefore never reads a row of a later
// position. The divisions are the correctly rounded ones, as CUDA's without fast math and the CPU's kv_sim.
struct Q4KV {
    device char* q8[2]; device u16* s8[2];  // [K, V]: int8 [r8][nkv][256], f16 scales [r8][nkv][8]
    device u8* q4[2]; device u16* s4[2];    // [K, V]: packed int4 [c4][nkv][128], f16 scales [c4][nkv][8]
    device int* tag;                        // [r8]: the position each ring row holds
    int r8, c4, nkv, pad;
};

// store value t of row (pos, head h) of K (isv 0) or V (isv 1); every thread of the threadgroup calls it (t = the
// thread's index, simdgroup t / 32 = the value's group)
inline void q4kv_store(device const Q4KV* d, int isv, int pos, int h, float v, int t) {
    float am = simd_max(fabs(v));
    int g = t >> 5;
    bool first = (t & 31) == 0;
    if (d->r8 > 0) {
        long row = (long)(pos % d->r8) * d->nkv + h;
        float sc = precise::divide(am, 127.0f), inv = sc > 0.0f ? precise::divide(1.0f, sc) : 0.0f;
        d->q8[isv][row * Q4_HD + t] = (char)(int)rint(v * inv);
        if (first) d->s8[isv][row * 8 + g] = f2h(sc);
    }
    if (d->c4 > 0) {
        long row = (long)pos * d->nkv + h;
        float sc = precise::divide(am, 7.0f), inv = sc > 0.0f ? precise::divide(1.0f, sc) : 0.0f;
        int q = min(7, max(-7, (int)rint(v * inv))) + 8;
        int qn = simd_shuffle_down(q, (ushort)1);
        if ((t & 1) == 0) d->q4[isv][row * (Q4_HD / 2) + (t >> 1)] = (u8)(q | (qn << 4));
        if (first) d->s4[isv][row * 8 + g] = f2h(sc);
    }
}

// the 8 values [e, e + 8) of row (j, head h)
inline void q4kv_load8(device const Q4KV* d, int isv, int j, int h, int e, thread float* out) {
    if (d->r8 > 0 && d->tag[j % d->r8] == j) {
        long row = (long)(j % d->r8) * d->nkv + h;
        float sc = h2f(d->s8[isv][row * 8 + (e >> 5)]);
        device const char* q = d->q8[isv] + row * Q4_HD + e;
        for (int i = 0; i < 8; i++) out[i] = (float)q[i] * sc;
    } else {
        long row = (long)j * d->nkv + h;
        float sc = h2f(d->s4[isv][row * 8 + (e >> 5)]);
        device const u8* q = d->q4[isv] + row * (Q4_HD / 2) + (e >> 1);
        for (int i = 0; i < 4; i++) {
            u8 b = q[i];
            out[2 * i] = (float)((int)(b & 0xf) - 8) * sc;
            out[2 * i + 1] = (float)((int)(b >> 4) - 8) * sc;
        }
    }
}

// one K and one V row of the cache, f16 or quantized: the 8 values of lane l at element 8 l
inline void q4kv_row8(device const Q4KV* kq, device const u16* kc, device const u16* vc, int t, int nkv, int kh, uint lane,
                      thread float* kx, thread float* vx) {
    if (kq) {
        q4kv_load8(kq, 0, t, kh, lane * 8, kx);
        q4kv_load8(kq, 1, t, kh, lane * 8, vx);
    } else {
        long o = (long)t * nkv * Q4_HD + kh * Q4_HD + lane * 8;
        for (int i = 0; i < 8; i++) {
            kx[i] = h2f(kc[o + i]);
            vx[i] = h2f(vc[o + i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// IQ3_S: 256 values in 110 bytes: f16 d, 64 low index bytes, 8 bytes of index high bits, 32 sign bytes, 4 bytes of
// 4-bit scales (llama.cpp dequantize_row_iq3_s, quant.rs). Group g of 8 values: sub-block ib = (g % 32) / 4, l = g % 4.
template <typename P32>
inline void deq8_iq3s(device const u8* row, int g, thread float* v, P32 grid) {
    device const u8* b = row + (g >> 5) * 110;
    int ib = (g & 31) >> 2, l = g & 3;
    float d = h2f(ld16(b));
    int sc = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf;
    float db = d * (float)(1 + 2 * sc);
    int h = b[66 + ib];
    u32 g1 = grid[b[2 + 8 * ib + 2 * l] | ((h << (8 - 2 * l)) & 256)];
    u32 g2 = grid[b[2 + 8 * ib + 2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
    u32 s = b[74 + 4 * ib + l];
    for (int j = 0; j < 4; ++j) {
        v[j] = db * (float)((g1 >> (8 * j)) & 0xff) * (((s >> j) & 1) ? -1.0f : 1.0f);
        v[j + 4] = db * (float)((g2 >> (8 * j)) & 0xff) * (((s >> (j + 4)) & 1) ? -1.0f : 1.0f);
    }
}

// the GEMV of kernels.metal (gemv_impl) for IQ3_S: the 512-entry grid copied to threadgroup memory with the input
template <int R>
inline void q4_gemv_iq3s_impl(constant GemvArgs& a, threadgroup float* xs, threadgroup u32* gs, uint2 bid, uint tid,
                              uint nt, uint lane, uint warp, uint nw) {
    int slot = bid.y;
    int mat = a.ids ? a.ids[slot] : 0;
    device const float* xin = a.x + (long)slot * a.x_stride;
    for (int i = tid; i < a.cols; i += nt) xs[i] = xin[i];
    for (int i = tid; i < 512; i += nt) gs[i] = IQ3S_GRID[i];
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
                deq8_iq3s(rowp[k], g, v, (threadgroup const u32*)gs);
                acc[k] += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            }
        }
        for (int k = 0; k < R; ++k) {
            float t = simd_sum(acc[k]);
            if (lane == 0 && r0 + k < r_end) a.y[(long)slot * a.y_stride + r0 + k] = t;
        }
    }
}
#define Q4_GEMV_IQ3S(NAME, R)                                                                                  \
    kernel void NAME(constant GemvArgs& a [[buffer(0)]], threadgroup float* xs [[threadgroup(0)]],             \
                     uint2 bid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]], \
                     uint2 nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],            \
                     uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {   \
        threadgroup u32 gs[512];                                                                               \
        q4_gemv_iq3s_impl<R>(a, xs, gs, bid, tid.x, nt.x, lane, warp, nw);                                     \
    }
Q4_GEMV_IQ3S(gemv_iq3_s, 1)
Q4_GEMV_IQ3S(gemv_iq3_s_r2, 2)
Q4_GEMV_IQ3S(gemv_iq3_s_r4, 4)

// GEMV with the input read from device memory: for the rows too wide for the threadgroup copy (the 8192 columns of
// the hyper-connection down matrices: 32 KB, the whole threadgroup memory). One simdgroup per row, rpc rows per
// threadgroup, the same order of the sums as gemv_impl with R = 1.
template <int T>
inline void q4_deq8(device const u8* row, int g, thread float* v) {
    if (T == T_IQ3_S) deq8_iq3s(row, g, v, IQ3S_GRID);
    else deq8c<T>(row, g, v);
}
template <int T>
inline void q4_gemvd_impl(constant GemvArgs& a, uint2 bid, uint lane, uint warp, uint nw) {
    int slot = bid.y;
    int mat = a.ids ? a.ids[slot] : 0;
    device const float* xin = a.x + (long)slot * a.x_stride;
    int G = a.cols >> 3;
    int r_end = min(a.rows, (int)(bid.x + 1) * a.rpc);
    device const u8* base = expert_w(a.W, a.mat_stride, mat);
    for (int r = bid.x * a.rpc + warp; r < r_end; r += nw) {
        device const u8* rowp = base + (long)r * a.row_bytes;
        float acc = 0.0f;
        for (int g = lane; g < G; g += 32) {
            device const float4* xp = (device const float4*)(xin + g * 8);
            float4 p = xp[0], c = xp[1];
            float v[8];
            q4_deq8<T>(rowp, g, v);
            acc += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
        }
        float t = simd_sum(acc);
        if (lane == 0) a.y[(long)slot * a.y_stride + r] = t;
    }
}
#define Q4_GEMVD(NAME, T)                                                                                    \
    kernel void NAME(constant GemvArgs& a [[buffer(0)]], uint2 bid [[threadgroup_position_in_grid]],        \
                     uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]], \
                     uint nw [[simdgroups_per_threadgroup]]) {                                              \
        q4_gemvd_impl<T>(a, bid, lane, warp, nw);                                                            \
    }
Q4_GEMVD(gemvd_f32, T_F32)
Q4_GEMVD(gemvd_f16, T_F16)
Q4_GEMVD(gemvd_bf16, T_BF16)
Q4_GEMVD(gemvd_q8_0, T_Q8_0)
Q4_GEMVD(gemvd_q4_k, T_Q4_K)
Q4_GEMVD(gemvd_q5_k, T_Q5_K)
Q4_GEMVD(gemvd_q6_k, T_Q6_K)
Q4_GEMVD(gemvd_iq3_xxs, T_IQ3_XXS)
Q4_GEMVD(gemvd_iq4_nl, T_IQ4_NL)
Q4_GEMVD(gemvd_iq4_xs, T_IQ4_XS)
Q4_GEMVD(gemvd_iq3_s, T_IQ3_S)

// ---------------------------------------------------------------------------------------------------------
// token embedding: the row of `tok` copied into every one of the hc streams (forward: res = hc copies of emb)
// p: the step's parameters in GPU memory, [pos, token] (written before each token, so that the recorded token
// replays unchanged)
struct Q4EmbedArgs { device const u8* W; int row_bytes; int type; device const int* p; device float* res; int d; int hc; };
kernel void q4_embed(constant Q4EmbedArgs& a [[buffer(0)]], TG_ARGS) {
    device const u8* row = a.W + (long)a.p[1] * a.row_bytes;
    for (int g = tid; g < a.d / 8; g += nt) {
        float v[8];
        deq8_any(a.type, row, g, v);
        for (int s = 0; s < a.hc; s++)
            for (int j = 0; j < 8; j++) a.res[s * a.d + g * 8 + j] = v[j];
    }
}

// grouped_norm: rms norm over each block of n (one threadgroup per block), times w (the full length; 0: no weight)
struct Q4NormArgs { device const float* x; device const float* w; device float* y; int n; float eps; };
kernel void q4_gnorm(constant Q4NormArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    device const float* xb = a.x + (long)bid * a.n;
    float ss = 0.0f;
    for (int i = tid; i < a.n; i += nt) ss += xb[i] * xb[i];
    ss = block_sum(ss, red, lane, sg, nsg);
    float s = rsqrt(ss / (float)a.n + a.eps);
    for (int i = tid; i < a.n; i += nt) {
        long k = (long)bid * a.n + i;
        a.y[k] = xb[i] * s * (a.w ? a.w[k] : 1.0f);
    }
}

// hc_mix, after lo = down_inject . xn: lo /= hc, then silu on the first n_lo values (the rest are the inject weights)
struct Q4HcLoArgs { device float* lo; int n_lo; int n; float inv_hc; };
kernel void q4_hc_lo(constant Q4HcLoArgs& a [[buffer(0)]], TG_ARGS) {
    for (int i = tid; i < a.n; i += nt) {
        float v = a.lo[i] * a.inv_hc;
        a.lo[i] = i < a.n_lo ? q4_silu(v) : v;
    }
}

// hc_mix: mixed = mean over the streams of xn_s * sigmoid(gate_s)
struct Q4HcMixedArgs { device const float* xn; device const float* gate; device float* out; int d; int hc; };
kernel void q4_hc_mixed(constant Q4HcMixedArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.d) return;
    float acc = 0.0f;
    for (int s = 0; s < a.hc; s++) acc += a.xn[s * a.d + i] * q4_sigm(a.gate[s * a.d + i]);
    a.out[i] = acc / (float)a.hc;
}

// hc_combine: res_s += y * 2 sigmoid(w_s)
struct Q4HcCombineArgs { device float* res; device const float* y; device const float* w; int d; int hc; };
kernel void q4_hc_combine(constant Q4HcCombineArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.d) return;
    float v = a.y[i];
    for (int s = 0; s < a.hc; s++) a.res[s * a.d + i] += v * (2.0f * q4_sigm(a.w[s]));
}

// linear_attn, causal conv of width K over [history | this token], then silu; hist: [K-1][C], oldest first
struct Q4GdnConvArgs { device const float* qkv; device const float* w; device float* hist; device float* mixed; int C; int K; };
kernel void q4_gdn_conv(constant Q4GdnConvArgs& a [[buffer(0)]], uint ch [[thread_position_in_grid]]) {
    if ((int)ch >= a.C) return;
    int C = a.C, K = a.K;
    float x = a.qkv[ch];
    float acc = a.w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) acc += a.w[ch * K + k] * a.hist[k * C + ch];
    a.mixed[ch] = q4_silu(acc);
    for (int k = 0; k < K - 2; k++) a.hist[k * C + ch] = a.hist[(k + 1) * C + ch];
    a.hist[(K - 2) * C + ch] = x;
}

// linear_attn, one threadgroup of Q4_DS threads per value head: l2 norm of q and k, the delta rule on the state, the
// output and its gated rms norm. S: [v_heads][i][j] = S[i][j] of the reference (thread j owns column j).
// mixed = [q (kh*DS) | k (kh*DS) | v (vh*DS)], ba = [beta (vh) | alpha (vh)], z: [vh*DS]
struct Q4GdnStepArgs {
    device const float* mixed; device const float* ba; device const float* z; device const float* A;
    device const float* dt_bias; device const float* norm_w; device float* S; device float* o; int kh; int vh; float eps;
};
kernel void q4_gdn_step(constant Q4GdnStepArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float qs[Q4_DS], ks[Q4_DS];
    int hv = bid, j = tid, hk = hv % a.kh;
    int nk = a.kh * Q4_DS;
    float q = a.mixed[hk * Q4_DS + j], k = a.mixed[nk + hk * Q4_DS + j], v = a.mixed[2 * nk + hv * Q4_DS + j];
    const float n = (float)Q4_DS;
    // l2_norm: x / sqrt(mean(x^2) + eps/n) / sqrt(n)
    float sq = block_sum(q * q, red, lane, sg, nsg);
    float sk = block_sum(k * k, red, lane, sg, nsg);
    q *= rsqrt(sq / n + a.eps / n) * rsqrt(n);
    k *= rsqrt(sk / n + a.eps / n) * rsqrt(n);
    qs[j] = q;
    ks[j] = k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta = q4_sigm(a.ba[hv]);
    float al = a.ba[a.vh + hv] + a.dt_bias[hv];
    float g = (al > 20.0f ? al : log(1.0f + exp(al))) * a.A[hv];
    float decay = exp(g);
    device float* Sh = a.S + (long)hv * Q4_DS * Q4_DS;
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
    out *= rsqrt(n);
    float so = block_sum(out * out, red, lane, sg, nsg);
    out = out * rsqrt(so / n + a.eps) * a.norm_w[j] * q4_sigm(a.z[hv * Q4_DS + j]);
    a.o[hv * Q4_DS + j] = out;
}

// NEOX rotation of the first n_rot dims of xs (pairs i, i + n_rot/2) at position pos; thread t returns element t
inline float q4_rope(threadgroup const float* xs, int t, int n_rot, float base, int pos) {
    if (t >= n_rot) return xs[t];
    int half_ = n_rot / 2, i = t < half_ ? t : t - half_;
    float theta = (float)pos * pow(base, -2.0f * (float)i / (float)n_rot);
    float cs;
    float sn = sincos(theta, cs);
    return t < half_ ? xs[t] * cs - xs[t + half_] * sn : xs[t - half_] * sn + xs[t] * cs;
}

// full_attn: threadgroups [0, nh) the query heads (rms norm, q_norm, rope; the gate half copied out), [nh, nh+nkv) the
// key heads (rms norm, k_norm, rope) written with V to the f16 cache at pos. qg: [nh][q | gate] of Q4_HD each.
struct Q4QkPostArgs {
    device const float* qg; device const float* kk; device const float* vv; device const float* qn; device const float* kn;
    device float* q; device float* gate; device u16* kc; device u16* vc; device const int* p; int nh; int nkv; int n_rot;
    float base; float eps; device const float* kr; device float* kraw; int id; device const Q4KV* kq;
};
kernel void q4_qk_post(constant Q4QkPostArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float xs[Q4_HD];
    int b = bid, t = tid, pos = a.p[0];
    // the raw indexer key of this token to its row
    if (b == 0 && t < a.id) a.kraw[(long)pos * a.id + t] = a.kr[t];
    bool isq = b < a.nh;
    int h = isq ? b : b - a.nh;
    float x = isq ? a.qg[h * 2 * Q4_HD + t] : a.kk[h * Q4_HD + t];
    float ss = block_sum(x * x, red, lane, sg, nsg);
    xs[t] = x * rsqrt(ss / (float)Q4_HD + a.eps) * (isq ? a.qn[t] : a.kn[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = q4_rope(xs, t, a.n_rot, a.base, pos);
    if (isq) {
        a.q[h * Q4_HD + t] = r;
        a.gate[h * Q4_HD + t] = a.qg[h * 2 * Q4_HD + Q4_HD + t];
    } else if (a.kq) {
        q4kv_store(a.kq, 0, pos, h, r, t);
        q4kv_store(a.kq, 1, pos, h, a.vv[h * Q4_HD + t], t);
        if (h == 0 && t == 0 && a.kq->r8 > 0) a.kq->tag[pos % a.kq->r8] = pos;
    } else {
        long o = (long)pos * a.nkv * Q4_HD + h * Q4_HD + t;
        a.kc[o] = f2h(r);
        a.vc[o] = f2h(a.vv[h * Q4_HD + t]);
    }
}

// qsa_cells, pooled key of block b: mean of its bs raw keys, rms norm, k_norm, rope at the block's first member
// (only when the token completes a block). One threadgroup of 128 threads (id <= 128).
struct Q4QsaPoolArgs { device const float* kraw; device const float* kn; device float* pooled; device const int* p; int bs; int id; int n_rot; float base; float eps; };
kernel void q4_qsa_pool(constant Q4QsaPoolArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float xs[128];
    int t = tid, id = a.id, pos = a.p[0];
    if ((pos + 1) % a.bs != 0) return;
    int blk = (pos + 1) / a.bs - 1;
    float m = 0.0f;
    if (t < id) {
        for (int i = 0; i < a.bs; i++) m += a.kraw[(long)(blk * a.bs + i) * id + t];
        m /= (float)a.bs;
    }
    float ss = block_sum(t < id ? m * m : 0.0f, red, lane, sg, nsg);
    if (t < id) xs[t] = m * rsqrt(ss / (float)id + a.eps) * a.kn[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < id) a.pooled[(long)blk * id + t] = q4_rope(xs, t, a.n_rot, a.base, blk * a.bs);
}

// qsa_cells, block scores: sum over the indexer heads of relu(q_h . k_b) / sqrt(id). Every threadgroup first
// normalizes and rotates the query heads (qv: [nhi][id]) in threadgroup memory; then one simdgroup per block, the
// threadgroups striding over the blocks. Nothing while every block is kept (nb <= keep, or dense). 256 threads,
// nhi <= 4, id <= 128.
struct Q4QsaScoreArgs {
    device const float* qv; device const float* qn; device const float* pooled; device float* score; device const int* p;
    int keep; int bs; int dense; int nhi; int id; int n_rot; float base; float eps;
};
kernel void q4_qsa_score(constant Q4QsaScoreArgs& a [[buffer(0)]], TG_ARGS, uint ng [[threadgroups_per_grid]]) {
    threadgroup float qs[4 * 128];
    threadgroup float raw[4 * 128];
    threadgroup float ssq[4];
    int t = tid, w = sg, id = a.id, nhi = a.nhi, pos = a.p[0];
    int nb = (pos + 1) / a.bs;
    if (a.dense || nb <= a.keep) return;
    for (int i = t; i < nhi * id; i += nt) raw[i] = a.qv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w < nhi) {
        float s = 0.0f;
        for (int i = lane; i < id; i += 32) s += raw[w * id + i] * raw[w * id + i];
        s = simd_sum(s);
        if (lane == 0) ssq[w] = rsqrt(s / (float)id + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < nhi * id; i += nt) raw[i] *= ssq[i / id] * a.qn[i % id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < nhi * id; i += nt) qs[i] = q4_rope(raw + (i / id) * id, i % id, a.n_rot, a.base, pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = bid * nsg + w; b < nb; b += ng * nsg) {
        device const float* kb = a.pooled + (long)b * id;
        float tot = 0.0f;
        for (int h = 0; h < nhi; h++) {
            float s = 0.0f;
            for (int i = lane; i < id; i += 32) s += qs[h * id + i] * kb[i];
            s = simd_sum(s);
            tot += fmax(s, 0.0f);
        }
        if (lane == 0) a.score[b] = tot * rsqrt((float)id);
    }
}

// full_attn over the cells (cells = 0: cells 0 .. ncells-1), one threadgroup of 8 simdgroups per query head, online
// softmax per simdgroup, merged at the end; the output is gated by sigmoid(gate). Lane l holds dims [8l, 8l + 8).
struct Q4AttnArgs {
    device const float* q; device const float* gate; device const u16* kc; device const u16* vc; device const int* cells_p;
    device const int* meta; device float* out; int nh; int nkv; float scale; device const Q4KV* kq;
};
kernel void q4_attn(constant Q4AttnArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float sm[8], sl[8];
    threadgroup float sacc[8][Q4_HD];
    int h = bid, w = sg;
    int ncells = a.meta[0];
    device const int* cells = a.meta[1] ? a.cells_p : (device const int*)0;
    int kh = h / (a.nh / a.nkv);
    float qv[8], acc[8];
    for (int i = 0; i < 8; i++) {
        qv[i] = a.q[h * Q4_HD + lane * 8 + i];
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (int j = w; j < ncells; j += 8) {
        int t = cells ? cells[j] : j;
        float kx[8], vx[8];
        q4kv_row8(a.kq, a.kc, a.vc, t, a.nkv, kh, lane, kx, vx);
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += qv[i] * kx[i];
        s = simd_sum(s) * a.scale;
        float mn = fmax(m, s);
        float c = exp(m - mn), e = exp(s - mn);
        l = l * c + e;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * c + e * vx[i];
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
    for (int i = 0; i < 8; i++) sacc[w][lane * 8 + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int d = tid;  // 256 threads = Q4_HD dims
    float M = -1e30f;
    for (int i = 0; i < 8; i++) M = fmax(M, sm[i]);
    float L = 0.0f, acc_d = 0.0f;
    for (int i = 0; i < 8; i++) {
        float c = sl[i] > 0.0f ? exp(sm[i] - M) : 0.0f;
        L += sl[i] * c;
        acc_d += sacc[i][d] * c;
    }
    a.out[h * Q4_HD + d] = acc_d / L * q4_sigm(a.gate[h * Q4_HD + d]);
}

// moe: softmax over the n router logits, the top k (ties: lower index first), weights p / max(sum of top p, 2^-14).
// One threadgroup of n threads (n <= 1024, a multiple of 32), k <= 64.
struct Q4TopkArgs { device const float* logits; int n; int k; device int* ids; device float* w; };
kernel void q4_topk(constant Q4TopkArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup float tops[64];
    int t = tid, wid = sg, nw = nsg, n = a.n;
    float x = t < n ? a.logits[t] : -1e30f;
    float mx = simd_max(x);
    if (lane == 0) bv[wid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = -1e30f;
    for (int i = 0; i < nw; i++) mx = fmax(mx, bv[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = t < n ? exp(x - mx) : 0.0f;
    float z = block_sum(e, red, lane, sg, nsg);
    float p = e / z;
    float cur = t < n ? p : -1.0f;
    float sum = 0.0f;
    for (int r = 0; r < a.k; r++) {
        float v = cur;
        int ix = t;
        for (ushort o = 16; o > 0; o >>= 1) {
            float v2 = simd_shuffle_xor(v, o);
            int i2 = simd_shuffle_xor(ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) {
                v = v2;
                ix = i2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            bv[wid] = v;
            bi[wid] = ix;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bvv = bv[0];
        int bii = bi[0];
        for (int i = 1; i < nw; i++)
            if (bv[i] > bvv || (bv[i] == bvv && bi[i] < bii)) {
                bvv = bv[i];
                bii = bi[i];
            }
        if (t == 0) {
            a.ids[r] = bii;
            tops[r] = bvv;
        }
        sum += bvv;
        if (t == bii) cur = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < a.k) a.w[t] = tops[t] / fmax(sum, 6.103515625e-5f);
}

// h = silu(g) * u
struct Q4SwigluArgs { device const float* g; device const float* u; device float* h; int n; };
kernel void q4_swiglu(constant Q4SwigluArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < a.n) a.h[i] = q4_silu(a.g[i]) * a.u[i];
}

// moe output: the weighted experts plus the shared expert gated by sigmoid(sg)
struct Q4MoeOutArgs { device const float* yd; device const float* w; device const float* ys; device const float* sg; device float* out; int d; int k; };
kernel void q4_moe_out(constant Q4MoeOutArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.d) return;
    float acc = 0.0f;
    for (int e = 0; e < a.k; e++) acc += a.w[e] * a.yd[e * a.d + i];
    a.out[i] = acc + q4_sigm(a.sg[0]) * a.ys[i];
}

// ple: per stream s, sc = key_s . query_s / sqrt(d), gate g_s = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6)))
struct Q4PleGateArgs { device const float* key; device const float* qry; device float* g; int d; };
kernel void q4_ple_gate(constant Q4PleGateArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    int s = bid, d = a.d;
    float acc = 0.0f;
    for (int i = tid; i < d; i += nt) acc += a.key[s * d + i] * a.qry[s * d + i];
    acc = block_sum(acc, red, lane, sg, nsg);
    if (tid == 0) {
        float sc = acc / sqrt((float)d);
        a.g[s] = q4_sigm(copysign(sqrt(fmax(fabs(sc), 1e-6f)), sc));
    }
}

// ple: gated_s = value * g_s
struct Q4PleGatedArgs { device const float* val; device const float* g; device float* gated; int d; int hc; };
kernel void q4_ple_gated(constant Q4PleGatedArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.d) return;
    for (int s = 0; s < a.hc; s++) a.gated[s * a.d + i] = a.val[i] * a.g[s];
}

// ple: depthwise causal conv dilated by the n-gram size over the normalized inputs, res += gated + silu(conv).
// ring: [hist][C], the normalized input of token t at slot t % hist (zeros before the first token).
struct Q4PleConvArgs {
    device float* res; device const float* gated; device const float* nrm; device const float* w; device float* ring;
    device const int* p; int C; int K; int dil; int hist;
};
kernel void q4_ple_conv(constant Q4PleConvArgs& a [[buffer(0)]], uint ch [[thread_position_in_grid]]) {
    if ((int)ch >= a.C) return;
    int K = a.K, C = a.C, pos = a.p[0];
    float x = a.nrm[ch];
    float acc = a.w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) {
        int t = pos - (K - 1 - k) * a.dil;
        if (t >= 0) acc += a.w[ch * K + k] * a.ring[(long)(t % a.hist) * C + ch];
    }
    a.res[ch] += a.gated[ch] + q4_silu(acc);
    a.ring[(long)(pos % a.hist) * C + ch] = x;
}

// LoRA on the FFN down projections of a layer (qwen4_lora.rs, q4_lora_moe of kernels_qwen4.cu):
// t = sum_e w_e A_{ids[e]} h_e + sigmoid(sg) A_sh h_sh, y += B t. One threadgroup: the r <= 16 dot products, then
// the n_out outputs. eh: [k][ff] the routed experts' swiglu, Aex: [n_expert][r][ff], shh: [ff]. *on == 0: nothing.
struct Q4LoraMoeArgs {
    device const float* eh; device const int* ids; device const float* w; device const float* Aex;
    device const float* shh; device const float* sg; device const float* Ash; device const float* B;
    device float* y; device const float* on; int k; int ff; int r; int n_out;
};
kernel void q4_lora_moe(constant Q4LoraMoeArgs& a [[buffer(0)]], TG_ARGS) {
    if (*a.on == 0.0f) return;
    threadgroup float red[16][32];
    threadgroup float u[16];
    float acc[16];
    for (int j = 0; j < 16; j++) acc[j] = 0.0f;
    float g = q4_sigm(a.sg[0]);
    for (int i = tid; i < a.ff; i += nt) {
        for (int e = 0; e < a.k; e++) {
            float hw = a.w[e] * a.eh[e * a.ff + i];
            device const float* ae = a.Aex + (long)a.ids[e] * a.r * a.ff + i;
            for (int j = 0; j < 16; j++)
                if (j < a.r) acc[j] += ae[(long)j * a.ff] * hw;
        }
        float hs = g * a.shh[i];
        for (int j = 0; j < 16; j++)
            if (j < a.r) acc[j] += a.Ash[(long)j * a.ff + i] * hs;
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
        for (uint q = 0; q < nsg; q++) s += red[tid][q];
        u[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = tid; o < a.n_out; o += nt) {
        float s = 0.0f;
        for (int j = 0; j < a.r; j++) s += a.B[(long)o * a.r + j] * u[j];
        a.y[o] += s;
    }
}

// =============================================================================================================
// Prompt reading in chunks (the `_b` kernels of kernels_qwen4.cu): the same steps over T tokens at once, the token
// in the second grid coordinate where it applies, positions p0 .. p0+T-1. The matrix products are the tiled GEMMs
// of kernels.metal (gemm_impl), plus gemm_iq3_s below; the activations stay f32, so the sums are those of the
// GEMVs up to their order.
// =============================================================================================================
#define TG2_ARGS                                                                                               \
    uint2 bid2 [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],                \
    uint2 nt2 [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],                            \
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],                       \
    uint2 ngrid [[threadgroups_per_grid]]

// gemm_impl of kernels.metal for IQ3_S: the 512-entry grid in threadgroup memory, deq8_iq3s
inline void q4_gemm_iq3s_impl(constant GemmArgs& a, threadgroup float* Xs, threadgroup float* Ws, threadgroup int* arow,
                              threadgroup u32* gs, uint3 bid, uint tid, uint sg) {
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
    for (int i = tid; i < 512; i += 128) gs[i] = IQ3S_GRID[i];
    device const u8* Wm = expert_w(a.W, a.ms, a.alist ? e : 0);
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 eye = simdgroup_float8x8(1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k0 = 0; k0 < a.cols; k0 += GK) {
        for (int gi = tid; gi < GN * (GK / 8); gi += 128) {
            int rr = gi >> 2, gg = gi & 3;
            float v[8];
            int r = r0 + rr;
            if (r < a.rows) deq8_iq3s(Wm + (long)r * a.rb, (k0 >> 3) + gg, v, (threadgroup const u32*)gs);
            else for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            threadgroup float4* dst = (threadgroup float4*)(Ws + rr * GK + gg * 8);
            dst[0] = float4(v[0], v[1], v[2], v[3]);
            dst[1] = float4(v[4], v[5], v[6], v[7]);
        }
        for (int i = tid; i < GM * GK / 4; i += 128) {
            int c = i / (GK / 4), k4 = i % (GK / 4);
            int ar = arow[c];
            ((threadgroup float4*)Xs)[i] = ar >= 0 ? ((device const float4*)(a.X + (long)(ar / a.x_div) * a.cols + k0))[k4]
                                                   : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 part[4][2];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) part[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < GK; kk += 8) {
            simdgroup_float8x8 A[4], B[2];
            for (int i = 0; i < 4; ++i) simdgroup_load(A[i], Xs + i * 8 * GK + kk, GK);
            for (int j = 0; j < 2; ++j) simdgroup_load(B[j], Ws + (sg * 16 + j * 8) * GK + kk, GK, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(part[i][j], A[i], B[j], part[i][j]);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], part[i][j], eye, acc[i][j]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
kernel void gemm_iq3_s(constant GemmArgs& a [[buffer(0)]], uint3 bid [[threadgroup_position_in_grid]],
                       uint3 tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float Xs[GM * GK];
    threadgroup float Ws[GN * GK > GM * GN ? GN * GK : GM * GN];
    threadgroup int arow[GM];
    threadgroup u32 gs[512];
    q4_gemm_iq3s_impl(a, Xs, Ws, arow, gs, bid, tid.x, sg);
}

struct Q4EmbedBArgs { device const u8* W; int row_bytes; int type; device const int* toks; device float* res; int d; int hc; };
kernel void q4_embed_b(constant Q4EmbedBArgs& a [[buffer(0)]], TG_ARGS) {
    device const u8* row = a.W + (long)a.toks[bid] * a.row_bytes;
    device float* r = a.res + (long)bid * a.hc * a.d;
    for (int g = tid; g < a.d / 8; g += nt) {
        float v[8];
        deq8_any(a.type, row, g, v);
        for (int s = 0; s < a.hc; s++)
            for (int j = 0; j < 8; j++) r[s * a.d + g * 8 + j] = v[j];
    }
}

// q4_gnorm over T copies: the weight repeats every wblocks blocks
struct Q4NormBArgs { device const float* x; device const float* w; device float* y; int n; float eps; int wblocks; };
kernel void q4_gnorm_b(constant Q4NormBArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    device const float* xb = a.x + (long)bid * a.n;
    float ss = 0.0f;
    for (int i = tid; i < a.n; i += nt) ss += xb[i] * xb[i];
    ss = block_sum(ss, red, lane, sg, nsg);
    float s = rsqrt(ss / (float)a.n + a.eps);
    int wb = bid % a.wblocks;
    for (int i = tid; i < a.n; i += nt) {
        long k = (long)bid * a.n + i;
        a.y[k] = xb[i] * s * (a.w ? a.w[wb * a.n + i] : 1.0f);
    }
}

// lo [T][n] -> lo2 [T][n_lo] = silu(lo / hc) of the first n_lo; lo keeps the inject weights (divided by hc)
struct Q4HcLoBArgs { device float* lo; device float* lo2; int n_lo; int n; float inv_hc; };
kernel void q4_hc_lo_b(constant Q4HcLoBArgs& a [[buffer(0)]], TG_ARGS) {
    for (int i = tid; i < a.n; i += nt) {
        float v = a.lo[(long)bid * a.n + i] * a.inv_hc;
        if (i < a.n_lo) a.lo2[(long)bid * a.n_lo + i] = q4_silu(v);
        else a.lo[(long)bid * a.n + i] = v;
    }
}

kernel void q4_hc_mixed_b(constant Q4HcMixedArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    int i = bid2.x * nt + tid, t = bid2.y;
    if (i >= a.d) return;
    long o = (long)t * a.hc * a.d;
    float acc = 0.0f;
    for (int s = 0; s < a.hc; s++) acc += a.xn[o + s * a.d + i] * q4_sigm(a.gate[o + s * a.d + i]);
    a.out[(long)t * a.d + i] = acc / (float)a.hc;
}

// res_s += y * 2 sigmoid(w_s), w = lo[t][n_lo ..]
struct Q4HcCombineBArgs { device float* res; device const float* y; device const float* lo; int n; int n_lo; int d; int hc; };
kernel void q4_hc_combine_b(constant Q4HcCombineBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    int i = bid2.x * nt + tid, t = bid2.y;
    if (i >= a.d) return;
    float v = a.y[(long)t * a.d + i];
    device const float* w = a.lo + (long)t * a.n + a.n_lo;
    for (int s = 0; s < a.hc; s++) a.res[(long)t * a.hc * a.d + s * a.d + i] += v * (2.0f * q4_sigm(w[s]));
}

// causal conv over the chunk: x [T][x_stride] (the first C channels), hist [K-1][C] updated, mixed [T][C]
struct Q4GdnConvBArgs { device const float* x; int x_stride; device const float* w; device float* hist; device float* mixed; int C; int K; int T; };
kernel void q4_gdn_conv_b(constant Q4GdnConvBArgs& a [[buffer(0)]], uint ch [[thread_position_in_grid]]) {
    if ((int)ch >= a.C) return;
    int C = a.C, K = a.K;
    float h[8];
    for (int k = 0; k < K - 1; k++) h[k] = a.hist[k * C + ch];
    for (int t = 0; t < a.T; t++) {
        float xv = a.x[(long)t * a.x_stride + ch];
        float acc = a.w[ch * K + K - 1] * xv;
        for (int k = 0; k < K - 1; k++) acc += a.w[ch * K + k] * h[k];
        a.mixed[(long)t * C + ch] = q4_silu(acc);
        for (int k = 0; k < K - 2; k++) h[k] = h[k + 1];
        h[K - 2] = xv;
    }
    for (int k = 0; k < K - 1; k++) a.hist[k * C + ch] = h[k];
}

// the delta rule over the chunk, one threadgroup of Q4_DS threads per value head, the state column of thread j in
// registers (as q4_gdn_step per token). mixed [T][C], ba [T][2vh], qkvz [T][qs] with z at z_off, o [T][vh*DS]
struct Q4GdnScanArgs {
    device const float* mixed; int C; device const float* ba; device const float* qkvz; int qs; int z_off;
    device const float* A; device const float* dt_bias; device const float* norm_w; device float* S; device float* o;
    int kh; int vh; float eps; int T;
};
kernel void q4_gdn_scan(constant Q4GdnScanArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float qs_[Q4_DS], ks_[Q4_DS];
    int hv = bid, j = tid, hk = hv % a.kh;
    int nk = a.kh * Q4_DS;
    const float n = (float)Q4_DS;
    device float* Sh = a.S + (long)hv * Q4_DS * Q4_DS;
    float s[Q4_DS];
    for (int i = 0; i < Q4_DS; i++) s[i] = Sh[i * Q4_DS + j];
    float Ah = a.A[hv], dtb = a.dt_bias[hv], nw = a.norm_w[j];
    for (int t = 0; t < a.T; t++) {
        device const float* m = a.mixed + (long)t * a.C;
        float q = m[hk * Q4_DS + j], k = m[nk + hk * Q4_DS + j], v = m[2 * nk + hv * Q4_DS + j];
        float sq = block_sum(q * q, red, lane, sg, nsg);
        float sk = block_sum(k * k, red, lane, sg, nsg);
        q *= rsqrt(sq / n + a.eps / n) * rsqrt(n);
        k *= rsqrt(sk / n + a.eps / n) * rsqrt(n);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs_[j] = q;
        ks_[j] = k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* bat = a.ba + (long)t * 2 * a.vh;
        float beta = q4_sigm(bat[hv]);
        float al = bat[a.vh + hv] + dtb;
        float decay = exp((al > 20.0f ? al : log(1.0f + exp(al))) * Ah);
        float kd = 0.0f;
        for (int i = 0; i < Q4_DS; i++) {
            s[i] *= decay;
            kd += s[i] * ks_[i];
        }
        float delta = (v - kd) * beta;
        float out = 0.0f;
        for (int i = 0; i < Q4_DS; i++) {
            s[i] += ks_[i] * delta;
            out += s[i] * qs_[i];
        }
        out *= rsqrt(n);
        float so = block_sum(out * out, red, lane, sg, nsg);
        out = out * rsqrt(so / n + a.eps) * nw * q4_sigm(a.qkvz[(long)t * a.qs + a.z_off + hv * Q4_DS + j]);
        a.o[(long)t * a.vh * Q4_DS + hv * Q4_DS + j] = out;
    }
    for (int i = 0; i < Q4_DS; i++) Sh[i * Q4_DS + j] = s[i];
}

// q4_qk_post over the chunk: grid (nh + nkv, T); also the raw indexer key of each token to its row
struct Q4QkPostBArgs {
    device const float* qg; device const float* kk; device const float* vv; device const float* qn; device const float* kn;
    device float* q; device float* gate; device u16* kc; device u16* vc; int p0; int nh; int nkv; int n_rot; float base;
    float eps; device const float* kr; device float* kraw; int id; device const Q4KV* kq;
};
kernel void q4_qk_post_b(constant Q4QkPostBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float red[32];
    threadgroup float xs[Q4_HD];
    int b = bid2.x, t = tid, tk = bid2.y, pos = a.p0 + tk;
    int nh = a.nh, nkv = a.nkv;
    if (b == 0 && t < (uint)a.id) a.kraw[(long)pos * a.id + t] = a.kr[(long)tk * a.id + t];
    bool isq = b < nh;
    int h = isq ? b : b - nh;
    float x = isq ? a.qg[(long)tk * nh * 2 * Q4_HD + h * 2 * Q4_HD + t] : a.kk[(long)tk * nkv * Q4_HD + h * Q4_HD + t];
    float ss = block_sum(x * x, red, lane, sg, nsg);
    xs[t] = x * rsqrt(ss / (float)Q4_HD + a.eps) * (isq ? a.qn[t] : a.kn[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = q4_rope(xs, t, a.n_rot, a.base, pos);
    if (isq) {
        a.q[(long)tk * nh * Q4_HD + h * Q4_HD + t] = r;
        a.gate[(long)tk * nh * Q4_HD + h * Q4_HD + t] = a.qg[(long)tk * nh * 2 * Q4_HD + h * 2 * Q4_HD + Q4_HD + t];
    } else if (a.kq) {
        q4kv_store(a.kq, 0, pos, h, r, t);
        q4kv_store(a.kq, 1, pos, h, a.vv[(long)tk * nkv * Q4_HD + h * Q4_HD + t], t);
        if (h == 0 && t == 0 && a.kq->r8 > 0) a.kq->tag[pos % a.kq->r8] = pos;
    } else {
        long o = (long)pos * nkv * Q4_HD + h * Q4_HD + t;
        a.kc[o] = f2h(r);
        a.vc[o] = f2h(a.vv[(long)tk * nkv * Q4_HD + h * Q4_HD + t]);
    }
}

// pooled keys of the blocks the chunk completes: grid T, threadgroup t when position p0+t ends a block
struct Q4QsaPoolBArgs { device const float* kraw; device const float* kn; device float* pooled; int p0; int bs; int id; int n_rot; float base; float eps; };
kernel void q4_qsa_pool_b(constant Q4QsaPoolBArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float xs[128];
    int t = tid, pos = a.p0 + (int)bid, id = a.id;
    if ((pos + 1) % a.bs != 0) return;
    int b = (pos + 1) / a.bs - 1;
    float m = 0.0f;
    if (t < id) {
        for (int i = 0; i < a.bs; i++) m += a.kraw[(long)(b * a.bs + i) * id + t];
        m /= (float)a.bs;
    }
    float ss = block_sum(t < id ? m * m : 0.0f, red, lane, sg, nsg);
    if (t < id) xs[t] = m * rsqrt(ss / (float)id + a.eps) * a.kn[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < id) a.pooled[(long)b * id + t] = q4_rope(xs, t, a.n_rot, a.base, b * a.bs);
}

// block scores of every query of the chunk: grid (G, T), score [T][nbmax]
struct Q4QsaScoreBArgs {
    device const float* qv; device const float* qn; device const float* pooled; device float* score; int nbmax; int p0;
    int keep; int bs; int nhi; int id; int n_rot; float base; float eps;
};
kernel void q4_qsa_score_b(constant Q4QsaScoreBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float qs[4 * 128];
    threadgroup float raw[4 * 128];
    threadgroup float ssq[4];
    int t = tid, w = sg, tk = bid2.y, pos = a.p0 + tk, id = a.id, nhi = a.nhi;
    int nb = (pos + 1) / a.bs;
    if (nb <= a.keep) return;
    device const float* qvt = a.qv + (long)tk * nhi * id;
    device float* sc = a.score + (long)tk * a.nbmax;
    for (int i = t; i < nhi * id; i += nt) raw[i] = qvt[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w < nhi) {
        float s = 0.0f;
        for (int i = lane; i < id; i += 32) s += raw[w * id + i] * raw[w * id + i];
        s = simd_sum(s);
        if (lane == 0) ssq[w] = rsqrt(s / (float)id + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < nhi * id; i += nt) raw[i] *= ssq[i / id] * a.qn[i % id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < nhi * id; i += nt) qs[i] = q4_rope(raw + (i / id) * id, i % id, a.n_rot, a.base, pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = bid2.x * nsg + w; b < nb; b += ngrid.x * nsg) {
        device const float* kb = a.pooled + (long)b * id;
        float tot = 0.0f;
        for (int h = 0; h < nhi; h++) {
            float s = 0.0f;
            for (int i = lane; i < id; i += 32) s += qs[h * id + i] * kb[i];
            s = simd_sum(s);
            tot += fmax(s, 0.0f);
        }
        if (lane == 0) sc[b] = tot * rsqrt((float)id);
    }
}

// number of the n values >= v, over the whole threadgroup (red: one int per simdgroup)
inline int q4_count_ge(device const uint* x, int n, uint v, threadgroup int* red, uint tid, uint nt, uint lane, uint sg, uint nsg) {
    int c = 0;
    for (int i = tid; i < n; i += nt) c += x[i] >= v;
    c = simd_sum(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sg] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tot = 0;
    for (uint w = 0; w < nsg; w++) tot += red[w];
    return tot;
}

// qsa_cells, the selection of one query (the reference's sort: score descending, ties lower block first): the keep
// highest-scoring complete blocks in ascending order, then the tail; meta = [cells, cells used (0: every cell
// 0..pos)]. One threadgroup of 1024 threads. The scores are sums of relus, so their bits order as unsigned
// integers: the threshold (the keep-th largest score) is found bit by bit, then the blocks are listed with a scan.
inline void q4_qsa_select_one(device const float* score, int pos, int keep, int bs, int dense, device int* cells,
                              device int* meta, threadgroup int* red, threadgroup int* scan, threadgroup int* base,
                              uint t, uint nt, uint lane, uint sg, uint nsg) {
    int nb = (pos + 1) / bs;
    if (dense || nb <= keep) {
        if (t == 0) {
            meta[0] = pos + 1;
            meta[1] = 0;
        }
        return;
    }
    device const uint* x = (device const uint*)score;
    uint thr = 0;
    for (int bit = 31; bit >= 0; bit--) {
        uint cand = thr | (1u << bit);
        if (q4_count_ge(x, nb, cand, red, t, nt, lane, sg, nsg) >= keep) thr = cand;
    }
    int greater = thr == 0xffffffffu ? 0 : q4_count_ge(x, nb, thr + 1, red, t, nt, lane, sg, nsg);
    int need_eq = keep - greater;
    if (t == 0) {
        base[0] = 0;
        base[1] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + t;
        uint v = b < nb ? x[b] : 0u;
        int eq = b < nb && v == thr;
        scan[t] = eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 1; o < 1024; o <<= 1) {
            int av = t >= o ? scan[t - o] : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scan[t] += av;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int eq_rank = base[1] + scan[t] - eq;
        int sel = b < nb && (v > thr || (eq && eq_rank < need_eq));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 1023) base[1] += scan[1023];
        scan[t] = sel;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint o = 1; o < 1024; o <<= 1) {
            int av = t >= o ? scan[t - o] : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scan[t] += av;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sel) {
            int r = base[0] + scan[t] - 1;
            for (int j = 0; j < bs; j++) cells[r * bs + j] = b * bs + j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 1023) base[0] += scan[1023];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int tail0 = nb * bs, n = keep * bs;
    for (int i = t; tail0 + i <= pos; i += nt) cells[n + i] = tail0 + i;
    if (t == 0) {
        meta[0] = n + (pos + 1 - tail0);
        meta[1] = 1;
    }
}

struct Q4QsaSelectBArgs { device const float* score; int nbmax; int p0; int keep; int bs; int dense; device int* cells; int cstride; device int* meta; };
kernel void q4_qsa_select_b(constant Q4QsaSelectBArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup int red[32];
    threadgroup int scan[1024];
    threadgroup int base[2];
    int tk = bid;
    q4_qsa_select_one(a.score + (long)tk * a.nbmax, a.p0 + tk, a.keep, a.bs, a.dense, a.cells + (long)tk * a.cstride,
                      a.meta + 2 * tk, red, scan, base, tid, nt, lane, sg, nsg);
}

// the selection of the token being decoded (position p[0]): cells, meta [2]
struct Q4QsaSelectArgs { device const float* score; device const int* p; int keep; int bs; int dense; device int* cells; device int* meta; };
kernel void q4_qsa_select(constant Q4QsaSelectArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup int red[32];
    threadgroup int scan[1024];
    threadgroup int base[2];
    q4_qsa_select_one(a.score, a.p[0], a.keep, a.bs, a.dense, a.cells, a.meta, red, scan, base, tid, nt, lane, sg, nsg);
}

// attention of every query of the chunk: grid (nh, T), as q4_attn
struct Q4AttnBArgs {
    device const float* q; device const float* gate; device const u16* kc; device const u16* vc; device const int* cells;
    int cstride; device const int* meta; device float* out; int nh; int nkv; float scale; device const Q4KV* kq;
};
kernel void q4_attn_b(constant Q4AttnBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float sm[8], sl[8];
    threadgroup float sacc[8][Q4_HD];
    int h = bid2.x, tk = bid2.y, w = sg;
    int ncells = a.meta[2 * tk];
    device const int* cells = a.meta[2 * tk + 1] ? a.cells + (long)tk * a.cstride : (device const int*)0;
    int kh = h / (a.nh / a.nkv);
    device const float* qt = a.q + (long)tk * a.nh * Q4_HD;
    float qv[8], acc[8];
    for (int i = 0; i < 8; i++) {
        qv[i] = qt[h * Q4_HD + lane * 8 + i];
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (int j = w; j < ncells; j += 8) {
        int c = cells ? cells[j] : j;
        float kx[8], vx[8];
        q4kv_row8(a.kq, a.kc, a.vc, c, a.nkv, kh, lane, kx, vx);
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += qv[i] * kx[i];
        s = simd_sum(s) * a.scale;
        float mn = fmax(m, s);
        float cc = exp(m - mn), e = exp(s - mn);
        l = l * cc + e;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * cc + e * vx[i];
        m = mn;
    }
    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
    for (int i = 0; i < 8; i++) sacc[w][lane * 8 + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int d = tid;
    float M = -1e30f;
    for (int i = 0; i < 8; i++) M = fmax(M, sm[i]);
    float L = 0.0f, av = 0.0f;
    for (int i = 0; i < 8; i++) {
        float c = sl[i] > 0.0f ? exp(sm[i] - M) : 0.0f;
        L += sl[i] * c;
        av += sacc[i][d] * c;
    }
    long oo = (long)tk * a.nh * Q4_HD + h * Q4_HD + d;
    a.out[oo] = av / L * q4_sigm(a.gate[oo]);
}

// q4_topk per token: grid T, ids/w [T][k] (the body of q4_topk on row bid)
kernel void q4_topk_b(constant Q4TopkArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float bv[32];
    threadgroup int bi[32];
    threadgroup float tops[64];
    int row = bid;
    device const float* logits = a.logits + (long)row * a.n;
    device int* ids = a.ids + row * a.k;
    device float* wo = a.w + row * a.k;
    int t = tid, wid = sg, nw = nsg, n = a.n;
    float x = t < n ? logits[t] : -1e30f;
    float mx = simd_max(x);
    if (lane == 0) bv[wid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = -1e30f;
    for (int i = 0; i < nw; i++) mx = fmax(mx, bv[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = t < n ? exp(x - mx) : 0.0f;
    float z = block_sum(e, red, lane, sg, nsg);
    float p = e / z;
    float cur = t < n ? p : -1.0f;
    float sum = 0.0f;
    for (int r = 0; r < a.k; r++) {
        float v = cur;
        int ix = t;
        for (ushort o = 16; o > 0; o >>= 1) {
            float v2 = simd_shuffle_xor(v, o);
            int i2 = simd_shuffle_xor(ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) {
                v = v2;
                ix = i2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            bv[wid] = v;
            bi[wid] = ix;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < a.k) wo[t] = tops[t] / fmax(sum, 6.103515625e-5f);
}

// moe output over the chunk: grid (d/256, T); yd [T*k][d], w [T][k], ys [T][d], sg [T]
kernel void q4_moe_out_b(constant Q4MoeOutArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    int i = bid2.x * nt + tid, t = bid2.y;
    if (i >= a.d) return;
    float acc = 0.0f;
    for (int e = 0; e < a.k; e++) acc += a.w[t * a.k + e] * a.yd[((long)t * a.k + e) * a.d + i];
    a.out[(long)t * a.d + i] = acc + q4_sigm(a.sg[t]) * a.ys[(long)t * a.d + i];
}

// ple over the chunk
struct Q4PleGateBArgs { device const float* key; device const float* qry; device float* g; int d; int hc; };
kernel void q4_ple_gate_b(constant Q4PleGateBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float red[32];
    int s = bid2.x, t = bid2.y, d = a.d;
    long o = (long)t * a.hc * d + (long)s * d;
    float acc = 0.0f;
    for (int i = tid; i < d; i += nt) acc += a.key[o + i] * a.qry[o + i];
    acc = block_sum(acc, red, lane, sg, nsg);
    if (tid == 0) {
        float sc = acc / sqrt((float)d);
        a.g[t * a.hc + s] = q4_sigm(copysign(sqrt(fmax(fabs(sc), 1e-6f)), sc));
    }
}

kernel void q4_ple_gated_b(constant Q4PleGatedArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    int i = bid2.x * nt + tid, t = bid2.y;
    if (i >= a.d) return;
    for (int s = 0; s < a.hc; s++) a.gated[(long)t * a.hc * a.d + s * a.d + i] = a.val[(long)t * a.d + i] * a.g[t * a.hc + s];
}

// the dilated causal conv over the chunk: inputs before the chunk from the ring, inside it from nrm; ring updated
struct Q4PleConvBArgs {
    device float* res; device const float* gated; device const float* nrm; device const float* w; device float* ring;
    int p0; int C; int K; int dil; int hist; int T;
};
kernel void q4_ple_conv_b(constant Q4PleConvBArgs& a [[buffer(0)]], uint ch [[thread_position_in_grid]]) {
    if ((int)ch >= a.C) return;
    int K = a.K, C = a.C;
    for (int tk = 0; tk < a.T; tk++) {
        int pos = a.p0 + tk;
        float acc = a.w[ch * K + K - 1] * a.nrm[(long)tk * C + ch];
        for (int k = 0; k < K - 1; k++) {
            int tp = pos - (K - 1 - k) * a.dil;
            if (tp < 0) continue;
            float v = tp >= a.p0 ? a.nrm[(long)(tp - a.p0) * C + ch] : a.ring[(long)(tp % a.hist) * C + ch];
            acc += a.w[ch * K + k] * v;
        }
        a.res[(long)tk * C + ch] += a.gated[(long)tk * C + ch] + q4_silu(acc);
    }
    int from = max(a.p0, a.p0 + a.T - a.hist);
    for (int tp = from; tp < a.p0 + a.T; tp++) a.ring[(long)(tp % a.hist) * C + ch] = a.nrm[(long)(tp - a.p0) * C + ch];
}

// LoRA over the chunk: grid (n_out/256, T); x [T][n_in], y [T][n_out]; *on == 0: nothing
struct Q4LoraBArgs { device const float* x; int n_in; device const float* A; device const float* B; int r; int n_out; device float* y; device const float* on; };
kernel void q4_lora_b(constant Q4LoraBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float red[32];
    threadgroup float tt[16];
    if (*a.on == 0.0f) return;
    int tk = bid2.y;
    device const float* x = a.x + (long)tk * a.n_in;
    for (int j = 0; j < a.r; j++) {
        float acc = 0.0f;
        for (int i = tid; i < a.n_in; i += nt) acc += a.A[(long)j * a.n_in + i] * x[i];
        acc = block_sum(acc, red, lane, sg, nsg);
        if (tid == 0) tt[j] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int o = bid2.x * nt + tid;
    if (o >= a.n_out) return;
    float d = 0.0f;
    for (int j = 0; j < a.r; j++) d += a.B[o * a.r + j] * tt[j];
    a.y[(long)tk * a.n_out + o] += d;
}

struct Q4LoraMoeBArgs {
    device const float* eh; device const int* ids; device const float* w; int k; device const float* Aex;
    device const float* shh; device const float* sg; device const float* Ash; int ff; device const float* B; int r;
    int n_out; device float* y; device const float* on;
};
kernel void q4_lora_moe_b(constant Q4LoraMoeBArgs& a [[buffer(0)]], TG2_ARGS) {
    uint tid = tid2.x, nt = nt2.x;
    threadgroup float red[32];
    threadgroup float tt[16];
    if (*a.on == 0.0f) return;
    int tk = bid2.y, ff = a.ff, k = a.k;
    device const float* eh = a.eh + (long)tk * k * ff;
    device const int* ids = a.ids + tk * k;
    device const float* w = a.w + tk * k;
    device const float* shh = a.shh + (long)tk * ff;
    float g = q4_sigm(a.sg[tk]);
    for (int j = 0; j < a.r; j++) {
        float acc = 0.0f;
        for (int e = 0; e < k; e++) {
            device const float* ae = a.Aex + ((long)ids[e] * a.r + j) * ff;
            float s = 0.0f;
            for (int i = tid; i < ff; i += nt) s += ae[i] * eh[e * ff + i];
            acc += w[e] * s;
        }
        float s = 0.0f;
        for (int i = tid; i < ff; i += nt) s += a.Ash[j * ff + i] * shh[i];
        acc += g * s;
        acc = block_sum(acc, red, lane, sg, nsg);
        if (tid == 0) tt[j] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int o = bid2.x * nt + tid;
    if (o >= a.n_out) return;
    float d = 0.0f;
    for (int j = 0; j < a.r; j++) d += a.B[o * a.r + j] * tt[j];
    a.y[(long)tk * a.n_out + o] += d;
}

// ---------------------------------------------------------------------------------------------------------
// moe (decode): the gate and up projections of a slot and swiglu in one launch, in place of two GEMVs and
// q4_swiglu (q4_gemv2_* of kernels_qwen4.cu): one simdgroup per row of both matrices (same type and row size), x
// staged once in threadgroup memory; h = silu(gate . x) * (up . x). Each dot sums in the order of gemv_impl.
struct Q4Gemv2Args {
    device const u8* Wg; long msg; device const u8* Wu; long msu; int row_bytes; device const int* ids;
    device const float* x; int x_stride; device float* h; int h_stride; int rows; int cols; int rpc;
};
template <int T>
inline void q4_gemv2_impl(constant Q4Gemv2Args& a, threadgroup float* xs, threadgroup u64* s64, threadgroup u32* s32,
                          threadgroup u8* ssg, threadgroup u32* gs, uint2 bid, uint tid, uint nt, uint lane, uint warp, uint nw) {
    int slot = bid.y;
    int mat = a.ids ? a.ids[slot] : 0;
    device const float* xin = a.x + (long)slot * a.x_stride;
    for (int i = tid; i < a.cols; i += nt) xs[i] = xin[i];
    if (T == T_IQ3_S) {
        for (int i = tid; i < 512; i += nt) gs[i] = IQ3S_GRID[i];
    } else {
        if (n64(T) > 1) {
            constant u64* src = grid64(T);
            for (int i = tid; i < n64(T); i += nt) s64[i] = src[i];
        }
        if (n32(T) > 1) for (int i = tid; i < 256; i += nt) s32[i] = IQ3XXS_GRID[i];
        if (nsg(T) > 1) for (int i = tid; i < 128; i += nt) ssg[i] = KSIGNS_IQ2XS[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int G = a.cols >> 3;
    int r_end = min(a.rows, (int)(bid.x + 1) * a.rpc);
    device const u8* gb = expert_w(a.Wg, a.msg, mat);
    device const u8* ub = expert_w(a.Wu, a.msu, mat);
    for (int r = bid.x * a.rpc + warp; r < r_end; r += nw) {
        device const u8* gp = gb + (long)r * a.row_bytes;
        device const u8* up = ub + (long)r * a.row_bytes;
        float ag = 0.0f, au = 0.0f;
        for (int g = lane; g < G; g += 32) {
            threadgroup const float4* xp = (threadgroup const float4*)(xs + g * 8);
            float4 p = xp[0], c = xp[1];
            float v[8], w[8];
            if (T == T_IQ3_S) {
                deq8_iq3s(gp, g, v, (threadgroup const u32*)gs);
                deq8_iq3s(up, g, w, (threadgroup const u32*)gs);
            } else {
                deq8<T>(gp, g, v, (threadgroup const u64*)s64, (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
                deq8<T>(up, g, w, (threadgroup const u64*)s64, (threadgroup const u32*)s32, (threadgroup const u8*)ssg);
            }
            ag += v[0] * p.x + v[1] * p.y + v[2] * p.z + v[3] * p.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
            au += w[0] * p.x + w[1] * p.y + w[2] * p.z + w[3] * p.w + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w;
        }
        ag = simd_sum(ag);
        au = simd_sum(au);
        if (lane == 0) a.h[(long)slot * a.h_stride + r] = q4_silu(ag) * au;
    }
}
#define Q4_GEMV2(NAME, T)                                                                                      \
    kernel void NAME(constant Q4Gemv2Args& a [[buffer(0)]], threadgroup float* xs [[threadgroup(0)]],          \
                     uint2 bid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]], \
                     uint2 nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],            \
                     uint warp [[simdgroup_index_in_threadgroup]], uint nw [[simdgroups_per_threadgroup]]) {   \
        threadgroup u64 s64[T == T_IQ3_S ? 1 : n64(T)];                                                        \
        threadgroup u32 s32[T == T_IQ3_S ? 1 : n32(T)];                                                        \
        threadgroup u8 ssg[T == T_IQ3_S ? 1 : nsg(T)];                                                         \
        threadgroup u32 gs[T == T_IQ3_S ? 512 : 1];                                                            \
        q4_gemv2_impl<T>(a, xs, s64, s32, ssg, gs, bid, tid.x, nt.x, lane, warp, nw);                          \
    }
Q4_GEMV2(q4_gemv2_q8_0, T_Q8_0)
Q4_GEMV2(q4_gemv2_q4_k, T_Q4_K)
Q4_GEMV2(q4_gemv2_q5_k, T_Q5_K)
Q4_GEMV2(q4_gemv2_q6_k, T_Q6_K)
Q4_GEMV2(q4_gemv2_iq3_xxs, T_IQ3_XXS)
Q4_GEMV2(q4_gemv2_iq3_s, T_IQ3_S)
Q4_GEMV2(q4_gemv2_iq4_nl, T_IQ4_NL)
Q4_GEMV2(q4_gemv2_iq4_xs, T_IQ4_XS)
