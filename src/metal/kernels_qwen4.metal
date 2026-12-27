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
struct Q4EmbedArgs { device const u8* W; int row_bytes; int type; int tok; device float* res; int d; int hc; };
kernel void q4_embed(constant Q4EmbedArgs& a [[buffer(0)]], TG_ARGS) {
    device const u8* row = a.W + (long)a.tok * a.row_bytes;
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
    device float* q; device float* gate; device u16* kc; device u16* vc; int pos; int nh; int nkv; int n_rot; float base; float eps;
};
kernel void q4_qk_post(constant Q4QkPostArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float xs[Q4_HD];
    int b = bid, t = tid;
    bool isq = b < a.nh;
    int h = isq ? b : b - a.nh;
    float x = isq ? a.qg[h * 2 * Q4_HD + t] : a.kk[h * Q4_HD + t];
    float ss = block_sum(x * x, red, lane, sg, nsg);
    xs[t] = x * rsqrt(ss / (float)Q4_HD + a.eps) * (isq ? a.qn[t] : a.kn[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = q4_rope(xs, t, a.n_rot, a.base, a.pos);
    if (isq) {
        a.q[h * Q4_HD + t] = r;
        a.gate[h * Q4_HD + t] = a.qg[h * 2 * Q4_HD + Q4_HD + t];
    } else {
        long o = (long)a.pos * a.nkv * Q4_HD + h * Q4_HD + t;
        a.kc[o] = f2h(r);
        a.vc[o] = f2h(a.vv[h * Q4_HD + t]);
    }
}

// qsa_cells, pooled key of block b: mean of its bs raw keys, rms norm, k_norm, rope at the block's first member.
// One threadgroup of 128 threads (id <= 128).
struct Q4QsaPoolArgs { device const float* kraw; device const float* kn; device float* pooled; int b; int bs; int id; int n_rot; float base; float eps; };
kernel void q4_qsa_pool(constant Q4QsaPoolArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float red[32];
    threadgroup float xs[128];
    int t = tid, id = a.id;
    float m = 0.0f;
    if (t < id) {
        for (int i = 0; i < a.bs; i++) m += a.kraw[(long)(a.b * a.bs + i) * id + t];
        m /= (float)a.bs;
    }
    float ss = block_sum(t < id ? m * m : 0.0f, red, lane, sg, nsg);
    if (t < id) xs[t] = m * rsqrt(ss / (float)id + a.eps) * a.kn[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < id) a.pooled[(long)a.b * id + t] = q4_rope(xs, t, a.n_rot, a.base, a.b * a.bs);
}

// qsa_cells, block scores: sum over the indexer heads of relu(q_h . k_b) / sqrt(id). Every threadgroup first
// normalizes and rotates the query heads (qv: [nhi][id]) in threadgroup memory; then one simdgroup per block.
// 256 threads, nhi <= 4, id <= 128.
struct Q4QsaScoreArgs {
    device const float* qv; device const float* qn; device const float* pooled; device float* score;
    int nb; int nhi; int id; int pos; int n_rot; float base; float eps;
};
kernel void q4_qsa_score(constant Q4QsaScoreArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float qs[4 * 128];
    threadgroup float raw[4 * 128];
    threadgroup float ssq[4];
    int t = tid, w = sg, id = a.id, nhi = a.nhi;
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
    for (int i = t; i < nhi * id; i += nt) qs[i] = q4_rope(raw + (i / id) * id, i % id, a.n_rot, a.base, a.pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int b = bid * nsg + w;
    if (b >= a.nb) return;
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

// full_attn over the cells (cells = 0: cells 0 .. ncells-1), one threadgroup of 8 simdgroups per query head, online
// softmax per simdgroup, merged at the end; the output is gated by sigmoid(gate). Lane l holds dims [8l, 8l + 8).
struct Q4AttnArgs {
    device const float* q; device const float* gate; device const u16* kc; device const u16* vc; device const int* cells;
    int ncells; device float* out; int nh; int nkv; float scale;
};
kernel void q4_attn(constant Q4AttnArgs& a [[buffer(0)]], TG_ARGS) {
    threadgroup float sm[8], sl[8];
    threadgroup float sacc[8][Q4_HD];
    int h = bid, w = sg;
    int kh = h / (a.nh / a.nkv);
    float qv[8], acc[8];
    for (int i = 0; i < 8; i++) {
        qv[i] = a.q[h * Q4_HD + lane * 8 + i];
        acc[i] = 0.0f;
    }
    float m = -1e30f, l = 0.0f;
    for (int j = w; j < a.ncells; j += 8) {
        int t = a.cells ? a.cells[j] : j;
        long o = (long)t * a.nkv * Q4_HD + kh * Q4_HD + lane * 8;
        float s = 0.0f;
        for (int i = 0; i < 8; i++) s += qv[i] * h2f(a.kc[o + i]);
        s = simd_sum(s) * a.scale;
        float mn = fmax(m, s);
        float c = exp(m - mn), e = exp(s - mn);
        l = l * c + e;
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * c + e * h2f(a.vc[o + i]);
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
    int pos; int C; int K; int dil; int hist;
};
kernel void q4_ple_conv(constant Q4PleConvArgs& a [[buffer(0)]], uint ch [[thread_position_in_grid]]) {
    if ((int)ch >= a.C) return;
    int K = a.K, C = a.C;
    float x = a.nrm[ch];
    float acc = a.w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) {
        int t = a.pos - (K - 1 - k) * a.dil;
        if (t >= 0) acc += a.w[ch * K + k] * a.ring[(long)(t % a.hist) * C + ch];
    }
    a.res[ch] += a.gated[ch] + q4_silu(acc);
    a.ring[(long)(a.pos % a.hist) * C + ch] = x;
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
