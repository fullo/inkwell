// Mistral 5 Nano (GGUF arch nemochonk) decode kernels, compiled after kernels.cu (they use its helpers h2f, f2h,
// warp_sum, block_sum and the gemv_* kernels). One token per launch; every kernel mirrors one step of the CPU
// reference in src/mistral5.rs, whose names are given in the comments.

#define N5_DK 128  // DeltaProduct key size (ssm.state_size)
#define N5_DV 64   // DeltaProduct value size per head (ssm.inner_size / ssm.group_count)
#define N5_R 3     // Householder updates per token
#define N5_HD 256  // attention head size (attention.key_length)
#define N5_NEG_INF __int_as_float(0xff800000)

// quantized KV cache of the attention layers (INKWELL_KV q8, q4, mix[:N]), the format of kernels_qwen4.cu Q4KV with
// one KV head of N5_HD: an 8-bit ring of the latest r8 positions and/or a 4-bit store of every position, groups of
// 32 values (one warp) with an f16 scale. A row is read from the ring when the ring still holds that position (tag),
// else from the 4-bit store, so a checkpoint that goes back never reads a row of a later position.
struct N5KV {
    u64 q8[2], s8[2];  // [K, V]: int8 [r8][N5_HD], f16 scales [r8][8]
    u64 q4[2], s4[2];  // [K, V]: packed int4 [c4][N5_HD / 2], f16 scales [c4][8]
    u64 tag;           // int [r8]: the position each ring row holds
    int r8, c4, nkv, pad;
};

// store value t of row pos of K (isv 0) or V (isv 1), in the ring too when `ring`; every thread of the warp calls it
__device__ __forceinline__ void n5kv_store(const N5KV* d, int isv, int pos, float v, int t, bool ring) {
    float am = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    int g = t >> 5, lane = t & 31;
    if (d->r8 > 0 && ring) {
        long long row = pos % d->r8;
        float sc = am / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        ((signed char*)d->q8[isv])[row * N5_HD + t] = (signed char)__float2int_rn(v * inv);
        if (lane == 0) ((u16*)d->s8[isv])[row * 8 + g] = f2h(sc);
    }
    if (d->c4 > 0) {
        long long row = pos;
        float sc = am / 7.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        int q = min(7, max(-7, __float2int_rn(v * inv))) + 8;
        int qn = __shfl_down_sync(0xffffffffu, q, 1);
        if ((t & 1) == 0) ((u8*)d->q4[isv])[row * (N5_HD / 2) + (t >> 1)] = (u8)(q | (qn << 4));
        if (lane == 0) ((u16*)d->s4[isv])[row * 8 + g] = f2h(sc);
    }
}

// the 8 values [e, e + 8) of row j
__device__ __forceinline__ void n5kv_load8(const N5KV* d, int isv, int j, int e, float* out) {
    if (d->r8 > 0 && ((const int*)d->tag)[j % d->r8] == j) {
        long long row = j % d->r8;
        float sc = h2f(((const u16*)d->s8[isv])[row * 8 + (e >> 5)]);
        const signed char* q = (const signed char*)d->q8[isv] + row * N5_HD + e;
        for (int i = 0; i < 8; i++) out[i] = q[i] * sc;
    } else {
        long long row = j;
        float sc = h2f(((const u16*)d->s4[isv])[row * 8 + (e >> 5)]);
        const u8* q = (const u8*)d->q4[isv] + row * (N5_HD / 2) + (e >> 1);
        for (int i = 0; i < 4; i++) {
            u8 b = q[i];
            out[2 * i] = ((int)(b & 0xf) - 8) * sc;
            out[2 * i + 1] = ((int)(b >> 4) - 8) * sc;
        }
    }
}

// value e of row j
__device__ __forceinline__ float n5kv_load1(const N5KV* d, int isv, int j, int e) {
    if (d->r8 > 0 && ((const int*)d->tag)[j % d->r8] == j) {
        long long row = j % d->r8;
        return ((const signed char*)d->q8[isv])[row * N5_HD + e] * h2f(((const u16*)d->s8[isv])[row * 8 + (e >> 5)]);
    }
    long long row = j;
    u8 b = ((const u8*)d->q4[isv])[row * (N5_HD / 2) + (e >> 1)];
    return ((int)((e & 1) ? (b >> 4) : (b & 0xf)) - 8) * h2f(((const u16*)d->s4[isv])[row * 8 + (e >> 5)]);
}

__device__ __forceinline__ float n5_sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float n5_silu(float x) { return x * n5_sigm(x); }
// relu(16 tanh(x/16))^2 (relu_sqr)
__device__ __forceinline__ float n5_relu_sqr(float x) {
    float c = fmaxf(16.0f * tanhf(x / 16.0f), 0.0f);
    return c * c;
}

// ---------------------------------------------------------------------------------------------
// MXFP4 GEMV (blocks of 32 values in 17 bytes: E8M0 scale 2^(e-128), 16 bytes of E2M1 codes, low nibbles the
// first 16 values, high nibbles the last 16), same arguments and layout as the gemv_* kernels of kernels.cu
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float n5_e8m0_half(u8 x) {
    u32 bits = x < 2 ? (0x00200000u << x) : ((u32)(x - 1) << 23);
    return __uint_as_float(bits);
}

extern "C" __global__ void gemv_mxfp4(const u8* W, long long mat_stride, int row_bytes, const int* ids, const float* x,
                                      int x_stride, float* y, int y_stride, int rows, int cols, int rpc) {
    extern __shared__ float n5_xs[];
    int slot = blockIdx.y;
    int mat = ids ? ids[slot] : 0;
    const float* xin = x + (long long)slot * x_stride;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) n5_xs[i] = xin[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int G = cols >> 3;
    int r_end = min(rows, (int)(blockIdx.x + 1) * rpc);
    for (int r = blockIdx.x * rpc + warp; r < r_end; r += nw) {
        const u8* rowp = expert_w(W, mat_stride, mat) + (long long)r * row_bytes;
        float acc = 0.0f;
        #pragma unroll 4
        for (int g = lane; g < G; g += 32) {
            const u8* b = rowp + (g >> 2) * 17;
            float d = n5_e8m0_half(b[0]);
            int e0 = (g & 3) * 8;
            const u8* q = b + 1 + (e0 & 15);
            int sh = e0 >= 16 ? 4 : 0;
            const float4* xp = (const float4*)(n5_xs + g * 8);
            float4 a = xp[0], c = xp[1];
            float s = (float)KVALUES_FP4[(q[0] >> sh) & 0xf] * a.x + (float)KVALUES_FP4[(q[1] >> sh) & 0xf] * a.y +
                      (float)KVALUES_FP4[(q[2] >> sh) & 0xf] * a.z + (float)KVALUES_FP4[(q[3] >> sh) & 0xf] * a.w +
                      (float)KVALUES_FP4[(q[4] >> sh) & 0xf] * c.x + (float)KVALUES_FP4[(q[5] >> sh) & 0xf] * c.y +
                      (float)KVALUES_FP4[(q[6] >> sh) & 0xf] * c.z + (float)KVALUES_FP4[(q[7] >> sh) & 0xf] * c.w;
            acc += d * s;
        }
        acc = warp_sum(acc);
        if (lane == 0) y[(long long)slot * y_stride + r] = acc;
    }
}

// ---------------------------------------------------------------------------------------------
// hyper-connections
// ---------------------------------------------------------------------------------------------

// token embedding: the f32 row (dequantized by the host into p + 4) copied into every one of the hc streams
extern "C" __global__ void n5_embed(const float* p, float* res, int d, int hc) {
    const float* e = p + 4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < d; i += gridDim.x * blockDim.x)
        for (int s = 0; s < hc; s++) res[s * d + i] = e[i];
}

// read: y = rms_norm(sum_s read[s] res_s) * norm (one CTA)
extern "C" __global__ void n5_read(const float* res, const float* rd, const float* norm, float* y, int d, int hc, float eps) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = 0.0f;
        for (int s = 0; s < hc; s++) v += rd[s] * res[s * d + i];
        y[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    float sc = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[i] = y[i] * sc * norm[i];
}

// write: new_i = sum_k mix[i][k] old_k + write[i] * out (in place: each thread owns one element of every stream)
extern "C" __global__ void n5_write(float* res, const float* mix, const float* wr, const float* out, int d, int hc) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d) return;
    float old[8];
    for (int k = 0; k < hc; k++) old[k] = res[k * d + e];
    float o = out[e];
    for (int i = 0; i < hc; i++) {
        float acc = 0.0f;
        for (int k = 0; k < hc; k++) acc += mix[i * hc + k] * old[k];
        res[i * d + e] = acc + wr[i] * o;
    }
}

// ---------------------------------------------------------------------------------------------
// DeltaProduct
// ---------------------------------------------------------------------------------------------

// causal conv of width K over [history | this token], then silu; hist: [K-1][C], oldest first
extern "C" __global__ void n5_conv(const float* qkv, const float* w, float* hist, float* mixed, int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float x = qkv[ch];
    float acc = w[ch * K + K - 1] * x;
    for (int k = 0; k < K - 1; k++) acc += w[ch * K + k] * hist[k * C + ch];
    mixed[ch] = n5_silu(acc);
    for (int k = 0; k < K - 2; k++) hist[k * C + ch] = hist[(k + 1) * C + ch];
    hist[(K - 2) * C + ch] = x;
}

// one CTA of 256 threads per head: l2 norm of q and the 3 keys, the decay, 3 Householder updates of the state, the
// read, times silu(gate), rms norm per head and the norm weight. mixed = [q (h*DK) | k (R*h*DK) | v (R*h*DV)],
// beta: [R][h] (raw), alpha: [h]. S: [h][DV][DK], S[(hd*DV + j)*DK + i]. Warp w owns rows 8w..8w+7, lane the
// columns 4*lane..4*lane+3, all in registers.
extern "C" __global__ void __launch_bounds__(256) n5_dp_step(const float* mixed, const float* beta, const float* alpha,
                                                            const float* A, const float* dt_bias, const float* gate,
                                                            const float* norm_w, float* S, float* y, int h,
                                                            float decay_min, float eps) {
    __shared__ float qk[1 + N5_R][N5_DK];
    __shared__ float vs[N5_R][N5_DV];
    __shared__ float os[N5_DV];
    __shared__ float red[32];
    const int hd = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    // l2 norm as build_gdn_l2_norm(x, 1e-6): x / sqrt(mean(x^2) + 1e-6/n) / sqrt(n); warp w < 4 does vector w
    if (warp < 1 + N5_R) {
        const float* src = warp == 0 ? mixed + hd * N5_DK : mixed + h * N5_DK + ((warp - 1) * h + hd) * N5_DK;
        float v[4], ss = 0.0f;
        for (int c = 0; c < 4; c++) {
            v[c] = src[lane * 4 + c];
            ss += v[c] * v[c];
        }
        ss = warp_sum(ss);
        const float n = (float)N5_DK;
        float sc = 1.0f / sqrtf(ss / n + 1e-6f / n) / sqrtf(n);
        for (int c = 0; c < 4; c++) qk[warp][lane * 4 + c] = v[c] * sc;
    }
    if (t < N5_R * N5_DV) {
        int st = t / N5_DV, j = t % N5_DV;
        vs[st][j] = mixed[h * N5_DK + N5_R * h * N5_DK + (st * h + hd) * N5_DV + j];
    }
    __syncthreads();
    float a = alpha[hd] + dt_bias[hd];
    float g = (a > 20.0f ? a : log1pf(expf(a))) * A[hd];
    if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
    const float decay = expf(g);
    float* Sh = S + (long long)hd * N5_DV * N5_DK;
    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float4 v = *(const float4*)(Sh + (warp * 8 + r) * N5_DK + lane * 4);
        s[r][0] = v.x * decay;
        s[r][1] = v.y * decay;
        s[r][2] = v.z * decay;
        s[r][3] = v.w * decay;
    }
    for (int st = 0; st < N5_R; st++) {
        float k[4];
        for (int c = 0; c < 4; c++) k[c] = qk[1 + st][lane * 4 + c];
        float bt = n5_sigm(beta[st * h + hd]);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float p = s[r][0] * k[0] + s[r][1] * k[1] + s[r][2] * k[2] + s[r][3] * k[3];
            p = warp_sum(p);
            float delta = (vs[st][warp * 8 + r] - p) * bt;
            for (int c = 0; c < 4; c++) s[r][c] += k[c] * delta;
        }
    }
    float q[4];
    for (int c = 0; c < 4; c++) q[c] = qk[0][lane * 4 + c];
    const float scale = 1.0f / sqrtf((float)N5_DK);
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float o = s[r][0] * q[0] + s[r][1] * q[1] + s[r][2] * q[2] + s[r][3] * q[3];
        o = warp_sum(o);
        int j = warp * 8 + r;
        if (lane == 0) os[j] = o * scale * n5_silu(gate[hd * N5_DV + j]);
        *(float4*)(Sh + j * N5_DK + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
    __syncthreads();
    float v = t < N5_DV ? os[t] : 0.0f;
    float ss = block_sum(v * v, red);
    if (t < N5_DV) {
        float sc = 1.0f / sqrtf(ss / (float)N5_DV + eps);
        y[hd * N5_DV + t] = v * sc * norm_w[hd * N5_DV + t];
    }
}

// ---------------------------------------------------------------------------------------------
// attention with the lightning indexer
// ---------------------------------------------------------------------------------------------

// layer norm of x (n values, one CTA): (x - mean) / sqrt(var + eps) * w + b
extern "C" __global__ void n5_lnorm(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    float mean = block_sum(s, red) / (float)n;
    __syncthreads();
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (x[i] - mean) * (x[i] - mean);
    float var = block_sum(v, red) / (float)n;
    float sc = 1.0f / sqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (x[i] - mean) * sc * w[i] + b[i];
}

// this token's K and V into the f16 cache at pos, and its indexer key (layer norm of the raw key) into kidx
extern "C" __global__ void n5_kv_store(const float* kk, const float* vv, const float* kr, const float* kw, const float* kb,
                                       u16* kc, u16* vc, float* kidx, const int* p, int hd, int id, float eps,
                                       const N5KV* kq) {
    __shared__ float red[32];
    const int pos = p[0];
    if (kq) {
        // blockDim = N5_HD = hd
        n5kv_store(kq, 0, pos, kk[threadIdx.x], threadIdx.x, true);
        n5kv_store(kq, 1, pos, vv[threadIdx.x], threadIdx.x, true);
        if (threadIdx.x == 0 && kq->r8 > 0) ((int*)kq->tag)[pos % kq->r8] = pos;
    } else {
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            kc[(long long)pos * hd + i] = f2h(kk[i]);
            vc[(long long)pos * hd + i] = f2h(vv[i]);
        }
    }
    float x = threadIdx.x < id ? kr[threadIdx.x] : 0.0f;
    float mean = block_sum(x, red) / (float)id;
    __syncthreads();
    float dv = threadIdx.x < id ? (x - mean) * (x - mean) : 0.0f;
    float var = block_sum(dv, red) / (float)id;
    if (threadIdx.x < id) kidx[(long long)pos * id + threadIdx.x] = (x - mean) / sqrtf(var + eps) * kw[threadIdx.x] + kb[threadIdx.x];
}

// indexer score of every cell t <= pos: sum_h max(q_h . k_t, 0) * w_h, one warp per cell (q: [ih][id], w: [ih])
extern "C" __global__ void n5_idx_score(const float* q, const float* w, const float* kidx, float* score, const int* p,
                                        int ih, int id, float wsc) {
    const int n = p[0] + 1;
    const int lane = threadIdx.x & 31;
    const int per = id / 32;  // values of one head per lane
    for (int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; t < n; t += (gridDim.x * blockDim.x) >> 5) {
        const float* kt = kidx + (long long)t * id;
        float acc = 0.0f;
        for (int hh = 0; hh < ih; hh++) {
            float dsum = 0.0f;
            for (int c = 0; c < per; c++) dsum += q[hh * id + lane * per + c] * kt[lane * per + c];
            dsum = warp_sum(dsum);
            acc += fmaxf(dsum, 0.0f) * (w[hh] * wsc);
        }
        if (lane == 0) score[t] = acc;
    }
}

// attention of one query head per CTA (256 threads) over the cells: meta = [number of cells, sparse]; sparse: the
// cells are listed in `cells`, else they are 0..n-1. K, V: f16 [pos][N5_HD] (one KV head). sc: [heads][max cells]
extern "C" __global__ void __launch_bounds__(256) n5_attn(const float* q, const u16* kc, const u16* vc, const int* cells,
                                                         const int* meta, float* sc, float* out, int max_cells, float scale,
                                                         const N5KV* kq) {
    __shared__ float qs[N5_HD];
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int n = meta[0], sparse = meta[1];
    qs[t] = q[h * N5_HD + t];
    __syncthreads();
    float* s = sc + (long long)h * max_cells;
    float mx = N5_NEG_INF;
    for (int j = warp; j < n; j += 8) {
        int c = sparse ? cells[j] : j;
        float d = 0.0f;
        if (kq) {
            float kx[8];
            n5kv_load8(kq, 0, c, lane * 8, kx);
            #pragma unroll
            for (int i = 0; i < 8; i++) d += qs[lane * 8 + i] * kx[i];
        } else {
            const u16* kr = kc + (long long)c * N5_HD + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; i++) d += qs[lane * 8 + i] * h2f(kr[i]);
        }
        d = warp_sum(d) * scale;
        if (lane == 0) s[j] = d;
        mx = fmaxf(mx, d);
    }
    // block max (every lane of a warp holds its warp's max)
    __syncthreads();
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    float m = N5_NEG_INF;
    for (int w = 0; w < 8; w++) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int j = t; j < n; j += 256) {
        float e = expf(s[j] - m);
        s[j] = e;
        z += e;
    }
    z = block_sum(z, red);
    __syncthreads();
    float acc = 0.0f;
    for (int j = 0; j < n; j++) {
        int c = sparse ? cells[j] : j;
        acc += s[j] / z * (kq ? n5kv_load1(kq, 1, c, t) : h2f(vc[(long long)c * N5_HD + t]));
    }
    out[h * N5_HD + t] = acc;
}

// ---------------------------------------------------------------------------------------------
// FFN
// ---------------------------------------------------------------------------------------------

extern "C" __global__ void n5_relu_sqr_k(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = n5_relu_sqr(x[i]);
}

extern "C" __global__ void n5_add(float* y, const float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

// router: sigmoid probabilities, top k by probability (or logit) plus bias, ties to the lower index; the weights
// are the probabilities of the picks, normalized (w_norm) and scaled. One CTA, blockDim >= n_expert (<= 1024).
extern "C" __global__ void n5_topk(const float* logits, const float* bias, int ne, int k, int on_logits, int w_norm,
                                   float w_scale, int* ids, float* wts) {
    __shared__ float sel[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[64];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, nw = blockDim.x >> 5;
    if (t < ne) {
        float l = logits[t];
        sel[t] = (on_logits ? l : n5_sigm(l)) + bias[t];
    }
    __syncthreads();
    for (int r = 0; r < k; r++) {
        float v = t < ne ? sel[t] : N5_NEG_INF;
        int i = t < ne ? t : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if (lane == 0) { bv[warp] = v; bi[warp] = i; }
        __syncthreads();
        if (t == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w = 1; w < nw; w++)
                if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) { bvv = bv[w]; bii = bi[w]; }
            pick[r] = bii;
            sel[bii] = N5_NEG_INF;
        }
        __syncthreads();
    }
    if (t == 0) {
        float sum = 0.0f;
        for (int r = 0; r < k; r++) sum += n5_sigm(logits[pick[r]]);
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < k; r++) {
            float w = n5_sigm(logits[pick[r]]);
            if (w_norm) w /= sum;
            if (w_scale != 0.0f && w_scale != 1.0f) w *= w_scale;
            ids[r] = pick[r];
            wts[r] = w;
        }
    }
}

// the routed experts' sum in the latent, acc = sum_s wts[s] ed[s] (in the order of the picks), then rms norm times
// routed_norm (one CTA)
extern "C" __global__ void n5_moe_comb(const float* ed, const float* wts, const float* norm, float* y, int n, int k, float eps) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < k; s++) a += wts[s] * ed[s * n + i];
        y[i] = a;
        ss += a * a;
    }
    ss = block_sum(ss, red);
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = y[i] * sc * norm[i];
}

// ---------------------------------------------------------------------------------------------
// indexer selection on the GPU (one CTA of 1024 threads): the top `keep` cells of score[0..pos], ties to the lower
// cell, listed in increasing order (the CPU reference sorts by score, takes the first keep, sorts them back). meta =
// [cells used, sparse], the cells after it. Every cell is kept while pos + 1 <= keep (or dense).
// ---------------------------------------------------------------------------------------------

// an order-preserving key of a float (-0 counts as +0, as partial_cmp does)
__device__ __forceinline__ unsigned n5_key(float f) {
    unsigned u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ int n5_count_ge(const float* s, int n, unsigned thr, int* red) {
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += n5_key(s[i]) >= thr;
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = c;
    __syncthreads();
    int t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
    return t;
}

__device__ void n5_select_impl(const float* score, int n, int keep, int dense, int* meta) {
    __shared__ int red[32];
    __shared__ int scan[1024];
    __shared__ int base_sel, base_eq;
    int t = threadIdx.x;
    int* cells = meta + 2;
    if (dense || n <= keep) {
        if (t == 0) {
            meta[0] = n;
            meta[1] = 0;
        }
        return;
    }
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned cand = thr | (1u << bit);
        if (n5_count_ge(score, n, cand, red) >= keep) thr = cand;
    }
    int greater = thr == 0xffffffffu ? 0 : n5_count_ge(score, n, thr + 1, red);
    int need_eq = keep - greater;
    if (t == 0) {
        base_sel = 0;
        base_eq = 0;
    }
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += 1024) {
        int b = c0 + t;
        unsigned v = b < n ? n5_key(score[b]) : 0u;
        int eq = b < n && v == thr;
        scan[t] = eq;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            int a = t >= o ? scan[t - o] : 0;
            __syncthreads();
            scan[t] += a;
            __syncthreads();
        }
        int eq_rank = base_eq + scan[t] - eq;
        int sel = b < n && (v > thr || (eq && eq_rank < need_eq));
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
        if (sel) cells[base_sel + scan[t] - 1] = b;
        __syncthreads();
        if (t == 1023) base_sel += scan[1023];
        __syncthreads();
    }
    if (t == 0) {
        meta[0] = keep;
        meta[1] = 1;
    }
}

extern "C" __global__ void __launch_bounds__(1024) n5_idx_select(const float* score, const int* p, int keep, int dense, int* meta) {
    n5_select_impl(score, p[0] + 1, keep, dense, meta);
}

// per token (CTA t): score [T][sstride], meta [T][mstride], cells t <= p0 + token
extern "C" __global__ void __launch_bounds__(1024) n5_idx_select_b(const float* score, int sstride, int p0, int keep, int dense,
                                                                  int* meta, int mstride) {
    const int tok = blockIdx.x;
    n5_select_impl(score + (long long)tok * sstride, p0 + tok + 1, keep, dense, meta + (long long)tok * mstride);
}
// ---------------------------------------------------------------------------------------------
// prompt reading in chunks of T tokens ([token][...] buffers); positions p0 + t
// ---------------------------------------------------------------------------------------------

// MXFP4 group g (8 values) of a row
__device__ __forceinline__ void n5_deq8_mxfp4(const u8* row, int g, float* v) {
    const u8* b = row + (g >> 2) * 17;
    float d = n5_e8m0_half(b[0]);
    int e0 = (g & 3) * 8;
    const u8* q = b + 1 + (e0 & 15);
    int sh = e0 >= 16 ? 4 : 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = d * (float)KVALUES_FP4[(q[j] >> sh) & 0xf];
}

// the tiled GEMM of kernels5.cu (gemm_impl) for the routed MXFP4 experts, grouped: CTA z works for expert z of the
// batch, whose matrix is at addrs[z] + add, on the assignments alist[off[z] .. off[z+1]) (a = token * k + pick):
// Y[a][r] = W[r] . X[a / x_div], then relu_sqr when act
extern "C" __global__ void n5_gemm_mxfp4(const unsigned long long* addrs, long long add, int row_bytes, int rows, int cols,
                                         const float* X, int x_div, float* Y, const int* alist, const int* off, int act) {
    __shared__ float Ws[GBK][GBM + 4];
    __shared__ float Xs[GBK][64 + 4];
    __shared__ int arow[64];
    const int BN = 64;
    int e = blockIdx.z;
    int n0 = blockIdx.y * BN, r0 = blockIdx.x * GBM;
    int base = off[e], cnt = off[e + 1] - base;
    if (n0 >= cnt) return;
    int nn = min(BN, cnt - n0);
    if (threadIdx.x < BN) arow[threadIdx.x] = threadIdx.x < nn ? alist[base + n0 + threadIdx.x] : -1;
    const u8* Wm = (const u8*)(addrs[e] + add);
    const int tr = threadIdx.x >> 4, tc = threadIdx.x & 15;
    constexpr int CN = 64 / 16;
    float acc[8][CN];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < CN; ++j) acc[i][j] = 0.0f;
    __syncthreads();
    for (int k0 = 0; k0 < cols; k0 += GBK) {
        for (int gi = threadIdx.x; gi < GBM * (GBK / 8); gi += blockDim.x) {
            int rr = gi >> 2, gg = gi & 3;
            float v[8];
            int r = r0 + rr;
            if (r < rows) n5_deq8_mxfp4(Wm + (long long)r * row_bytes, (k0 >> 3) + gg, v);
            else for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) Ws[gg * 8 + j][rr] = v[j];
        }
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
            if (r < rows) Y[(long long)a * rows + r] = act ? n5_relu_sqr(acc[i][j]) : acc[i][j];
        }
    }
}

// layer norm per token (CTA t): x [T][n] -> y [T][n]
extern "C" __global__ void n5_lnorm_b(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    __shared__ float red[32];
    const float* xt = x + (long long)blockIdx.x * n;
    float* yt = y + (long long)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xt[i];
    float mean = block_sum(s, red) / (float)n;
    __syncthreads();
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (xt[i] - mean) * (xt[i] - mean);
    float var = block_sum(v, red) / (float)n;
    float sc = 1.0f / sqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yt[i] = (xt[i] - mean) * sc * w[i] + b[i];
}

// n5_idx_score per token (blockIdx.y): q [T][ih*id], w [T][wstride], score [T][sstride], cells t <= p0 + token
extern "C" __global__ void n5_idx_score_b(const float* q, const float* w, int wstride, const float* kidx, float* score,
                                          int sstride, int p0, int ih, int id, float wsc) {
    const int tok = blockIdx.y;
    const int n = p0 + tok + 1;
    const float* qt = q + (long long)tok * ih * id;
    const float* wt = w + (long long)tok * wstride;
    float* st = score + (long long)tok * sstride;
    const int lane = threadIdx.x & 31;
    const int per = id / 32;
    for (int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; t < n; t += (gridDim.x * blockDim.x) >> 5) {
        const float* kt = kidx + (long long)t * id;
        float acc = 0.0f;
        for (int hh = 0; hh < ih; hh++) {
            float dsum = 0.0f;
            for (int c = 0; c < per; c++) dsum += qt[hh * id + lane * per + c] * kt[lane * per + c];
            dsum = warp_sum(dsum);
            acc += fmaxf(dsum, 0.0f) * (wt[hh] * wsc);
        }
        if (lane == 0) st[t] = acc;
    }
}

// the token embeddings (rows dequantized by the host into e [T][d]) into the hc streams of each token
extern "C" __global__ void n5_embed_b(const float* e, float* res, int d, int hc) {
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < d; i += gridDim.x * blockDim.x)
        for (int s = 0; s < hc; s++) res[((long long)t * hc + s) * d + i] = e[(long long)t * d + i];
}

// n5_read per token (one CTA each)
extern "C" __global__ void n5_read_b(const float* res, const float* rd, const float* norm, float* y, int d, int hc, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float* r = res + (long long)t * hc * d;
    float* yt = y + (long long)t * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = 0.0f;
        for (int s = 0; s < hc; s++) v += rd[s] * r[s * d + i];
        yt[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    float sc = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yt[i] = yt[i] * sc * norm[i];
}

// n5_write per token (blockIdx.y)
extern "C" __global__ void n5_write_b(float* res, const float* mix, const float* wr, const float* out, int d, int hc) {
    int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= d) return;
    float* r = res + (long long)t * hc * d;
    float old[8];
    for (int k = 0; k < hc; k++) old[k] = r[k * d + e];
    float o = out[(long long)t * d + e];
    for (int i = 0; i < hc; i++) {
        float acc = 0.0f;
        for (int k = 0; k < hc; k++) acc += mix[i * hc + k] * old[k];
        r[i * d + e] = acc + wr[i] * o;
    }
}

// the causal conv over the chunk, one thread per channel walking the tokens: qkv [T][stride] (channels first),
// mixed [T][C], hist [K-1][C] updated
extern "C" __global__ void n5_conv_b(const float* qkv, int stride, const float* w, float* hist, float* mixed, int C, int K, int T) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float h[8];
    for (int k = 0; k < K - 1; k++) h[k] = hist[k * C + ch];
    for (int t = 0; t < T; t++) {
        float x = qkv[(long long)t * stride + ch];
        float acc = w[ch * K + K - 1] * x;
        for (int k = 0; k < K - 1; k++) acc += w[ch * K + k] * h[k];
        mixed[(long long)t * C + ch] = n5_silu(acc);
        for (int k = 0; k < K - 2; k++) h[k] = h[k + 1];
        h[K - 2] = x;
    }
    for (int k = 0; k < K - 1; k++) hist[k * C + ch] = h[k];
}

// n5_dp_step over the chunk, the state of the head in registers from token to token. mixed [T][C]; beta, alpha and
// gate are rows of the projection output [T][stride] at the offsets ob, oa, og; y [T][h*DV]
extern "C" __global__ void __launch_bounds__(256) n5_dp_b(const float* mixed, int C, const float* proj, int stride, int ob,
                                                         int oa, int og, const float* A, const float* dt_bias,
                                                         const float* norm_w, float* S, float* y, int h, float decay_min,
                                                         float eps, int T) {
    __shared__ float qk[1 + N5_R][N5_DK];
    __shared__ float vs[N5_R][N5_DV];
    __shared__ float os[N5_DV];
    __shared__ float red[32];
    const int hd = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    float* Sh = S + (long long)hd * N5_DV * N5_DK;
    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float4 v = *(const float4*)(Sh + (warp * 8 + r) * N5_DK + lane * 4);
        s[r][0] = v.x;
        s[r][1] = v.y;
        s[r][2] = v.z;
        s[r][3] = v.w;
    }
    for (int tok = 0; tok < T; tok++) {
        const float* mx = mixed + (long long)tok * C;
        const float* pr = proj + (long long)tok * stride;
        __syncthreads();
        if (warp < 1 + N5_R) {
            const float* src = warp == 0 ? mx + hd * N5_DK : mx + h * N5_DK + ((warp - 1) * h + hd) * N5_DK;
            float v[4], ss = 0.0f;
            for (int c = 0; c < 4; c++) {
                v[c] = src[lane * 4 + c];
                ss += v[c] * v[c];
            }
            ss = warp_sum(ss);
            const float n = (float)N5_DK;
            float sc = 1.0f / sqrtf(ss / n + 1e-6f / n) / sqrtf(n);
            for (int c = 0; c < 4; c++) qk[warp][lane * 4 + c] = v[c] * sc;
        }
        if (t < N5_R * N5_DV) {
            int st = t / N5_DV, j = t % N5_DV;
            vs[st][j] = mx[h * N5_DK + N5_R * h * N5_DK + (st * h + hd) * N5_DV + j];
        }
        __syncthreads();
        float a = pr[oa + hd] + dt_bias[hd];
        float g = (a > 20.0f ? a : log1pf(expf(a))) * A[hd];
        if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay = expf(g);
        #pragma unroll
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 4; c++) s[r][c] *= decay;
        for (int st = 0; st < N5_R; st++) {
            float k[4];
            for (int c = 0; c < 4; c++) k[c] = qk[1 + st][lane * 4 + c];
            float bt = n5_sigm(pr[ob + st * h + hd]);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float p = s[r][0] * k[0] + s[r][1] * k[1] + s[r][2] * k[2] + s[r][3] * k[3];
                p = warp_sum(p);
                float delta = (vs[st][warp * 8 + r] - p) * bt;
                for (int c = 0; c < 4; c++) s[r][c] += k[c] * delta;
            }
        }
        float q[4];
        for (int c = 0; c < 4; c++) q[c] = qk[0][lane * 4 + c];
        const float scale = 1.0f / sqrtf((float)N5_DK);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float o = s[r][0] * q[0] + s[r][1] * q[1] + s[r][2] * q[2] + s[r][3] * q[3];
            o = warp_sum(o);
            int j = warp * 8 + r;
            if (lane == 0) os[j] = o * scale * n5_silu(pr[og + hd * N5_DV + j]);
        }
        __syncthreads();
        float v = t < N5_DV ? os[t] : 0.0f;
        float ss = block_sum(v * v, red);
        if (t < N5_DV) {
            float sc = 1.0f / sqrtf(ss / (float)N5_DV + eps);
            y[(long long)tok * h * N5_DV + hd * N5_DV + t] = v * sc * norm_w[hd * N5_DV + t];
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; r++)
        *(float4*)(Sh + (warp * 8 + r) * N5_DK + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
}

// n5_kv_store per token: proj [T][stride] with K at ok, V at ov, the raw indexer key at oi; positions p0 + t
extern "C" __global__ void n5_kv_store_b(const float* proj, int stride, int ok, int ov, int oi, const float* kw, const float* kb,
                                         u16* kc, u16* vc, float* kidx, int p0, int hd, int id, float eps,
                                         const N5KV* kq) {
    __shared__ float red[32];
    const int tok = blockIdx.x, pos = p0 + tok;
    const float* pr = proj + (long long)tok * stride;
    if (kq) {
        // blockDim = N5_HD = hd. With a ring shorter than the chunk, only the last token of the chunk that maps to a
        // ring row writes it (and its tag); the earlier ones are read from the 4-bit store.
        bool ring = kq->r8 > 0 && tok + kq->r8 >= (int)gridDim.x;
        n5kv_store(kq, 0, pos, pr[ok + threadIdx.x], threadIdx.x, ring);
        n5kv_store(kq, 1, pos, pr[ov + threadIdx.x], threadIdx.x, ring);
        if (threadIdx.x == 0 && ring) ((int*)kq->tag)[pos % kq->r8] = pos;
    } else {
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            kc[(long long)pos * hd + i] = f2h(pr[ok + i]);
            vc[(long long)pos * hd + i] = f2h(pr[ov + i]);
        }
    }
    float x = threadIdx.x < id ? pr[oi + threadIdx.x] : 0.0f;
    float mean = block_sum(x, red) / (float)id;
    __syncthreads();
    float dv = threadIdx.x < id ? (x - mean) * (x - mean) : 0.0f;
    float var = block_sum(dv, red) / (float)id;
    if (threadIdx.x < id) kidx[(long long)pos * id + threadIdx.x] = (x - mean) / sqrtf(var + eps) * kw[threadIdx.x] + kb[threadIdx.x];
}

// dense meta for every token of the chunk: [p0 + t + 1, 0] at meta + t * mstride
extern "C" __global__ void n5_meta_dense_b(int* meta, int mstride, int p0, int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    meta[(long long)t * mstride] = p0 + t + 1;
    meta[(long long)t * mstride + 1] = 0;
}

// attention of the chunk: CTA (head, token), 8 warps with an online softmax each over a share of the token's cells
// (meta + t * mstride), merged at the end; lane l holds dims [8l, 8l + 8). q: [T][stride] (heads first)
extern "C" __global__ void __launch_bounds__(256) n5_attn_b(const float* q, int stride, const u16* kc, const u16* vc,
                                                           const int* meta, int mstride, float* out, int nh, float scale,
                                                           const N5KV* kq) {
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][N5_HD];
    const int h = blockIdx.x, tok = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int* mt = meta + (long long)tok * mstride;
    const int n = mt[0], sparse = mt[1];
    const int* cells = mt + 2;
    float qv[8];
    const float* qh = q + (long long)tok * stride + h * N5_HD + lane * 8;
    for (int i = 0; i < 8; i++) qv[i] = qh[i];
    float m = N5_NEG_INF, l = 0.0f, acc[8];
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;
    for (int j = warp; j < n; j += 8) {
        int c = sparse ? cells[j] : j;
        float kx[8], vx[8];
        if (kq) {
            n5kv_load8(kq, 0, c, lane * 8, kx);
            n5kv_load8(kq, 1, c, lane * 8, vx);
        } else {
            const u16* kr = kc + (long long)c * N5_HD + lane * 8;
            const u16* vr = vc + (long long)c * N5_HD + lane * 8;
            for (int i = 0; i < 8; i++) {
                kx[i] = h2f(kr[i]);
                vx[i] = h2f(vr[i]);
            }
        }
        float d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) d += qv[i] * kx[i];
        d = warp_sum(d) * scale;
        float mn = fmaxf(m, d);
        float corr = expf(m - mn), p = expf(d - mn);
        l = l * corr + p;
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = acc[i] * corr + p * vx[i];
        m = mn;
    }
    if (lane == 0) {
        wm[warp] = m;
        wl[warp] = l;
    }
    for (int i = 0; i < 8; i++) wacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    int dd = threadIdx.x;  // one output dim per thread
    float M = N5_NEG_INF;
    for (int w = 0; w < 8; w++) M = fmaxf(M, wm[w]);
    float L = 0.0f, o = 0.0f;
    for (int w = 0; w < 8; w++) {
        if (wm[w] == N5_NEG_INF) continue;
        float f = expf(wm[w] - M);
        L += wl[w] * f;
        o += wacc[w][dd] * f;
    }
    out[((long long)tok * nh + h) * N5_HD + dd] = o / L;
}

extern "C" __global__ void n5_add_b(float* y, const float* a, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

extern "C" __global__ void n5_relu_sqr_b(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = n5_relu_sqr(x[i]);
}

// n5_topk per token (blockIdx.x): logits [T][ne], ids/wts [T][k]
extern "C" __global__ void n5_topk_b(const float* logits, const float* bias, int ne, int k, int on_logits, int w_norm,
                                     float w_scale, int* ids, float* wts) {
    __shared__ float sel[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[64];
    const int tok = blockIdx.x;
    const float* lg = logits + (long long)tok * ne;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, nw = blockDim.x >> 5;
    if (t < ne) sel[t] = (on_logits ? lg[t] : n5_sigm(lg[t])) + bias[t];
    __syncthreads();
    for (int r = 0; r < k; r++) {
        float v = t < ne ? sel[t] : N5_NEG_INF;
        int i = t < ne ? t : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if (lane == 0) { bv[warp] = v; bi[warp] = i; }
        __syncthreads();
        if (t == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w = 1; w < nw; w++)
                if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) { bvv = bv[w]; bii = bi[w]; }
            pick[r] = bii;
            sel[bii] = N5_NEG_INF;
        }
        __syncthreads();
    }
    if (t == 0) {
        float sum = 0.0f;
        for (int r = 0; r < k; r++) sum += n5_sigm(lg[pick[r]]);
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int r = 0; r < k; r++) {
            float w = n5_sigm(lg[pick[r]]);
            if (w_norm) w /= sum;
            if (w_scale != 0.0f && w_scale != 1.0f) w *= w_scale;
            ids[tok * k + r] = pick[r];
            wts[tok * k + r] = w;
        }
    }
}

// n5_moe_comb per token (blockIdx.x): ed [T*k][n], wts [T][k], y [T][n]
extern "C" __global__ void n5_moe_comb_b(const float* ed, const float* wts, const float* norm, float* y, int n, int k, float eps) {
    __shared__ float red[32];
    const int tok = blockIdx.x;
    float* yt = y + (long long)tok * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < k; s++) a += wts[tok * k + s] * ed[((long long)tok * k + s) * n + i];
        yt[i] = a;
        ss += a * a;
    }
    ss = block_sum(ss, red);
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yt[i] = yt[i] * sc * norm[i];
}
// LoRA (mistral5_lora.rs): y += B (A x), A [r][n_in], B [n_out][r] (r <= 16); every CTA computes the r dot
// products. on[0] == 0: nothing (the adapter is switched per request, the graphs stay as they are).
extern "C" __global__ void n5_lora(const float* x, int n_in, const float* A, const float* B, int r, int n_out, float* y,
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

// LoRA over a chunk: grid (n_out/256, T); x [T][n_in], y [T][n_out]
extern "C" __global__ void n5_lora_b(const float* x, int n_in, const float* A, const float* B, int r, int n_out, float* y,
                                     const int* on) {
    __shared__ float red[32];
    __shared__ float t[16];
    if (on[0] == 0) return;
    int tk = blockIdx.y;
    x += (long long)tk * n_in;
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
    y[(long long)tk * n_out + o] += d;
}
