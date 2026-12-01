// =============================================================================================
// split-K decode attention (flash-decoding): one CTA per (kv head, key chunk) serving the GQA
// group of query heads, K/V tiles staged in shared memory; then a combine kernel.
// =============================================================================================
#define AS_KEYS 32
#define AS_G 3     // query heads per kv head
#define AS_HD 128

extern "C" __global__ void attn_split(const float* q, const float* r, const u16* kcache, const u16* vcache,
                                      const float* rel_bias, const int* d_pos, float* part_ml, float* part_acc,
                                      int nh, int nkv, int nrel, int extent, int window, int cache_len, float scale,
                                      int chunk, int nsplit, const KVD* kvd) {
    __shared__ float qs[AS_G][AS_HD];
    __shared__ float rs[AS_G][16];
    __shared__ u16 ks[AS_KEYS][AS_HD + 2];
    __shared__ u16 vs[AS_KEYS][AS_HD];
    __shared__ float P[AS_G][AS_KEYS];
    __shared__ float corr[AS_G];
    int kh = blockIdx.x, sp = blockIdx.y;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int pos = d_pos[0];
    int first = window > 0 ? max(0, pos - window + 1) : 0;
    int k0 = first + sp * chunk, k1 = min(pos + 1, k0 + chunk);
    int h0 = kh * AS_G;
    long long mlo = ((long long)(h0) * nsplit + sp) * 2;
    if (k0 >= k1) {
        if (tid < AS_G) {
            part_ml[((long long)(h0 + tid) * nsplit + sp) * 2] = -1e30f;
            part_ml[((long long)(h0 + tid) * nsplit + sp) * 2 + 1] = 0.0f;
        }
        for (int i = tid; i < AS_G * AS_HD; i += blockDim.x)
            part_acc[((long long)(h0 + i / AS_HD) * nsplit + sp) * AS_HD + (i % AS_HD)] = 0.0f;
        return;
    }
    (void)mlo;
    for (int i = tid; i < AS_G * AS_HD; i += blockDim.x) qs[i / AS_HD][i % AS_HD] = q[(h0 + i / AS_HD) * AS_HD + (i % AS_HD)] * scale;
    if (tid < AS_G * 16) rs[tid / 16][tid % 16] = tid % 16 < nrel ? r[(h0 + tid / 16) * nrel + tid % 16] : 0.0f;
    float m = -1e30f, l = 0.0f;           // per head, held by warp `warp` (< AS_G)
    float acc[AS_G] = {0.0f, 0.0f, 0.0f};  // thread tid owns dim tid
    long long kvs = (long long)nkv * AS_HD;
    for (int j0 = k0; j0 < k1; j0 += AS_KEYS) {
        int nk = min(AS_KEYS, k1 - j0);
        __syncthreads();
        // stage K and V: AS_KEYS rows of 128 halves = 64 u32 per row
        if (kvd) {
            for (int i = tid; i < AS_KEYS * 16; i += blockDim.x) {
                int kk = i >> 4, g = i & 15;
                float kf[8], vf[8];
                if (kk < nk) {
                    kv_load(kvd, 0, j0 + kk, pos, kh, g * 8, 8, kf);
                    kv_load(kvd, 1, j0 + kk, pos, kh, g * 8, 8, vf);
                } else {
                    for (int u = 0; u < 8; ++u) kf[u] = vf[u] = 0.0f;
                }
                for (int u = 0; u < 8; ++u) { ks[kk][g * 8 + u] = f2h(kf[u]); vs[kk][g * 8 + u] = f2h(vf[u]); }
            }
        } else
        for (int i = tid; i < AS_KEYS * 64; i += blockDim.x) {
            int kk = i >> 6, c = i & 63;
            u32 kv = 0, vv = 0;
            if (kk < nk) {
                long long base = (long long)((j0 + kk) % cache_len) * kvs + kh * AS_HD;
                kv = ((const u32*)(kcache + base))[c];
                vv = ((const u32*)(vcache + base))[c];
            }
            ks[kk][2 * c] = (u16)kv;
            ks[kk][2 * c + 1] = (u16)(kv >> 16);
            ((u32*)vs[kk])[c] = vv;
        }
        __syncthreads();
        if (warp < AS_G) {
            // lane = key; head = warp
            float s = -1e30f;
            if (lane < nk) {
                float dot = 0.0f;
                #pragma unroll 8
                for (int c = 0; c < AS_HD; ++c) dot += qs[warp][c] * h2f(ks[lane][c]);
                int d = pos - (j0 + lane);
                if (d < extent) {
                    const float* rb = rel_bias + (long long)d * nrel;
                    for (int i = 0; i < nrel; ++i) dot += rb[i] * rs[warp][i];
                }
                s = dot;
            }
            float mx = warp_max(s);
            float mn = fmaxf(m, mx);
            float p = lane < nk ? __expf(s - mn) : 0.0f;
            float c = __expf(m - mn);
            l = l * c + warp_sum(p);
            m = mn;
            P[warp][lane] = p;
            if (lane == 0) corr[warp] = c;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < AS_G; ++h) {
            float a = acc[h] * corr[h];
            for (int kk = 0; kk < nk; ++kk) a += P[h][kk] * h2f(vs[kk][tid]);
            acc[h] = a;
        }
    }
    if (warp < AS_G && lane == 0) {
        part_ml[((long long)(h0 + warp) * nsplit + sp) * 2] = m;
        part_ml[((long long)(h0 + warp) * nsplit + sp) * 2 + 1] = l;
    }
    #pragma unroll
    for (int h = 0; h < AS_G; ++h) part_acc[((long long)(h0 + h) * nsplit + sp) * AS_HD + tid] = acc[h];
}

// softcap the logits, then greedy (temp <= 0) or sample from softmax(logits / temp) with a counter-based RNG;
// writes the next token, records it at gen[pos], pos++. One CTA of 1024 threads.
__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
extern "C" __global__ void logits_sample(float* logits, int n, float cap, const float* temp_p, u64* rng, int* d_tok, int* d_pos,
                                         int* gen) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float wsum[32];
    __shared__ float s_best, s_u;
    __shared__ int s_idx;
    const float temp = temp_p[0];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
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
    if (lane == 0) { bv[w] = best; bi[w] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < nw; ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        s_best = best;
        s_idx = bidx;
    }
    __syncthreads();
    if (temp > 0.0f) {
        // each thread owns a contiguous chunk; scan of the chunk sums finds the sampled index
        float mx = s_best, inv_t = 1.0f / temp;
        int per = (n + blockDim.x - 1) / blockDim.x;
        int b0 = threadIdx.x * per, b1 = min(n, b0 + per);
        float local = 0.0f;
        for (int i = b0; i < b1; ++i) local += __expf((logits[i] - mx) * inv_t);
        // inclusive scan across the block
        float x = local;
        for (int o = 1; o < 32; o <<= 1) {
            float y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        if (w == 0) {
            float y = lane < nw ? wsum[lane] : 0.0f;
            for (int o = 1; o < 32; o <<= 1) {
                float z = __shfl_up_sync(0xffffffffu, y, o);
                if (lane >= o) y += z;
            }
            if (lane < nw) wsum[lane] = y;
        }
        __syncthreads();
        float incl = x + (w > 0 ? wsum[w - 1] : 0.0f);
        float excl = incl - local;
        if (threadIdx.x == 0) {
            u64 st = rng[0];
            rng[0] = st + 1;
            u64 r = splitmix64(st);
            s_u = (float)((r >> 40) * (1.0 / 16777216.0)) * wsum[nw - 1];
        }
        __syncthreads();
        float u = s_u;
        if (u >= excl && u < incl && b0 < b1) {
            float acc = excl;
            int pick = b1 - 1;
            for (int i = b0; i < b1; ++i) {
                acc += __expf((logits[i] - mx) * inv_t);
                if (acc > u) { pick = i; break; }
            }
            s_idx = pick;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int pos = d_pos[0];
        d_tok[0] = s_idx;
        gen[pos] = s_idx;
        d_pos[0] = pos + 1;
    }
}

// out[h][d] = sum_s acc_s exp(m_s - M) / (exp(sink - M) + sum_s l_s exp(m_s - M)) * sigmoid(gate)
extern "C" __global__ void attn_combine(const float* part_ml, const float* part_acc, const float* sinks,
                                        const float* gate, float* out, int nsplit) {
    int h = blockIdx.x, tid = threadIdx.x;
    float sink = sinks[h];
    float M = sink;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, part_ml[((long long)h * nsplit + s) * 2]);
    float L = __expf(sink - M), o = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        float ms = part_ml[((long long)h * nsplit + s) * 2];
        float c = __expf(ms - M);
        L += part_ml[((long long)h * nsplit + s) * 2 + 1] * c;
        o += part_acc[((long long)h * nsplit + s) * AS_HD + tid] * c;
    }
    int i = h * AS_HD + tid;
    out[i] = o / L * sigm(gate[i]);
}

// per row of logits [rows][stride]: softcap, NLL of the target, argmax. One CTA per row.
extern "C" __global__ void nll_rows(const float* logits, int n, int stride, float cap, const int* targets, float* nll,
                                    int* am) {
    __shared__ float red[32];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* lg = logits + (long long)blockIdx.x * stride;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float best = -1e30f;
    int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i];
        if (v > best) { best = v; bidx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { bv[w] = best; bi[w] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < nw; ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        bv[0] = best;
        bi[0] = bidx;
    }
    __syncthreads();
    float mx = bv[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i];
        sum += __expf(v - mx);
    }
    sum = block_sum(sum, red);
    if (threadIdx.x == 0) {
        int tg = targets[blockIdx.x];
        float vt = cap > 0.0f ? cap * tanhf(lg[tg] / cap) : lg[tg];
        nll[blockIdx.x] = mx + logf(sum) - vt;
        am[blockIdx.x] = bi[0];
    }
}
