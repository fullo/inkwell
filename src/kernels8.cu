// =============================================================================================
// flash-style prefill attention: one CTA per (kv head, tile of FQ queries) serving the 3 query heads of
// the GQA group; K/V tiles staged once in shared memory for all FQ*3 query rows; online softmax per row.
// =============================================================================================
#define FQ 16
#define FG 3
#define FR (FQ * FG)  // query rows per CTA
#define FK 32         // keys per tile
#define FD 128

extern "C" __global__ void attn_flash_b(const float* q, const float* r, const float* sinks, const float* gate,
                                        const u16* kcache, const u16* vcache, const float* rel_bias,
                                        const int* d_pos, float* out, int nh, int nkv, int nrel, int extent,
                                        int window, int cache_len, float scale, const KVD* kvd, int T) {
    extern __shared__ float sm[];
    float* Qs = sm;                       // [FR][FD+1]
    float* Ks = Qs + FR * (FD + 1);       // [FK][FD+1]
    float* Vs = Ks + FK * (FD + 1);       // [FK][FD]
    float* S = Vs + FK * FD;              // [FR][FK+1]
    float* Rs = S + FR * (FK + 1);        // [FR][16]
    float* M = Rs + FR * 16;              // [FR]
    float* L = M + FR;                    // [FR]
    float* C = L + FR;                    // [FR] correction of the tile
    int kh = blockIdx.x, qt = blockIdx.y, tid = threadIdx.x;
    int p0 = d_pos[0];
    int t0 = qt * FQ, nq = min(FQ, T - t0);
    int last = p0 + T - 1;
    // rows: row = qi * FG + g  (query t0+qi, head kh*FG+g)
    for (int i = tid; i < FR * FD; i += blockDim.x) {
        int row = i / FD, c = i % FD, qi = row / FG, g = row % FG;
        Qs[row * (FD + 1) + c] = qi < nq ? q[(long long)(t0 + qi) * nh * FD + (kh * FG + g) * FD + c] * scale : 0.0f;
    }
    for (int i = tid; i < FR * 16; i += blockDim.x) {
        int row = i / 16, c = i % 16, qi = row / FG, g = row % FG;
        Rs[i] = (qi < nq && c < nrel) ? r[(long long)(t0 + qi) * nh * nrel + (kh * FG + g) * nrel + c] : 0.0f;
    }
    if (tid < FR) { M[tid] = -1e30f; L[tid] = 0.0f; }
    // each thread owns output elements o = tid + k*blockDim (FR*FD / blockDim of them)
    const int NO = FR * FD / 128;
    float acc[NO];
    #pragma unroll
    for (int k = 0; k < NO; ++k) acc[k] = 0.0f;
    __syncthreads();
    int qlo = p0 + t0, qhi = p0 + t0 + nq - 1;
    int k_begin = window > 0 ? max(0, qlo - window + 1) : 0;
    int k_end = qhi + 1;
    long long kvs = (long long)nkv * FD;
    for (int j0 = k_begin; j0 < k_end; j0 += FK) {
        int nk = min(FK, k_end - j0);
        // stage K and V (as floats)
        if (kvd) {
            for (int i = tid; i < FK * 16; i += blockDim.x) {
                int kk = i >> 4, gq = i & 15;
                float kf[8], vf[8];
                if (kk < nk) {
                    kv_load(kvd, 0, j0 + kk, last, kh, gq * 8, 8, kf);
                    kv_load(kvd, 1, j0 + kk, last, kh, gq * 8, 8, vf);
                } else {
                    for (int u = 0; u < 8; ++u) kf[u] = vf[u] = 0.0f;
                }
                for (int u = 0; u < 8; ++u) { Ks[kk * (FD + 1) + gq * 8 + u] = kf[u]; Vs[kk * FD + gq * 8 + u] = vf[u]; }
            }
        } else {
            for (int i = tid; i < FK * 64; i += blockDim.x) {
                int kk = i >> 6, c2 = i & 63;
                u32 kv = 0, vv = 0;
                if (kk < nk) {
                    long long base = (long long)((j0 + kk) % cache_len) * kvs + kh * FD;
                    kv = ((const u32*)(kcache + base))[c2];
                    vv = ((const u32*)(vcache + base))[c2];
                }
                Ks[kk * (FD + 1) + 2 * c2] = h2f((u16)kv);
                Ks[kk * (FD + 1) + 2 * c2 + 1] = h2f((u16)(kv >> 16));
                Vs[kk * FD + 2 * c2] = h2f((u16)vv);
                Vs[kk * FD + 2 * c2 + 1] = h2f((u16)(vv >> 16));
            }
        }
        __syncthreads();
        // scores: FR x FK, 12 per thread (rows tid/32*12 .. , key tid%32)
        {
            int kk = tid & 31, rg = tid >> 5;  // 4 row groups of 12 rows
            for (int rr = 0; rr < FR / 4; ++rr) {
                int row = rg * (FR / 4) + rr;
                int qi = row / FG;
                int qp = p0 + t0 + qi, j = j0 + kk;
                float s = -1e30f;
                bool ok = qi < nq && kk < nk && j <= qp && (window <= 0 || qp - j < window);
                if (ok) {
                    const float* qr = Qs + row * (FD + 1);
                    const float* kr = Ks + kk * (FD + 1);
                    float a = 0.0f;
                    #pragma unroll 16
                    for (int c = 0; c < FD; ++c) a += qr[c] * kr[c];
                    int d = qp - j;
                    if (d < extent) {
                        const float* rb = rel_bias + (long long)d * nrel;
                        const float* rh = Rs + row * 16;
                        for (int i = 0; i < nrel; ++i) a += rb[i] * rh[i];
                    }
                    s = a;
                }
                S[row * (FK + 1) + kk] = s;
            }
        }
        __syncthreads();
        // online softmax per row: one warp handles 12 rows, lane = key
        {
            int lane = tid & 31, w = tid >> 5;
            for (int rr = 0; rr < FR / 4; ++rr) {
                int row = w * (FR / 4) + rr;
                float s = S[row * (FK + 1) + lane];
                float mx = warp_max(s);
                float mo = M[row];
                float mn = fmaxf(mo, mx);
                float p = s > -1e29f ? __expf(s - mn) : 0.0f;
                float sum = warp_sum(p);
                S[row * (FK + 1) + lane] = p;
                if (lane == 0) {
                    float c = __expf(mo - mn);
                    C[row] = c;
                    L[row] = L[row] * c + sum;
                    M[row] = mn;
                }
            }
        }
        __syncthreads();
        // O = O * C + P V
        #pragma unroll
        for (int k = 0; k < NO; ++k) {
            int o = tid + k * 128, row = o / FD, c = o % FD;
            float a = acc[k] * C[row];
            const float* pr = S + row * (FK + 1);
            for (int kk = 0; kk < nk; ++kk) a += pr[kk] * Vs[kk * FD + c];
            acc[k] = a;
        }
        __syncthreads();
    }
    // epilogue: sink in the denominator, gate
    #pragma unroll
    for (int k = 0; k < NO; ++k) {
        int o = tid + k * 128, row = o / FD, c = o % FD, qi = row / FG, g = row % FG;
        if (qi >= nq) continue;
        int t = t0 + qi, h = kh * FG + g;
        float sink = sinks[(long long)t * nh + h];
        float mx = fmaxf(M[row], sink);
        float den = L[row] * __expf(M[row] - mx) + __expf(sink - mx);
        long long idx = (long long)t * nh * FD + h * FD + c;
        out[idx] = acc[k] * __expf(M[row] - mx) / den * sigm(gate[idx]);
    }
}
