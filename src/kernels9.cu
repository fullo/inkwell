// =============================================================================================
// tensor-core prefill attention (mma.sync m16n8k16, f16 inputs, f32 accumulators), FlashAttention-2 style.
// One CTA = one kv head x TQ queries; its rows are the (query, head) pairs of the GQA group, 16 rows per warp.
// =============================================================================================
#define TQ 64
#define TR (TQ * 3)  // 192 rows, 12 warps
#define TK 64        // keys per tile
#define KST 136      // K tile row stride (halves)
#define VST 72       // transposed V tile row stride (halves)

// two floats -> packed f16x2 (lo in the low half), one instruction
__device__ __forceinline__ u32 cvt_h2(float lo, float hi) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ __forceinline__ void ldsm_x4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// 8 consecutive values (element e, a multiple of 8) of row (j, h) of the quantized K (isv 0) or V (isv 1) cache
// as 8 halves, with one vector load: same values as kv_load followed by f2h
__device__ __forceinline__ uint4 kv_load8h(const KVD* d, int isv, int j, int last, int h, int e) {
    uint4 o;
    if (d->r8 > 0 && last - j < d->r8) {
        long long row = (long long)(j % d->r8) * d->nkv + h;
        float s = h2f(((const u16*)d->s8[isv])[row * 4 + (e >> 5)]);
        uint2 w = *(const uint2*)((const signed char*)d->q8[isv] + row * 128 + e);
        u32 x[2] = {w.x, w.y}, y[4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            y[2 * k] = cvt_h2((float)(signed char)(x[k] & 0xff) * s, (float)(signed char)((x[k] >> 8) & 0xff) * s);
            y[2 * k + 1] = cvt_h2((float)(signed char)((x[k] >> 16) & 0xff) * s, (float)(signed char)(x[k] >> 24) * s);
        }
        o = make_uint4(y[0], y[1], y[2], y[3]);
    } else {
        long long row = (long long)j * d->nkv + h;
        float s = h2f(((const u16*)d->s4[isv])[row * 4 + (e >> 5)]);
        u32 w = *(const u32*)((const u8*)d->q4[isv] + row * 64 + (e >> 1));
        u32 y[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            u32 b = (w >> (8 * k)) & 0xff;
            y[k] = cvt_h2((float)((int)(b & 0xf) - 8) * s, (float)((int)(b >> 4) - 8) * s);
        }
        o = make_uint4(y[0], y[1], y[2], y[3]);
    }
    return o;
}

__device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two-pass sampler over the vocabulary. pass 1 (grid LS_CTAS x 256): softcap in place, per-CTA max / argmax.
#define LS_CTAS 96
extern "C" __global__ void lsamp1(float* logits, int n, float cap, float* part_max, int* part_idx) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    int per = (n + gridDim.x - 1) / gridDim.x;
    int b0 = blockIdx.x * per, b1 = min(n, b0 + per);
    float best = -1e30f;
    int bidx = b0;
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) {
        float v = logits[i];
        if (cap > 0.0f) { v = cap * tanhf(v / cap); logits[i] = v; }
        if (v > best) { best = v; bidx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { bv[w] = best; bi[w] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (bv[k] > best || (bv[k] == best && bi[k] < bidx)) { best = bv[k]; bidx = bi[k]; }
        part_max[blockIdx.x] = best;
        part_idx[blockIdx.x] = bidx;
    }
}
// pass 2 (grid LS_CTAS x 256): per-CTA sum of exp((l - gmax)/temp) (skipped when greedy)
extern "C" __global__ void lsamp2(const float* logits, int n, const float* temp_p, const float* part_max, float* part_sum) {
    __shared__ float red[32];
    __shared__ float gmax;
    float temp = temp_p[0];
    if (temp <= 0.0f) return;
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (int k = 0; k < (int)gridDim.x; ++k) m = fmaxf(m, part_max[k]);
        gmax = m;
    }
    __syncthreads();
    int per = (n + gridDim.x - 1) / gridDim.x;
    int b0 = blockIdx.x * per, b1 = min(n, b0 + per);
    float s = 0.0f, it = 1.0f / temp;
    for (int i = b0 + threadIdx.x; i < b1; i += blockDim.x) s += __expf((logits[i] - gmax) * it);
    s = block_sum(s, red);
    if (threadIdx.x == 0) part_sum[blockIdx.x] = s;
}
// pass 3 (1 CTA of 256): pick the CTA chunk, then the token inside it; write token, gen[pos], pos++
extern "C" __global__ void lsamp3(const float* logits, int n, const float* temp_p, u64* rng, const float* part_max,
                                  const int* part_idx, const float* part_sum, int nparts, int* d_tok, int* d_pos, int* gen) {
    __shared__ int s_pick;
    __shared__ float s_base, s_u, gmax;
    __shared__ int s_chunk;
    float temp = temp_p[0];
    if (threadIdx.x == 0) {
        float m = -1e30f;
        int idx = 0;
        for (int k = 0; k < nparts; ++k)
            if (part_max[k] > m) { m = part_max[k]; idx = part_idx[k]; }
        gmax = m;
        s_pick = idx;
        if (temp > 0.0f) {
            float z = 0.0f;
            for (int k = 0; k < nparts; ++k) z += part_sum[k];
            u64 st = rng[0];
            rng[0] = st + 1;
            float u = (float)((splitmix64(st) >> 40) * (1.0 / 16777216.0)) * z;
            float acc = 0.0f;
            int c = nparts - 1;
            for (int k = 0; k < nparts; ++k) {
                if (acc + part_sum[k] > u) { c = k; break; }
                acc += part_sum[k];
            }
            s_chunk = c;
            s_base = acc;
            s_u = u;
        }
    }
    __syncthreads();
    if (temp > 0.0f) {
        // the chunk is scanned by one warp: prefix sums of 32-element strips
        int per = (n + nparts - 1) / nparts;
        int b0 = s_chunk * per, b1 = min(n, b0 + per);
        if (threadIdx.x < 32) {
            int lane = threadIdx.x;
            float it = 1.0f / temp, acc = s_base;
            int pick = b1 - 1;
            bool found = false;
            for (int base = b0; base < b1 && !found; base += 32) {
                int i = base + lane;
                float e = i < b1 ? __expf((logits[i] - gmax) * it) : 0.0f;
                float x = e;
                for (int o = 1; o < 32; o <<= 1) {
                    float y = __shfl_up_sync(0xffffffffu, x, o);
                    if (lane >= o) x += y;
                }
                unsigned hit = __ballot_sync(0xffffffffu, i < b1 && acc + x > s_u);
                if (hit) {
                    pick = base + __ffs(hit) - 1;
                    found = true;
                }
                acc += __shfl_sync(0xffffffffu, x, 31);
            }
            if (lane == 0) s_pick = pick;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int pos = d_pos[0];
        d_tok[0] = s_pick;
        gen[pos] = s_pick;
        d_pos[0] = pos + 1;
    }
}

__device__ __forceinline__ u32 pack_h2(float a, float b) { return (u32)f2h(a) | ((u32)f2h(b) << 16); }

// key splits of one attn_tc_b launch: one per 8K keys of the last query, at most maxs (the grid's z size)
// With a few query rows (T <= 16, verification of drafted tokens) one split per 512 keys, so that the launch
// fills the GPU; splits past the keys of a sliding window stay empty and the merge gives them no weight.
__device__ __forceinline__ int attn_tc_splits(int p0, int T, int maxs) {
    if (T <= 16) return max(1, min(maxs, (p0 + T + 511) / 512));
    return max(1, min(maxs, (p0 + T + 8191) / 8192));
}

extern "C" __global__ void __launch_bounds__(384, 1) attn_tc_b(
    const float* q, const float* r, const float* sinks, const float* gate, const u16* kcache, const u16* vcache,
    const float* rel_bias, const int* d_pos, float* out, int nh, int nkv, int nrel, int extent, int window,
    int cache_len, float scale, const KVD* kvd, int T, float* pml, float* pacc) {
    __shared__ __align__(16) u16 Ks[TK * KST];
    __shared__ __align__(16) u16 Vs[TK * KST];  // V [key][dim], read transposed by ldmatrix
    __shared__ float Rsm[TR][16];
    const int kh = blockIdx.x, t0 = blockIdx.y * TQ, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
    const int p0 = d_pos[0];
    const int nq = min(TQ, T - t0);
    const int last = p0 + T - 1;
    for (int i = tid; i < TR * 16; i += blockDim.x) {
        int row = i >> 4, c = i & 15, qi = row / 3, g = row % 3;
        Rsm[row][c] = (qi < nq && c < nrel) ? r[(long long)(t0 + qi) * nh * nrel + (kh * 3 + g) * nrel + c] : 0.0f;
    }
    // this thread's two rows
    const int ra = warp * 16 + gid, rb = ra + 8;
    const int qa = ra / 3, qb = rb / 3;
    const bool va = qa < nq, vb = qb < nq;
    const int ha = kh * 3 + ra % 3, hb = kh * 3 + rb % 3;
    const int pa = p0 + t0 + qa, pb = p0 + t0 + qb;
    // Q fragments, 8 k16 steps over the 128 dims
    u32 qf[8][4];
    {
        const float* qra = q + (long long)(t0 + (va ? qa : 0)) * nh * 128 + ha * 128;
        const float* qrb = q + (long long)(t0 + (vb ? qb : 0)) * nh * 128 + hb * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c = ks * 16 + t4 * 2;
            qf[ks][0] = va ? pack_h2(qra[c] * scale, qra[c + 1] * scale) : 0u;
            qf[ks][1] = vb ? pack_h2(qrb[c] * scale, qrb[c + 1] * scale) : 0u;
            qf[ks][2] = va ? pack_h2(qra[c + 8] * scale, qra[c + 9] * scale) : 0u;
            qf[ks][3] = vb ? pack_h2(qrb[c + 8] * scale, qrb[c + 9] * scale) : 0u;
        }
    }
    float ma = -1e30f, mb = -1e30f, la = 0.0f, lb = 0.0f;
    float O[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
    int k_begin = window > 0 ? max(0, p0 + t0 - window + 1) : 0;
    int k_end = p0 + t0 + nq;
    // key splits (blockIdx.z, full layers at long context): this CTA takes one slice of the keys and writes an
    // unnormalized partial that attn_tc_merge combines
    const int ns = attn_tc_splits(p0, T, gridDim.z), sp = blockIdx.z;
    if (sp >= ns) return;
    if (ns > 1) {
        int chunk = ((k_end - k_begin + ns - 1) / ns + TK - 1) / TK * TK;
        k_begin = k_begin + sp * chunk;
        k_end = min(k_end, k_begin + chunk);
    }
    const long long kvs = (long long)nkv * 128;
    for (int j0 = k_begin; j0 < k_end; j0 += TK) {
        const int nk = min(TK, k_end - j0);
        __syncthreads();
        // stage K and V [key][dim] as f16: one 16-byte store per (key, 8 dims), vector loads of the quantized rows
        for (int i = tid; i < TK * 16; i += blockDim.x) {
            int kk = i >> 4, g8 = i & 15;
            uint4 k8 = make_uint4(0, 0, 0, 0), v8 = make_uint4(0, 0, 0, 0);
            if (kk < nk) {
                if (kvd) {
                    k8 = kv_load8h(kvd, 0, j0 + kk, last, kh, g8 * 8);
                    v8 = kv_load8h(kvd, 1, j0 + kk, last, kh, g8 * 8);
                } else {
                    long long base = (long long)((j0 + kk) % cache_len) * kvs + kh * 128 + g8 * 8;
                    k8 = *(const uint4*)(kcache + base);
                    v8 = *(const uint4*)(vcache + base);
                }
            }
            *(uint4*)(Ks + kk * KST + g8 * 8) = k8;
            *(uint4*)(Vs + kk * KST + g8 * 8) = v8;
        }
        __syncthreads();
        // two sub-tiles of 32 keys, each with its own online-softmax step (half the S registers)
        #pragma unroll 1
        for (int kb = 0; kb < TK; kb += 32) {
        if (kb >= nk) break;
        // S = Q K^T for this warp's 16 rows x 32 keys
        float S[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            S[n][0] = S[n][1] = S[n][2] = S[n][3] = 0.0f;
            const u16* kr = Ks + (kb + n * 8 + (lane & 7)) * KST + (lane >> 4) * 16 + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                u32 b[4];
                ldsm_x4(b, kr + ks * 16);
                mma16816(S[n], qf[ks], b[0], b[1]);
                mma16816(S[n], qf[ks + 1], b[2], b[3]);
            }
        }
        // masks, relative bias, online softmax (rows a: elements 0,1; rows b: 2,3)
        float mxa = -1e30f, mxb = -1e30f;
        bool any_bias_a = va && (pa - (j0 + nk - 1)) < extent, any_bias_b = vb && (pb - (j0 + nk - 1)) < extent;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                bool isb = e >= 2;
                int j = j0 + kb + n * 8 + t4 * 2 + (e & 1);
                int qp = isb ? pb : pa;
                bool ok = (isb ? vb : va) && (j - j0) < nk && j <= qp && (window <= 0 || qp - j < window);
                S[n][e] = ok ? S[n][e] : -1e30f;
            }
        }
        // (bias is added in a second pass to keep the row pointers simple)
        if (any_bias_a || any_bias_b) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (S[n][e] <= -1e29f) continue;
                    bool isb = e >= 2;
                    int j = j0 + kb + n * 8 + t4 * 2 + (e & 1);
                    int d = (isb ? pb : pa) - j;
                    if (d < extent) {
                        const float* rbv = rel_bias + (long long)d * nrel;
                        const float* rr = Rsm[isb ? rb : ra];
                        float s = 0.0f;
                        for (int i = 0; i < nrel; ++i) s += rbv[i] * rr[i];
                        S[n][e] += s;
                    }
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            mxa = fmaxf(mxa, fmaxf(S[n][0], S[n][1]));
            mxb = fmaxf(mxb, fmaxf(S[n][2], S[n][3]));
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        float na = fmaxf(ma, mxa), nb = fmaxf(mb, mxb);
        float ca = __expf(ma - na), cb = __expf(mb - nb);
        float sa = 0.0f, sb = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            S[n][0] = S[n][0] <= -1e29f ? 0.0f : __expf(S[n][0] - na);
            S[n][1] = S[n][1] <= -1e29f ? 0.0f : __expf(S[n][1] - na);
            S[n][2] = S[n][2] <= -1e29f ? 0.0f : __expf(S[n][2] - nb);
            S[n][3] = S[n][3] <= -1e29f ? 0.0f : __expf(S[n][3] - nb);
            sa += S[n][0] + S[n][1];
            sb += S[n][2] + S[n][3];
        }
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        sa += __shfl_xor_sync(0xffffffffu, sa, 2);
        sb += __shfl_xor_sync(0xffffffffu, sb, 1);
        sb += __shfl_xor_sync(0xffffffffu, sb, 2);
        la = la * ca + sa;
        lb = lb * cb + sb;
        ma = na;
        mb = nb;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            O[i][0] *= ca;
            O[i][1] *= ca;
            O[i][2] *= cb;
            O[i][3] *= cb;
        }
        // O += P V
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            u32 a[4] = {pack_h2(S[2 * s][0], S[2 * s][1]), pack_h2(S[2 * s][2], S[2 * s][3]),
                        pack_h2(S[2 * s + 1][0], S[2 * s + 1][1]), pack_h2(S[2 * s + 1][2], S[2 * s + 1][3])};
            const u16* vr = Vs + (kb + s * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * KST + (lane >> 4) * 8;
            #pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                u32 b[4];
                ldsm_x4_t(b, vr + nt * 8);
                mma16816(O[nt], a, b[0], b[1]);
                mma16816(O[nt + 1], a, b[2], b[3]);
            }
        }
        }
    }
    // epilogue: the sink joins the denominator; gate. With key splits: the partial (m, l, unnormalized O) instead
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        bool v = half ? vb : va;
        if (!v) continue;
        int qi = half ? qb : qa, h = half ? hb : ha;
        float m = half ? mb : ma, l = half ? lb : la;
        int t = t0 + qi;
        if (ns > 1) {
            long long row = ((long long)sp * T + t) * nh + h;
            if (t4 == 0) {
                pml[row * 2] = m;
                pml[row * 2 + 1] = l;
            }
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt)
                *(float2*)&pacc[row * 128 + nt * 8 + t4 * 2] = make_float2(O[nt][half * 2], O[nt][half * 2 + 1]);
            continue;
        }
        float sink = sinks[(long long)t * nh + h];
        float M = fmaxf(m, sink);
        float f = __expf(m - M) / (l * __expf(m - M) + __expf(sink - M));
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + t4 * 2;
            long long idx = (long long)t * nh * 128 + h * 128 + c;
            out[idx] = O[nt][half * 2] * f * sigm(gate[idx]);
            out[idx + 1] = O[nt][half * 2 + 1] * f * sigm(gate[idx + 1]);
        }
    }
}

// merge the key splits of attn_tc_b: out = sum_s O_s e^(m_s - M) / (e^(sink - M) + sum_s l_s e^(m_s - M)) * sigmoid(gate)
// grid (T, nh), 128 threads (one per dim); a no-op when the launch used a single split
extern "C" __global__ void attn_tc_merge(const float* pml, const float* pacc, const float* sinks, const float* gate,
                                         const int* d_pos, float* out, int nh, int T, int maxs) {
    const int t = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    const int ns = attn_tc_splits(d_pos[0], T, maxs);
    if (ns <= 1) return;
    float sink = sinks[(long long)t * nh + h];
    float M = sink;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pml[(((long long)s * T + t) * nh + h) * 2]);
    float L = __expf(sink - M), o = 0.0f;
    for (int s = 0; s < ns; ++s) {
        long long row = ((long long)s * T + t) * nh + h;
        float w = __expf(pml[row * 2] - M);
        L += pml[row * 2 + 1] * w;
        o += pacc[row * 128 + c] * w;
    }
    long long idx = (long long)t * nh * 128 + h * 128 + c;
    out[idx] = o / L * sigm(gate[idx]);
}
