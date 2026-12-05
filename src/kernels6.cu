// =============================================================================================
// split-K decode attention (flash-decoding): one CTA per (kv head, key chunk) serving the GQA
// group of query heads, K/V tiles staged in shared memory; then a combine kernel.
// =============================================================================================
#define AS_KEYS 32
#define AS_G 3     // query heads per kv head
#define AS_HD 128

// Decode attention, split-K (flash-decoding). Each CTA takes 1/nsplit of the keys visible NOW (window or 0 .. pos),
// split evenly at run time, so a fixed grid (CUDA graph) covers any length. In a warp, 8 lanes share one key: lane c
// holds dims c*16 .. c*16+15, so a key row is read with one contiguous vector load per lane (64 B per key in q4,
// 128 B in q8). A warp walks 16-key tiles (4 steps of 4 keys); all K and V loads of a tile are issued before use.
// fp32 dot products and accumulators, online softmax per warp; warps merge at the end.
#define DS_IT 4
#ifndef AS_MINB
#define AS_MINB 4  // attn_split_dq: CTAs per SM the register budget must allow (202 registers left 2; the fp32
                   // attn_split stays uncapped: capped, its q8 path spills and runs 6x slower)
#endif
#define DS_TK (DS_IT * 4)  // keys per warp tile
struct DsRaw { uint4 w; float s; int q4; };
__device__ __forceinline__ DsRaw ds_load(const KVD* d, int isv, int j, int last, int h, int c) {
    DsRaw r;
    if (d->r8 > 0 && last - j < d->r8) {
        long long row = (long long)(j % d->r8) * d->nkv + h;
        r.s = h2f(((const u16*)d->s8[isv])[row * 4 + (c >> 1)]);
        r.w = *(const uint4*)((const signed char*)d->q8[isv] + row * 128 + c * 16);
        r.q4 = 0;
    } else {
        long long row = (long long)j * d->nkv + h;
        r.s = h2f(((const u16*)d->s4[isv])[row * 4 + (c >> 1)]);
        uint2 w = *(const uint2*)((const u8*)d->q4[isv] + row * 64 + c * 8);
        r.w = make_uint4(w.x, w.y, 0, 0);
        r.q4 = 1;
    }
    return r;
}
// the 16 integers of a raw chunk as floats (q4: 0..15 without the -8 offset; q8: -128..127)
__device__ __forceinline__ void ds_ints(const DsRaw& r, float* x) {
    // integer -> float without the conversion unit (a quarter-rate pipe that bounded this kernel): the byte goes into
    // the mantissa of 2^23 (one byte permute), then one subtraction. Exact, same values as (float)(int).
    if (r.q4) {
        u32 w[2] = {r.w.x, r.w.y};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const u32 lo = w[k] & 0x0f0f0f0fu, hi = (w[k] >> 4) & 0x0f0f0f0fu;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = __int_as_float((int)__byte_perm(lo, 0x4b000000u, 0x7440 + i)) - 8388608.0f;
                x[8 * k + 2 * i + 1] = __int_as_float((int)__byte_perm(hi, 0x4b000000u, 0x7440 + i)) - 8388608.0f;
            }
        }
    } else {
        u32 w[4] = {r.w.x ^ 0x80808080u, r.w.y ^ 0x80808080u, r.w.z ^ 0x80808080u, r.w.w ^ 0x80808080u};
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[4 * k + i] = __int_as_float((int)__byte_perm(w[k], 0x4b000000u, 0x7440 + i)) - 8388736.0f;
    }
}

// DQ (v0.6, quantized caches only): the Q.K products in integers with dp4a. Q is quantized to int8 per lane and
// head (16 dims, one scale), the 4-bit keys go in as their nibbles (masked, no conversion) and the 8-bit keys as
// they are; the -8 offset of q4 is applied through the sum of the quantized Q. Four dp4a per head replace sixteen
// int->float conversions and sixteen FMAs. The P.V side is unchanged (fp32).
template <bool DQ>
__device__ __forceinline__ void attn_split_impl(const float* q, const float* r, const u16* kcache, const u16* vcache,
                                      const float* rel_bias, const int* d_pos, float* part_ml, float* part_acc,
                                      int nh, int nkv, int nrel, int extent, int window, int cache_len, float scale,
                                      int chunk_unused, int nsplit, const KVD* kvd) {
    __shared__ float wm[4][AS_G], wl[4][AS_G];
    __shared__ float wacc[4][AS_G][AS_HD];
    (void)chunk_unused;
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 3, c = lane & 7;  // key slot in a step, 16-dim chunk
    const int pos = d_pos[0];
    const int first = window > 0 ? max(0, pos - window + 1) : 0;
    const int len = pos + 1 - first;
    const int chunk = ((len + nsplit - 1) / nsplit + 31) & ~31;
    const int k0 = first + sp * chunk, k1 = min(pos + 1, k0 + chunk);
    const int h0 = kh * AS_G;
    if (k0 >= k1) {
        if (tid < AS_G) {
            part_ml[((long long)(h0 + tid) * nsplit + sp) * 2] = -1e30f;
            part_ml[((long long)(h0 + tid) * nsplit + sp) * 2 + 1] = 0.0f;
        }
        for (int i = tid; i < AS_G * AS_HD; i += blockDim.x)
            part_acc[((long long)(h0 + i / AS_HD) * nsplit + sp) * AS_HD + (i % AS_HD)] = 0.0f;
        return;
    }
    float qv[AS_G][16], qsum[AS_G];
    #pragma unroll
    for (int h = 0; h < AS_G; ++h) {
        const float4* qp = (const float4*)(q + (h0 + h) * AS_HD + c * 16);
        qsum[h] = 0.0f;
        #pragma unroll
        for (int i4 = 0; i4 < 4; ++i4) {
            float4 t = qp[i4];
            qv[h][4 * i4] = t.x * scale; qv[h][4 * i4 + 1] = t.y * scale;
            qv[h][4 * i4 + 2] = t.z * scale; qv[h][4 * i4 + 3] = t.w * scale;
            qsum[h] += qv[h][4 * i4] + qv[h][4 * i4 + 1] + qv[h][4 * i4 + 2] + qv[h][4 * i4 + 3];
        }
    }
    // DQ: the lane's 16 dims of each head as int8 (scale qd): natural order (q8 keys) and even/odd dims (q4 nibbles)
    float qd[AS_G];
    int qn[AS_G][4], qe[AS_G][2], qo[AS_G][2], qis[AS_G];
    if constexpr (DQ) {
        #pragma unroll
        for (int h = 0; h < AS_G; ++h) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(qv[h][i]));
            qd[h] = am / 127.0f;
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            int qi[16];
            qis[h] = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { qi[i] = __float2int_rn(qv[h][i] * inv); qis[h] += qi[i]; }
            auto pk = [](int a, int b, int c2, int d2) { return (int)((a & 0xff) | ((b & 0xff) << 8) | ((c2 & 0xff) << 16) | ((u32)(d2 & 0xff) << 24)); };
            #pragma unroll
            for (int k = 0; k < 4; ++k) qn[h][k] = pk(qi[4 * k], qi[4 * k + 1], qi[4 * k + 2], qi[4 * k + 3]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                qe[h][k] = pk(qi[8 * k], qi[8 * k + 2], qi[8 * k + 4], qi[8 * k + 6]);
                qo[h][k] = pk(qi[8 * k + 1], qi[8 * k + 3], qi[8 * k + 5], qi[8 * k + 7]);
            }
        }
    }
    const long long kvs = (long long)nkv * AS_HD;
    float m[AS_G], l[AS_G], vsum[AS_G], acc[AS_G][16];
    #pragma unroll
    for (int h = 0; h < AS_G; ++h) {
        m[h] = -1e30f;
        l[h] = 0.0f;     // this lane group's keys only
        vsum[h] = 0.0f;  // sum of p*s over q4 values (their -8 offset is applied at the end)
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[h][i] = 0.0f;
    }
    for (int j0 = k0 + warp * DS_TK; j0 < k1; j0 += 4 * DS_TK) {
        const int nk = min(DS_TK, k1 - j0);
        float sc[DS_IT][AS_G];
        if (kvd) {
            DsRaw kr[DS_IT];
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                int jj = min(j0 + it * 4 + g, k1 - 1);
                kr[it] = ds_load(kvd, 0, jj, pos, kh, c);
            }
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                if constexpr (DQ) {
                    const uint4 w = kr[it].w;
                    if (kr[it].q4) {
                        const int lo0 = (int)(w.x & 0x0f0f0f0fu), hi0 = (int)((w.x >> 4) & 0x0f0f0f0fu);
                        const int lo1 = (int)(w.y & 0x0f0f0f0fu), hi1 = (int)((w.y >> 4) & 0x0f0f0f0fu);
                        #pragma unroll
                        for (int h = 0; h < AS_G; ++h) {
                            int dI = __dp4a(lo0, qe[h][0], __dp4a(hi0, qo[h][0], __dp4a(lo1, qe[h][1], __dp4a(hi1, qo[h][1], 0))));
                            sc[it][h] = kr[it].s * qd[h] * (float)(dI - 8 * qis[h]);
                        }
                    } else {
                        #pragma unroll
                        for (int h = 0; h < AS_G; ++h) {
                            int dI = __dp4a((int)w.x, qn[h][0], __dp4a((int)w.y, qn[h][1], __dp4a((int)w.z, qn[h][2], __dp4a((int)w.w, qn[h][3], 0))));
                            sc[it][h] = kr[it].s * qd[h] * (float)dI;
                        }
                    }
                } else {
                float x[16];
                ds_ints(kr[it], x);
                #pragma unroll
                for (int h = 0; h < AS_G; ++h) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) d += qv[h][i] * x[i];
                    sc[it][h] = kr[it].s * (kr[it].q4 ? d - 8.0f * qsum[h] : d);
                }
                }
            }
        } else if constexpr (!DQ) {
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                int jj = min(j0 + it * 4 + g, k1 - 1);
                const uint4* p = (const uint4*)(kcache + (long long)(jj % cache_len) * kvs + kh * AS_HD + c * 16);
                uint4 w0 = p[0], w1 = p[1];
                u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                #pragma unroll
                for (int h = 0; h < AS_G; ++h) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d += qv[h][2 * i] * h2f((u16)w[i]) + qv[h][2 * i + 1] * h2f((u16)(w[i] >> 16));
                    sc[it][h] = d;
                }
            }
        }
        // reduce over the 8 lanes of a key; relative bias for recent keys; mask past the end
        #pragma unroll
        for (int it = 0; it < DS_IT; ++it) {
            const int jj = j0 + it * 4 + g;
            const bool valid = it * 4 + g < nk;
            #pragma unroll
            for (int h = 0; h < AS_G; ++h) {
                float v = sc[it][h];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                sc[it][h] = v;
            }
            int dd = pos - jj;
            if (valid && dd < extent) {
                const float* rb = rel_bias + (long long)dd * nrel;
                for (int i = 0; i < nrel; ++i) {
                    float b = rb[i];
                    #pragma unroll
                    for (int h = 0; h < AS_G; ++h) sc[it][h] += b * r[(h0 + h) * nrel + i];
                }
            }
            if (!valid) {
                #pragma unroll
                for (int h = 0; h < AS_G; ++h) sc[it][h] = -1e30f;
            }
        }
        // online softmax step (warp-uniform max)
        float corr[AS_G], mn[AS_G];
        #pragma unroll
        for (int h = 0; h < AS_G; ++h) {
            float mx = sc[0][h];
            #pragma unroll
            for (int it = 1; it < DS_IT; ++it) mx = fmaxf(mx, sc[it][h]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            mn[h] = fmaxf(m[h], mx);
            corr[h] = __expf(m[h] - mn[h]);
            m[h] = mn[h];
            l[h] *= corr[h];
            vsum[h] *= corr[h];
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[h][i] *= corr[h];
        }
        // O += P V
        if (kvd) {
            DsRaw vr[DS_IT];
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                int jj = min(j0 + it * 4 + g, k1 - 1);
                vr[it] = ds_load(kvd, 1, jj, pos, kh, c);
            }
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                float x[16];
                ds_ints(vr[it], x);
                #pragma unroll
                for (int h = 0; h < AS_G; ++h) {
                    float pp = sc[it][h] <= -1e29f ? 0.0f : __expf(sc[it][h] - mn[h]);
                    l[h] += pp;
                    float ps = pp * vr[it].s;
                    if (vr[it].q4) vsum[h] += ps;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc[h][i] += ps * x[i];
                }
            }
        } else if constexpr (!DQ) {
            #pragma unroll
            for (int it = 0; it < DS_IT; ++it) {
                int jj = min(j0 + it * 4 + g, k1 - 1);
                const uint4* p = (const uint4*)(vcache + (long long)(jj % cache_len) * kvs + kh * AS_HD + c * 16);
                uint4 w0 = p[0], w1 = p[1];
                u32 w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                #pragma unroll
                for (int h = 0; h < AS_G; ++h) {
                    float pp = sc[it][h] <= -1e29f ? 0.0f : __expf(sc[it][h] - mn[h]);
                    l[h] += pp;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[h][2 * i] += pp * h2f((u16)w[i]);
                        acc[h][2 * i + 1] += pp * h2f((u16)(w[i] >> 16));
                    }
                }
            }
        }
    }
    // sum the 4 key slots (lanes c, c+8, c+16, c+24), then merge the 4 warps
    #pragma unroll
    for (int h = 0; h < AS_G; ++h) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 8);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 16);
        vsum[h] += __shfl_xor_sync(0xffffffffu, vsum[h], 8);
        vsum[h] += __shfl_xor_sync(0xffffffffu, vsum[h], 16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = acc[h][i];
            a += __shfl_xor_sync(0xffffffffu, a, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 16);
            acc[h][i] = a - 8.0f * vsum[h];
        }
        if (g == 0) {
            #pragma unroll
            for (int i4 = 0; i4 < 4; ++i4)
                *(float4*)&wacc[warp][h][c * 16 + 4 * i4] =
                    make_float4(acc[h][4 * i4], acc[h][4 * i4 + 1], acc[h][4 * i4 + 2], acc[h][4 * i4 + 3]);
        }
        if (lane == 0) { wm[warp][h] = m[h]; wl[warp][h] = l[h]; }
    }
    __syncthreads();
    // thread tid owns dim tid
    #pragma unroll
    for (int h = 0; h < AS_G; ++h) {
        float M = fmaxf(fmaxf(wm[0][h], wm[1][h]), fmaxf(wm[2][h], wm[3][h]));
        float L = 0.0f, o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float cw = __expf(wm[w][h] - M);
            L += wl[w][h] * cw;
            o += wacc[w][h][tid] * cw;
        }
        part_acc[((long long)(h0 + h) * nsplit + sp) * AS_HD + tid] = o;
        if (tid == 0) {
            part_ml[((long long)(h0 + h) * nsplit + sp) * 2] = M;
            part_ml[((long long)(h0 + h) * nsplit + sp) * 2 + 1] = L;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) attn_split(const float* q, const float* r, const u16* kcache, const u16* vcache,
                                      const float* rel_bias, const int* d_pos, float* part_ml, float* part_acc,
                                      int nh, int nkv, int nrel, int extent, int window, int cache_len, float scale,
                                      int chunk_unused, int nsplit, const KVD* kvd) {
    attn_split_impl<false>(q, r, kcache, vcache, rel_bias, d_pos, part_ml, part_acc, nh, nkv, nrel, extent, window, cache_len,
                           scale, chunk_unused, nsplit, kvd);
}
extern "C" __global__ void __launch_bounds__(128, AS_MINB) attn_split_dq(const float* q, const float* r, const u16* kcache, const u16* vcache,
                                      const float* rel_bias, const int* d_pos, float* part_ml, float* part_acc,
                                      int nh, int nkv, int nrel, int extent, int window, int cache_len, float scale,
                                      int chunk_unused, int nsplit, const KVD* kvd) {
    attn_split_impl<true>(q, r, kcache, vcache, rel_bias, d_pos, part_ml, part_acc, nh, nkv, nrel, extent, window, cache_len,
                          scale, chunk_unused, nsplit, kvd);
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
