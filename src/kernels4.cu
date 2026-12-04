// =============================================================================================
// int8-dot GEMVs for the dense weights (Q8_0, Q6_K, Q5_K, Q4_K) with rows staged in shared memory,
// several matrices per launch; and the fused MoE router + top-k.
// =============================================================================================

#define STAGE_DENSE 0

// quantize n floats to int8 per 32 with the scale and the block sum (d * sum q). grid (1, nvec)
extern "C" __global__ void quant_q8s(const float* x, signed char* xq, float* xd, float* xs, int n) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    x += (long long)blockIdx.y * n;
    xq += (long long)blockIdx.y * n;
    xd += (long long)blockIdx.y * (n / 32);
    xs += (long long)blockIdx.y * (n / 32);
    for (int b = w; b < n / 32; b += nw) {
        float v = x[b * 32 + lane];
        float d = warp_max(fabsf(v)) / 127.0f;
        int q = d > 0.0f ? __float2int_rn(v / d) : 0;
        xq[b * 32 + lane] = (signed char)q;
        int sq = __reduce_add_sync(0xffffffffu, q);
        if (lane == 0) { xd[b] = d; xs[b] = d * sq; }
    }
}

__device__ __forceinline__ int ld32a2(const u8* p) {  // 2-byte aligned 32-bit load
    const u16* h = (const u16*)p;
    return (int)((u32)h[0] | ((u32)h[1] << 16));
}

// units: Q8_0 a block of 32; Q6_K 16 elements (one scale); Q5_K / Q4_K 32 elements (one scale/min)
template <int T>
__device__ __forceinline__ int kunits(int cols) { return T == T_Q6_K ? cols / 16 : cols / 32; }

template <int T>
__device__ __forceinline__ float kunit_dot(const u8* __restrict__ row, int u, const int* __restrict__ xq,
                                           const float* __restrict__ xd, const float* __restrict__ xs) {
    if constexpr (T == T_Q8_0) {
        const u8* b = row + u * 34;
        float d = h2f(ld16(b));
        const int* x = xq + u * 8;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s = __dp4a(ld32a2(b + 2 + 4 * k), __ldg(&x[k]), s);
        return s * d * __ldg(&xd[u]);
    } else if constexpr (T == T_Q6_K) {
        const u8* b = row + (u >> 4) * 210;
        int e0 = (u & 15) * 16, n = e0 >> 7, ee = e0 & 127, quad = ee >> 5, l0 = ee & 31;
        const u8* ql = b + n * 64 + l0 + (quad & 1) * 32;
        const u8* qh = b + 128 + n * 32 + l0;
        float d = h2f(ld16(b + 208)) * (float)((const signed char*)(b + 192 + n * 8))[(l0 >> 4) + 2 * quad];
        int shl = 4 * (quad >> 1), shh = 2 * quad;
        const int* x = xq + u * 4;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            u32 lo = ((u32)ld32a2(ql + 4 * k) >> shl) & 0x0f0f0f0fu;
            u32 hi = (((u32)ld32a2(qh + 4 * k) >> shh) & 0x03030303u) << 4;
            s = __dp4a((int)__vsub4(lo | hi, 0x20202020u), __ldg(&x[k]), s);
        }
        return s * d * __ldg(&xd[u >> 1]);
    } else {  // Q5_K, Q4_K: 32 elements of sub-block j = u & 7
        const int bs = T == T_Q4_K ? 144 : 176;
        const u8* b = row + (u >> 3) * bs;
        int j = u & 7, j64 = j >> 1, hi = j & 1;
        int sc, m;
        scale_min_k4(j, b + 4, &sc, &m);
        float d = h2f(ld16(b)) * sc, dm = h2f(ld16(b + 2)) * m;
        const u8* ql = b + (T == T_Q4_K ? 16 : 48) + j64 * 32;
        const int* x = xq + u * 8;
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            u32 q = ((u32)ld32a2(ql + 4 * k) >> (4 * hi)) & 0x0f0f0f0fu;
            if constexpr (T == T_Q5_K) q |= (((u32)ld32a2(b + 16 + 4 * k) >> j) & 0x01010101u) << 4;
            s = __dp4a((int)q, __ldg(&x[k]), s);
        }
        return d * s * __ldg(&xd[u]) - dm * __ldg(&xs[u]);
    }
}

// Several GEMVs per launch, rows staged in shared memory. Job: {W, xq, y, type | row_bytes << 8,
// rows | cols << 32, first CTA, xd, xs}; each CTA takes `rpc` rows of one job.
struct QJob { u64 W, xq, y, tr, rc, cta, xd, xs; };

template <int T>
__device__ __forceinline__ void qjob_rows(const u8* base, int nr, int row_bytes, int cols, const int* xq, const float* xd,
                                          const float* xs, float* y) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int U = kunits<T>(cols);
    for (int r = warp; r < nr; r += nw) {
        const u8* rowp = base + (long long)r * row_bytes;
        float acc = 0.0f;
        for (int u = lane; u < U; u += 32) acc += kunit_dot<T>(rowp, u, xq, xd, xs);
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

// BF16 / F32 rows read in float against the dequantized int8 input
template <int T>
__device__ __forceinline__ void fjob_rows(const u8* base, int nr, int row_bytes, int cols, const signed char* xq,
                                          const float* xd, float* y) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int r = warp; r < nr; r += nw) {
        const u8* rowp = base + (long long)r * row_bytes;
        float acc = 0.0f;
        for (int i = lane; i < cols; i += 32) {
            float w = T == T_BF16 ? bf2f(((const u16*)rowp)[i]) : ((const float*)rowp)[i];
            acc += w * (float)xq[i] * xd[i >> 5];
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = acc;
    }
}

extern "C" __global__ void gemv_qmulti(const QJob* jobs, int njobs, int rpc) {
    extern __shared__ uint4 sm4[];
    int jb = 0;
    while (jb + 1 < njobs && (int)jobs[jb + 1].cta <= (int)blockIdx.x) ++jb;
    QJob J = jobs[jb];
    int type = (int)(J.tr & 0xff), row_bytes = (int)(J.tr >> 8);
    int rows = (int)(J.rc & 0xffffffffu), cols = (int)(J.rc >> 32);
    int r0 = (blockIdx.x - (int)J.cta) * rpc;
    int nr = min(rpc, rows - r0);
    const u8* src = (const u8*)J.W + (long long)r0 * row_bytes;
    const u8* base = src;
    if (STAGE_DENSE) {
        unsigned long long a0 = (unsigned long long)src & ~15ull;
        int off = (int)((unsigned long long)src - a0);
        int nvec = (off + nr * row_bytes + 15) >> 4;
        const uint4* g4 = (const uint4*)a0;
        for (int i = threadIdx.x; i < nvec; i += blockDim.x) sm4[i] = __ldg(&g4[i]);
        __syncthreads();
        base = (const u8*)sm4 + off;
    }
    const int* xq = (const int*)J.xq;
    const float* xd = (const float*)J.xd;
    const float* xs = (const float*)J.xs;
    float* y = (float*)J.y + r0;
    switch (type) {
        case T_Q8_0: qjob_rows<T_Q8_0>(base, nr, row_bytes, cols, xq, xd, xs, y); break;
        case T_Q6_K: qjob_rows<T_Q6_K>(base, nr, row_bytes, cols, xq, xd, xs, y); break;
        case T_Q5_K: qjob_rows<T_Q5_K>(base, nr, row_bytes, cols, xq, xd, xs, y); break;
        case T_Q4_K: qjob_rows<T_Q4_K>(base, nr, row_bytes, cols, xq, xd, xs, y); break;
        case T_BF16: fjob_rows<T_BF16>(base, nr, row_bytes, cols, (const signed char*)xq, xd, y); break;
        default: fjob_rows<T_F32>(base, nr, row_bytes, cols, (const signed char*)xq, xd, y); break;
    }
}

// MoE router (F32 [n_exp][n]) and top-k in one launch: one CTA per expert row, the last CTA to finish
// does the selection. counter must start at 0; the last CTA resets it.
extern "C" __global__ void router_topk(const float* W, const float* x, float* logits, const float* bias, int* ids,
                                       float* weights, int n_exp, int k, float wscale, int n, unsigned* counter,
                                       signed char* xq, float* xd) {
    __shared__ float red[32];
    __shared__ bool last;
    int e = blockIdx.x;
    if (xq && threadIdx.x < 32) {
        // x quantized for the experts (as quant_q8), one group of 32 per CTA: saves a launch
        for (int b = e; b < n / 32; b += gridDim.x) {
            float v = x[b * 32 + threadIdx.x];
            float d = warp_max(fabsf(v)) / 127.0f;
            xq[b * 32 + threadIdx.x] = (signed char)(d > 0.0f ? __float2int_rn(v / d) : 0);
            if (threadIdx.x == 0) xd[b] = d;
        }
    }
    const float4* w4 = (const float4*)(W + (long long)e * n);
    const float4* x4 = (const float4*)x;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
        float4 a = __ldg(&w4[i]), b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) {
        logits[e] = acc;
        __threadfence();
        unsigned done = atomicAdd(counter, 1u);
        last = done == (unsigned)n_exp - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    int lane = threadIdx.x;
    float p[4], sel[4];
    for (int j = 0; j < 4; ++j) {
        int ee = lane + 32 * j;
        float lg = ee < n_exp ? *((volatile float*)&logits[ee]) : 0.0f;
        p[j] = ee < n_exp ? sigm(lg) : 0.0f;
        sel[j] = ee < n_exp ? p[j] + bias[ee] : -1e30f;
    }
    float sum = 0.0f;
    float cp[16];
    int ce[16];
    for (int t = 0; t < k; ++t) {
        float bv = -1e30f;
        int be = 0x7fffffff;
        for (int j = 0; j < 4; ++j) {
            int ee = lane + 32 * j;
            if (sel[j] > bv || (sel[j] == bv && ee < be)) { bv = sel[j]; be = ee; }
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
        ce[t] = be;
        cp[t] = pe;
        sum += pe;
    }
    if (lane == 0) {
        for (int t = 0; t < k; ++t) { ids[t] = ce[t]; weights[t] = cp[t] / (sum + 1e-20f) * wscale; }
        *counter = 0;
    }
}
