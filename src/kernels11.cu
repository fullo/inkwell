// =============================================================================================
// speculative verification: per row of logits, the probability of the drafted token and samples from the
// distribution (full, and without the drafted token) for exact rejection sampling with a one-hot draft.
// out[r*4 + 0] = p(draft), [1] = token ~ p without the draft (as float bits), [2] = token ~ p, [3] = argmax
// =============================================================================================

// sample from the (unnormalized) exp((l - mx) * it) over [0, n), skipping `skip`; whole CTA (256 threads)
__device__ int block_sample(const float* lg, int n, float mx, float it, int skip, float u01, float* red, float* s_tot,
                            int* s_pick) {
    int per = (n + blockDim.x - 1) / blockDim.x;
    int b0 = threadIdx.x * per, b1 = min(n, b0 + per);
    float local = 0.0f;
    for (int i = b0; i < b1; ++i)
        if (i != skip) local += __expf((lg[i] - mx) * it);
    // exclusive scan across the block (256 = 8 warps)
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float x = local;
    for (int o = 1; o < 32; o <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) red[w] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int k = 0; k < (int)(blockDim.x >> 5); ++k) { float v = red[k]; red[k] = acc; acc += v; }
        *s_tot = acc;
        *s_pick = -1;
    }
    __syncthreads();
    float incl = x + red[w], excl = incl - local;
    float u = u01 * (*s_tot);
    if (u >= excl && u < incl) {
        float acc = excl;
        int pick = b1 - 1;
        for (int i = b0; i < b1; ++i) {
            if (i == skip) continue;
            acc += __expf((lg[i] - mx) * it);
            if (acc > u) { pick = i; break; }
        }
        *s_pick = pick;
    }
    __syncthreads();
    int r = *s_pick;
    __syncthreads();
    return r;
}

extern "C" __global__ void spec_rows(float* logits, int n, int stride, float cap, const float* temp_p, const u64* rng,
                                     const int* drafts, float* out) {
    __shared__ float red[32];
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float s_tot;
    __shared__ int s_pick;
    float* lg = logits + (long long)blockIdx.x * stride;
    int d = drafts[blockIdx.x];
    float temp = temp_p[0];
    float best = -1e30f;
    int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = cap > 0.0f ? cap * tanhf(lg[i] / cap) : lg[i];
        lg[i] = v;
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
        bv[0] = best;
        bi[0] = bidx;
    }
    __syncthreads();
    float mx = bv[0];
    int am = bi[0];
    if (temp <= 0.0f) {
        if (threadIdx.x == 0) {
            float* o = out + blockIdx.x * 4;
            o[0] = (d == am) ? 1.0f : 0.0f;
            o[1] = __int_as_float(am);
            o[2] = __int_as_float(am);
            o[3] = __int_as_float(am);
        }
        return;
    }
    float it = 1.0f / temp;
    u64 base = rng[0] + 7919ull * blockIdx.x;
    float u1 = (float)((splitmix64(base * 2 + 1) >> 40) * (1.0 / 16777216.0));
    float u2 = (float)((splitmix64(base * 2 + 2) >> 40) * (1.0 / 16777216.0));
    int full = block_sample(lg, n, mx, it, -1, u1, red, &s_tot, &s_pick);
    float z = s_tot;
    int excl = d >= 0 ? block_sample(lg, n, mx, it, d, u2, red, &s_tot, &s_pick) : full;
    if (threadIdx.x == 0) {
        float* o = out + blockIdx.x * 4;
        o[0] = d >= 0 ? __expf((lg[d] - mx) * it) / z : 0.0f;
        o[1] = __int_as_float(excl < 0 ? am : excl);
        o[2] = __int_as_float(full < 0 ? am : full);
        o[3] = __int_as_float(am);
    }
}

extern "C" __global__ void rng_bump(u64* rng, unsigned long long by) { rng[0] += by; }
