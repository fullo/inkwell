// =============================================================================================
// telemetry for the teaching console (/console). These kernels are recorded only while the console is open
// (Engine::set_trace), so the graphs used for benchmarks and normal serving do not contain them.
// =============================================================================================

// decode: copy the experts chosen at one visit (slot) and their weights out of the per-layer scratch,
// which the next layer overwrites
extern "C" __global__ void route_trace(const int* ids, const float* w, int* tids, float* tw, int slot, int k) {
    int t = threadIdx.x;
    if (t < k) {
        tids[slot * k + t] = ids[t];
        tw[slot * k + t] = w[t];
    }
}

// prefill: count how many (token, expert) assignments of a chunk go to each expert of one visit
extern "C" __global__ void route_hist_b(const int* ids, int n, int n_exp, int* hist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        int e = ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&hist[e], 1);
    }
}

// the 5 most likely next tokens and their probabilities (softcapped logits, temperature 1), before sampling.
// out: 5 ids (as int) then 5 probabilities. One CTA of 1024 threads.
extern "C" __global__ void top_alts(const float* logits, int n, float cap, float* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float s_mx, s_sum;
    __shared__ int picked[5];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    // max and sum of exp
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        mx = fmaxf(mx, v);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sv[wid] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = sv[0];
        for (int j = 1; j < nw; ++j) m = fmaxf(m, sv[j]);
        s_mx = m;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        sum += __expf(v - s_mx);
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();
    if (lane == 0) sv[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int j = 0; j < nw; ++j) s += sv[j];
        s_sum = s;
    }
    __syncthreads();
    // five rounds of argmax, skipping the ids already picked
    for (int r = 0; r < 5; ++r) {
        float best = -1e30f;
        int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            bool skip = false;
            for (int j = 0; j < r; ++j) skip |= picked[j] == i;
            if (skip) continue;
            float v = logits[i];
            if (cap > 0.0f) v = cap * tanhf(v / cap);
            if (v > best || (v == best && i < bi)) { best = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = best; si[wid] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = sv[0];
            int ib = si[0];
            for (int j = 1; j < nw; ++j)
                if (sv[j] > b || (sv[j] == b && si[j] < ib)) { b = sv[j]; ib = si[j]; }
            picked[r] = ib;
            ((int*)out)[r] = ib;
            out[5 + r] = __expf(b - s_mx) / s_sum;
        }
        __syncthreads();
    }
}
