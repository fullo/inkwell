// =============================================================================================
// LoRA on the attention output projection (lora.rs): y += B (A x), rank r <= 16, one block per token.
// A is [r][n_in], B is [n_out][r] with the scale already in it. *on == 0: the adapter is off and the kernel does
// nothing (it stays in the CUDA graph, so a request can switch it without a new capture).
// =============================================================================================
extern "C" __global__ void lora_add(const float* x, int n_in, const float* A, const float* B, int r, int n_out,
                                    float* y, const float* on) {
    if (*on == 0.0f) return;
    const float* xt = x + (size_t)blockIdx.x * n_in;
    float* yt = y + (size_t)blockIdx.x * n_out;
    __shared__ float red[16][32];
    __shared__ float u[16];
    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        float xi = xt[i];
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (j < r) acc[j] += A[(size_t)j * n_in + i] * xi;
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j < r) {
            float v = acc[j];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) red[j][warp] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < r) {
        float s = 0.0f;
        for (int w = 0; w < nw; w++) s += red[threadIdx.x][w];
        u[threadIdx.x] = s;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < n_out; o += blockDim.x) {
        float s = 0.0f;
        for (int j = 0; j < r; j++) s += B[(size_t)o * r + j] * u[j];
        yt[o] += s;
    }
}
