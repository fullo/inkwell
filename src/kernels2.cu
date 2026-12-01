// =============================================================================================
// fused kernels (v2), appended after kernels.cu
// =============================================================================================

// Attention over the depth in one pass, optionally followed by an RMS norm with a weight per query.
// out[q] = mix (raw), outn[q] = rms_norm(out[q]) * w_q when outn != 0. One CTA of 1024 threads.
#define MIXQ 4
extern "C" __global__ void mix2(const float* pool, int i0, int i1, int i2, int i3, int i4, int i5, int nb,
                                const float* cur, const float* queries, int nq, float* out, int n,
                                const float* w0, const float* w1, const float* w2, float eps, float* outn) {
    __shared__ float red[MIX_MAXS * (MIXQ + 1)][32];
    __shared__ float tot[MIX_MAXS * (MIXQ + 1)];
    __shared__ float p[MIXQ][MIX_MAXS];
    int idx[6] = {i0, i1, i2, i3, i4, i5};
    int S = nb + 1;
    const float* st[MIX_MAXS];
    for (int s = 0; s < nb; ++s) st[s] = pool + (long long)idx[s] * n;
    st[nb] = cur;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int nv = S * (nq + 1);
    float acc[MIX_MAXS * (MIXQ + 1)];
    for (int k = 0; k < nv; ++k) acc[k] = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        for (int s = 0; s < S; ++s) {
            float x = st[s][i];
            acc[s] += x * x;
            for (int q = 0; q < nq; ++q) acc[S * (q + 1) + s] += x * queries[q * n + i];
        }
    }
    for (int k = 0; k < nv; ++k) {
        float v = warp_sum(acc[k]);
        if (lane == 0) red[k][w] = v;
    }
    __syncthreads();
    if (w == 0) {
        for (int k = 0; k < nv; ++k) {
            float v = lane < nw ? red[k][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0) tot[k] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < nq) {
        int q = threadIdx.x;
        float scale = rsqrtf((float)n), m = -1e30f, sc[MIX_MAXS];
        for (int s = 0; s < S; ++s) {
            float inv = rsqrtf(tot[s] / n + 1e-6f);
            sc[s] = tot[S * (q + 1) + s] * inv * scale;
            m = fmaxf(m, sc[s]);
        }
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { sc[s] = __expf(sc[s] - m); z += sc[s]; }
        for (int s = 0; s < S; ++s) p[q][s] = sc[s] / z * rsqrtf(tot[s] / n + 1e-6f);
    }
    __syncthreads();
    const float* ws[3] = {w0, w1, w2};
    float ss[MIXQ] = {0, 0, 0, 0};
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        for (int q = 0; q < nq; ++q) {
            float a = 0.0f;
            for (int s = 0; s < S; ++s) a += p[q][s] * st[s][i];
            out[q * n + i] = a;
            ss[q] += a * a;
        }
    }
    if (!outn) return;
    __syncthreads();
    for (int q = 0; q < nq; ++q) {
        float v = warp_sum(ss[q]);
        if (lane == 0) red[q][w] = v;
    }
    __syncthreads();
    if (w == 0)
        for (int q = 0; q < nq; ++q) {
            float v = lane < nw ? red[q][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0) tot[q] = rsqrtf(v / n + eps);
        }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        for (int q = 0; q < nq; ++q) outn[q * n + i] = out[q * n + i] * tot[q] * ws[q][i];
}

// loop controller, down projection: g[j][r] = W_j[r] . [rms(in_j), rms(msg_j)]; grid (rows/8, njobs), 256 threads
extern "C" __global__ void ctl_down(const float* in0, const float* in1, const float* in2, const float* m0,
                                    const float* m1, const float* m2, const float* W0, const float* W1,
                                    const float* W2, float* g, int rows, int n) {
    __shared__ float red[32];
    int j = blockIdx.y;
    const float* in = j == 0 ? in0 : j == 1 ? in1 : in2;
    const float* msg = j == 0 ? m0 : j == 1 ? m1 : m2;
    const float* W = j == 0 ? W0 : j == 1 ? W1 : W2;
    float a = 0.0f, b = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { a += in[i] * in[i]; b += msg[i] * msg[i]; }
    a = block_sum(a, red);
    __syncthreads();
    b = block_sum(b, red);
    float sa = rsqrtf(a / n + 1e-6f), sb = rsqrtf(b / n + 1e-6f);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const float* wr = W + (long long)r * 2 * n;
    float acc = 0.0f;
    for (int i = lane; i < n; i += 32) acc += wr[i] * in[i] * sa + wr[n + i] * msg[i] * sb;
    acc = warp_sum(acc);
    if (lane == 0) g[j * rows + r] = acc;
}

// loop controller, up projections and mix: out_j[i] = in - tanh(F_j[i].g_j)*in + tanh(G_j[i].g_j)*msg
// one warp per output element; grid (n/8, njobs), 256 threads
extern "C" __global__ void ctl_up(const float* in0, const float* in1, const float* in2, const float* m0,
                                  const float* m1, const float* m2, const float* G0, const float* G1, const float* G2,
                                  const float* F0, const float* F1, const float* F2, const float* g, float* o0,
                                  float* o1, float* o2, int rank, int n) {
    int j = blockIdx.y;
    const float* in = j == 0 ? in0 : j == 1 ? in1 : in2;
    const float* msg = j == 0 ? m0 : j == 1 ? m1 : m2;
    const float* G = j == 0 ? G0 : j == 1 ? G1 : G2;
    const float* F = j == 0 ? F0 : j == 1 ? F1 : F2;
    float* out = j == 0 ? o0 : j == 1 ? o1 : o2;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int i = blockIdx.x * 8 + warp;
    if (i >= n) return;
    const float* gj = g + j * rank;
    float ga = 0.0f, fo = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        float gv = gj[k];
        ga += G[(long long)i * rank + k] * gv;
        fo += F[(long long)i * rank + k] * gv;
    }
    ga = warp_sum(ga);
    fo = warp_sum(fo);
    if (lane == 0) out[i] = in[i] - tanhf(fo) * in[i] + tanhf(ga) * msg[i];
}

// Several plain GEMVs in one launch. Each job: {W, x, y, type | row_bytes << 8, rows | cols << 32, first CTA}
struct Job { u64 W, x, y, tr, rc, cta, pad0, pad1; };

template <int T>
__device__ __forceinline__ float row_dot(const u8* rowp, const float* xs, int G, int lane) {
    float acc = 0.0f;
    for (int g = lane; g < G; g += 32) {
        float v[8];
        deq8<T>(rowp, g, v);
        const float4* xp = (const float4*)(xs + g * 8);
        float4 a = xp[0], c = xp[1];
        acc += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w;
    }
    return acc;
}

extern "C" __global__ void gemv_multi(const Job* jobs, int njobs) {
    extern __shared__ float xs[];
    int jb = 0;
    while (jb + 1 < njobs && (int)jobs[jb + 1].cta <= (int)blockIdx.x) ++jb;
    Job J = jobs[jb];
    int type = (int)(J.tr & 0xff), row_bytes = (int)(J.tr >> 8);
    int rows = (int)(J.rc & 0xffffffffu), cols = (int)(J.rc >> 32);
    const float* x = (const float*)J.x;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int G = cols >> 3;
    int rb = blockIdx.x - (int)J.cta;
    int r_end = min(rows, (rb + 1) * GEMV_ROWS);
    for (int r = rb * GEMV_ROWS + warp; r < r_end; r += nw) {
        const u8* rowp = (const u8*)J.W + (long long)r * row_bytes;
        float acc;
        switch (type) {
            case T_F32: acc = row_dot<T_F32>(rowp, xs, G, lane); break;
            case T_BF16: acc = row_dot<T_BF16>(rowp, xs, G, lane); break;
            case T_Q8_0: acc = row_dot<T_Q8_0>(rowp, xs, G, lane); break;
            case T_Q4_K: acc = row_dot<T_Q4_K>(rowp, xs, G, lane); break;
            case T_Q5_K: acc = row_dot<T_Q5_K>(rowp, xs, G, lane); break;
            default: acc = row_dot<T_Q6_K>(rowp, xs, G, lane); break;
        }
        acc = warp_sum(acc);
        if (lane == 0) ((float*)J.y)[r] = acc;
    }
}

// K and V: short convolution (with the input-dependent taps of full layers), then K clip / V rms norm,
// stored in the cache; Q and R clipped (x tau on full layers). One warp per head row, lanes own 4 channels.
extern "C" __global__ void qkv_conv_post(float* q, const float* kr, const float* vr, float* r, const float* qscale,
                                         const float* rscale, const float* kw, const float* vw, const float* kdyn,
                                         const float* vdyn, float* hist_k, float* hist_v, int nh, int nkv, int hd,
                                         int nrel, float qk_clip, float rel_clip, float eps, int full, float log_floor,
                                         float log_alpha, const int* d_pos, u16* kcache, u16* vcache, int cache_len) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int pos = d_pos[0];
    float tau = 1.0f;
    if (full) tau = 1.0f + log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / log_floor));
    int cidx = pos % cache_len;
    int C = nkv * hd;
    if (warp < nh) {
        float* x = q + warp * hd;
        const float* sc = qscale + warp * hd;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) { vals[j] = x[lane * 4 + j] * sc[lane * 4 + j]; ss += vals[j] * vals[j]; }
        ss = warp_sum(ss);
        float f = qk_clip / fmaxf(sqrtf(ss), qk_clip) * tau;
        for (int j = 0; j < 4; ++j) x[lane * 4 + j] = vals[j] * f;
    } else if (warp < nh + 2 * nkv) {
        int isv = warp >= nh + nkv;
        int h = warp - nh - (isv ? nkv : 0);
        const float* raw = isv ? vr : kr;
        const float* w = isv ? vw : kw;
        const float* dyn = isv ? vdyn : kdyn;
        float* hist = isv ? hist_v : hist_k;
        float vals[4], ss = 0.0f;
        for (int j = 0; j < 4; ++j) {
            int c = h * hd + lane * 4 + j;
            float x0 = hist[c], x1 = hist[C + c], x2 = hist[2 * C + c], x3 = raw[c];
            const float* wc = w + c * 4;
            float s = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
            float div = 5.0f;
            if (dyn) {
                const float* t = dyn + h * 4;
                s += x3 * t[0] + x2 * t[1] + x1 * t[2] + x0 * t[3];
                div = 9.0f;
            }
            hist[c] = x1;
            hist[C + c] = x2;
            hist[2 * C + c] = x3;
            vals[j] = (x3 + s) / sqrtf(div);
            ss += vals[j] * vals[j];
        }
        ss = warp_sum(ss);
        float f = isv ? rsqrtf(ss / hd + eps) : qk_clip / fmaxf(sqrtf(ss), qk_clip);
        u16* dst = (isv ? vcache : kcache) + (long long)cidx * C + h * hd;
        for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = f2h(vals[j] * f);
    } else if (warp < 2 * nh + 2 * nkv) {
        int h = warp - nh - 2 * nkv;
        float* x = r + h * nrel;
        float val = lane < nrel ? x[lane] * rscale[h * nrel + lane] : 0.0f;
        float ss = warp_sum(val * val);
        float f = rel_clip / fmaxf(sqrtf(ss), rel_clip) * tau;
        if (lane < nrel) x[lane] = val * f;
    }
}

// MoE down projection with the SITU activation applied while staging its input:
// x[e][i] = situ(gu[e][i]*s, gu[e][nff+i]*s), y[e] = W[ids[e]] . x[e]
template <int T>
__device__ void gemv_down_situ_impl(const u8* __restrict__ W, long long mat_stride, int row_bytes, const int* ids,
                                    const float* gu, const float* gscale, float beta, float lb, float* y, int rows,
                                    int nff) {
    extern __shared__ float xs[];
    int slot = blockIdx.y;
    int mat = ids[slot];
    float s = gscale ? gscale[mat] : 1.0f;
    const float* gp = gu + (long long)slot * 2 * nff;
    for (int i = threadIdx.x; i < nff; i += blockDim.x) {
        float g = gp[i] * s, u = gp[nff + i] * s;
        xs[i] = beta * tanhf(g / beta) * sigm(g) * lb * tanhf(u / lb);
    }
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    int r_end = min(rows, (int)(blockIdx.x + 1) * GEMV_ROWS);
    for (int r = blockIdx.x * GEMV_ROWS + warp; r < r_end; r += nw) {
        const u8* rowp = W + (long long)mat * mat_stride + (long long)r * row_bytes;
        float acc = warp_sum(row_dot<T>(rowp, xs, nff >> 3, lane));
        if (lane == 0) y[(long long)slot * rows + r] = acc;
    }
}
extern "C" __global__ void down_situ_nvfp4(const u8* W, long long ms, int rb, const int* ids, const float* gu,
                                           const float* gs, float beta, float lb, float* y, int rows, int nff) {
    gemv_down_situ_impl<T_NVFP4>(W, ms, rb, ids, gu, gs, beta, lb, y, rows, nff);
}
extern "C" __global__ void down_situ_iq4_nl(const u8* W, long long ms, int rb, const int* ids, const float* gu,
                                            const float* gs, float beta, float lb, float* y, int rows, int nff) {
    gemv_down_situ_impl<T_IQ4_NL>(W, ms, rb, ids, gu, gs, beta, lb, y, rows, nff);
}

// FFN output: moe = sum_e w[e]*s[ids[e]]*y[e]; out = resid + (moe + conv(moe))/sqrt(5)
extern "C" __global__ void conv_moe(const float* y, const float* wts, const float* dscale, const int* ids, int k,
                                    const float* w, float* hist, const float* resid, float* out, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float x3 = 0.0f;
    for (int e = 0; e < k; ++e) x3 += wts[e] * (dscale ? dscale[ids[e]] : 1.0f) * y[e * C + c];
    float x0 = hist[c], x1 = hist[C + c], x2 = hist[2 * C + c];
    const float* wc = w + c * 4;
    float s = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
    hist[c] = x1;
    hist[C + c] = x2;
    hist[2 * C + c] = x3;
    out[c] = resid[c] + (x3 + s) / sqrtf(5.0f);
}
