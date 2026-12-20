// =============================================================================================
// Expert cache managed by the GPU (generation with experts in RAM).
//
// The VRAM places of the experts are the slots of one LRU cache shared by all layers. Every expert lives either in a
// VRAM slot or in a place of the pinned host block; the address tables of the expert tensors (one per layer and kind,
// read by the GEMV kernels) point to wherever it is. After the router of a visit, expert_lru marks the picked experts
// as used and, for each picked expert in RAM, takes the least recently used slot of the same size class (not picked
// at this visit) and plans a swap: the expert in RAM goes to the slot, the one in the slot goes to the host place the
// first one leaves. expert_swap then exchanges the bytes (PCIe reads one way, writes the other). The weights only
// move: the GEMVs read the same bytes as before, from VRAM. No CPU work and no synchronization per token.
//
// Elastic places (slots s >= n_base): VRAM in the part of the KV cache the conversation has not reached yet. They
// hold copies: an expert brought into one keeps its place in RAM (home[g]), so filling one is a copy one way and
// leaving one moves no bytes (the tables point at the home again). The host retires them (slot_cls = -1) before the
// KV grows into them and gives them back when a shorter conversation starts. An empty one has owner -1.
// =============================================================================================

// planned swaps of one visit: entries 2j (gate_up) and 2j+1 (down) of swap j, n swaps
struct LruSwaps {
    unsigned long long a[16];   // VRAM address
    unsigned long long b[16];   // host address (mapped)
    unsigned int n16[16];       // 16-byte units
    int n;
};

// state: loc[g] (g = layer * n_exp + expert): VRAM slot (>= 0) or -(host place) - 1; owner[s]: expert in slot s;
// age[s]: tick of the last use; cls: size class of slots and experts; cls_n16[2c], [2c+1]: units of gate_up / down.
// stats[0]: swaps, stats[1]: picks, stats[2]: bytes brought into VRAM.
extern "C" __global__ void expert_lru(int il, const int* ids, int k, int n_exp, int n_slots, int* loc, int* owner,
                                      unsigned* age, const int* slot_cls, const int* g_cls,
                                      const unsigned long long* slot_gu, const unsigned long long* slot_dn,
                                      const unsigned long long* hs_gu, const unsigned long long* hs_dn,
                                      unsigned long long* const* tabs, const unsigned* cls_n16, unsigned* tick_p,
                                      LruSwaps* sw, unsigned long long* stats, int n_base, int* home) {
    __shared__ unsigned tick;
    __shared__ int miss[16];
    __shared__ int nmiss;
    __shared__ unsigned long long red[32];
    if (threadIdx.x == 0) {
        tick = *tick_p + 1;
        *tick_p = tick;
        nmiss = 0;
    }
    __syncthreads();
    if (threadIdx.x < k) {
        int g = il * n_exp + ids[threadIdx.x];
        int l = loc[g];
        if (l >= 0) age[l] = tick;
        else miss[atomicAdd(&nmiss, 1)] = g;
    }
    __syncthreads();
    int nm = nmiss;
    int out = 0;  // meaningful in thread 0 only
    for (int j = 0; j < nm; ++j) {
        int g = miss[j];
        int c = g_cls[g];
        unsigned long long best = ~0ull;
        for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
            unsigned a = age[s];
            if (a != tick && slot_cls[s] == c) {
                unsigned long long key = ((unsigned long long)a << 32) | (unsigned)s;
                best = key < best ? key : best;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long v = __shfl_xor_sync(0xffffffffu, best, o);
            best = v < best ? v : best;
        }
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int)(blockDim.x >> 5); ++w) best = red[w] < best ? red[w] : best;
            if (best != ~0ull) {
                int s = (int)(best & 0xffffffffu);
                int go = owner[s];
                int h = -loc[g] - 1;
                bool el = s >= n_base;
                unsigned once = el ? 0x80000000u : 0u;
                sw->a[2 * out] = slot_gu[s];
                sw->b[2 * out] = hs_gu[h];
                sw->n16[2 * out] = cls_n16[2 * c] | once;
                sw->a[2 * out + 1] = slot_dn[s];
                sw->b[2 * out + 1] = hs_dn[h];
                sw->n16[2 * out + 1] = cls_n16[2 * c + 1] | once;
                ++out;
                loc[g] = s;
                owner[s] = g;
                age[s] = tick;
                int li = g / n_exp, ei = g % n_exp;
                tabs[2 * li][ei] = slot_gu[s];
                tabs[2 * li + 1][ei] = slot_dn[s];
                // the expert leaving: to the place the new one left (VRAM place), or back to its home (elastic)
                int hg = h;
                if (el) {
                    home[g] = h;
                    hg = go >= 0 ? home[go] : -1;
                }
                if (go >= 0) {
                    int lo = go / n_exp, eo = go % n_exp;
                    loc[go] = -hg - 1;
                    tabs[2 * lo][eo] = hs_gu[hg];
                    tabs[2 * lo + 1][eo] = hs_dn[hg];
                }
                stats[0] += 1;
                stats[2] += 16ull * (cls_n16[2 * c] + cls_n16[2 * c + 1]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sw->n = out;
        stats[1] += k;
    }
}

// Exchange the bytes of the planned swaps: blockIdx.y = entry (gate_up or down part of a swap).
extern "C" __global__ void expert_swap(const LruSwaps* sw) {
    int e = blockIdx.y;
    if (e >= 2 * sw->n) return;
    uint4* A = (uint4*)sw->a[e];
    const uint4* B = (const uint4*)sw->b[e];
    unsigned m = sw->n16[e];
    unsigned stride = gridDim.x * blockDim.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m & 0x80000000u) {
        // elastic place: the copy in RAM stays where it is
        m &= 0x7fffffffu;
        for (; i + 3 * stride < m; i += 4 * stride) {
            uint4 x0 = B[i], x1 = B[i + stride], x2 = B[i + 2 * stride], x3 = B[i + 3 * stride];
            A[i] = x0; A[i + stride] = x1; A[i + 2 * stride] = x2; A[i + 3 * stride] = x3;
        }
        for (; i < m; i += stride) A[i] = B[i];
        return;
    }
    uint4* Bw = (uint4*)sw->b[e];
    // four loads from each side in flight before the stores: the host reads are latency bound
    for (; i + 3 * stride < m; i += 4 * stride) {
        uint4 x0 = B[i], x1 = B[i + stride], x2 = B[i + 2 * stride], x3 = B[i + 3 * stride];
        uint4 y0 = A[i], y1 = A[i + stride], y2 = A[i + 2 * stride], y3 = A[i + 3 * stride];
        A[i] = x0; A[i + stride] = x1; A[i + 2 * stride] = x2; A[i + 3 * stride] = x3;
        Bw[i] = y0; Bw[i + stride] = y1; Bw[i + 2 * stride] = y2; Bw[i + 3 * stride] = y3;
    }
    for (; i < m; i += stride) {
        uint4 x = B[i], y = A[i];
        A[i] = x;
        Bw[i] = y;
    }
    __threadfence_system();
}
