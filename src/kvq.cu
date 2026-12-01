// =============================================================================================
// quantized KV cache of the full-attention layers: an 8-bit ring of the most recent r8 positions and/or a
// 4-bit store of every position, 32-value groups with an f16 scale. A key/value is read from the 8-bit ring
// when it is among the r8 latest written positions, from the 4-bit store otherwise.
// =============================================================================================
struct KVD {
    u64 q8[2], s8[2];  // [K, V]: int8 data [r8][nkv][128], f16 scales [r8][nkv][4]
    u64 q4[2], s4[2];  // [K, V]: packed int4 data [c4][nkv][64], f16 scales [c4][nkv][4]
    int r8, c4, nkv, pad;
};

// store the 128-value row (pos, head h) of K (isv = 0) or V (isv = 1); lane owns values lane*4 .. lane*4+3
__device__ __forceinline__ void kv_store(const KVD* d, int isv, int pos, int h, const float* v, int lane) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    int grp = lane >> 3;
    if (d->r8 > 0) {
        long long row = (long long)(pos % d->r8) * d->nkv + h;
        float s = am / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
        u32 packed = 0;
        for (int j = 0; j < 4; ++j) {
            int q = __float2int_rn(v[j] * inv);
            packed |= ((u32)(q & 0xff)) << (8 * j);
        }
        ((u32*)d->q8[isv])[row * 32 + lane] = packed;
        if ((lane & 7) == 0) ((u16*)d->s8[isv])[row * 4 + grp] = f2h(s);
    }
    if (d->c4 > 0) {
        long long row = (long long)pos * d->nkv + h;
        float s = am / 7.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
        u32 packed = 0;
        for (int j = 0; j < 4; ++j) {
            int q = min(7, max(-7, __float2int_rn(v[j] * inv))) + 8;
            packed |= ((u32)q) << (4 * j);
        }
        ((u16*)d->q4[isv])[row * 32 + lane] = (u16)packed;
        if ((lane & 7) == 0) ((u16*)d->s4[isv])[row * 4 + grp] = f2h(s);
    }
}

// load n (4 or 8) consecutive values starting at element e of row (j, h); `last` = latest written position
__device__ __forceinline__ void kv_load(const KVD* d, int isv, int j, int last, int h, int e, int n, float* out) {
    if (d->r8 > 0 && last - j < d->r8) {
        long long row = (long long)(j % d->r8) * d->nkv + h;
        float s = h2f(((const u16*)d->s8[isv])[row * 4 + (e >> 5)]);
        const signed char* q = (const signed char*)d->q8[isv] + row * 128 + e;
        for (int i = 0; i < n; ++i) out[i] = q[i] * s;
    } else {
        long long row = (long long)j * d->nkv + h;
        float s = h2f(((const u16*)d->s4[isv])[row * 4 + (e >> 5)]);
        const u8* q = (const u8*)d->q4[isv] + row * 64 + (e >> 1);
        for (int i = 0; i < n; i += 2) {
            u8 b = q[i >> 1];
            out[i] = ((int)(b & 0xf) - 8) * s;
            out[i + 1] = ((int)(b >> 4) - 8) * s;
        }
    }
}
