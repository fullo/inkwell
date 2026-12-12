# Global attention in long prompts: what was tried after the tensor GEMMs (not merged)

Built on the tensor GEMMs of [results.md](results.md). M5 Pro, `UD-IQ3_XXS`, KV f16, `metal-prefill`
(`INKWELL_METAL_CHUNKED_ONLY=1`, one run each unless written otherwise). With the tensor GEMMs a 32,000-token prompt
reads at 350-365 tokens/s; the profile (`INKWELL_METAL_PROFILE=1`) gives `attn_mma_b` of the 8 global visits 28.4 of
87.0 GPU seconds (33%) and the 40 sliding-window visits another 12.2 s (14%).

| attempt | 2,000 tokens | 32,000 tokens | prompt KL (2,000) | kept |
|---|---|---|---|---|
| tensor GEMMs only (reference) | 545 | 365 | 8.81e-5 | — |
| attention on the Metal 4 matrix units (`attn_t_b`, after llama.cpp's `kernel_flash_attn_ext_tensor`), 48 query rows, Q and P in half | 568 | — | 5.65e-4 | no: quality |
| same, P as two halves | 565 | — | 4.08e-4 | no: quality |
| same, Q and P as two halves (24 query rows: threadgroup memory) | 526 | 386 (+6%) | 2.41e-4 | no: quality, small gain |
| `attn_mma_b` with 16 simdgroups (40 tokens per threadgroup instead of 16, each K/V block serves 2.5 times the queries) | 511 | 345 (−5%) | 1.46e-4 | no: slower |
| `attn_mma_b`, rescaling of O skipped when no row has a new maximum (same bits) | 535 | 364 | 8.81e-5 | no: no gain |

Where the time of `attn_mma_b` goes (12,000 tokens, GPU seconds of the 48 global visits, variants that compute wrong
values on purpose): all 4.19; without copying K and V to threadgroup memory 4.05; without the relative-position
bias 4.04; with 1/16 of the Q·K products 2.58; with 1/16 of the P·V products 2.12. The f32 simdgroup products
(Q·K 38%, P·V 49%) are the limit, not memory: more queries per K/V block cannot help, only faster products.

Faster products on these chips means the matrix units of Metal 4. With half operands the error is in Q and P (an f16
cache gives K and V exactly). Splitting them in two halves recovered part of it; the low halves of small values fall
under the smallest normal half (6.1e-5) and are probably flushed, which would explain the rest. A `matmul2d` with f32
operands works on the M5 Pro and keeps f32 accuracy (tested on the expert GEMMs: KL 1.31e-4 against 1.26e-4 of the
simdgroup GEMM, 462 tokens/s against 395, split halves 545), so an attention kernel with f32 `matmul2d` (Q read per
head from device memory, K and V f32 in threadgroup memory) is the next thing to try; from these numbers it would gain
at most 10-15% at 32K.
