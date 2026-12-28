# Qwen4 on Metal, step 3: quantized KV for the 10 full-attention layers (INKWELL_KV)

**Measured on 2026-12-28 on slipstream** (MacBook Pro M5 Pro, 24 GB). Raw output in `runs/`, harness
`../2026-12-28_qwen4-metal-prefill/q4.sh`. The CUDA counterpart: `../2026-12-28_qwen4-kv`.

## What changed

`INKWELL_KV` (`serve --kv`, default `mix`) sets the KV of Qwen4's full-attention layers on Metal too, with the
layout, rounding and reading rule of the CUDA engine (`Q4KV`, now in kernels_qwen4.metal as well):

- `f16`: as before (the default of `qwen4-gpu`, which does not set it);
- `q8`: every position in 8 bits, groups of 32 values with an f16 scale (amax/127);
- `q4`: every position in 4 bits (-7..7, scale amax/7);
- `mix[:N]` (N = 8192 by default): the latest N positions in an 8-bit ring, every position in the 4-bit store; a
  ring row is read only while it still holds that position (its tag), else the 4-bit row. Below N tokens it is
  `q8`.

One simdgroup is one group of 32 values: the group's maximum is `simd_max`, the 4-bit pairs are packed with
`simd_shuffle_down`; the divisions are the correctly rounded ones, as CUDA's and the CPU's `kv_sim`. The token path
(`q4_qk_post`, `q4_attn`) and the chunk path (`q4_qk_post_b`, `q4_attn_b`) both read it. The snapshot regions are
the CUDA engine's, in the same order (4-bit rows by position, then the ring and its tags).

## Quality (GPU vs the f32 CPU reference unless said)

| KV | KLD, 93 tokens | ppl, 387 tokens (chunks) | NLL from 2052, 2300 tokens (chunks) |
|---|---|---|---|
| f16 | 0.000558, 93/93 | 4.126 | 0.8832 |
| q8 | 0.005563, 90/93 | 4.133 (token by token: 4.144) | 0.8877 |
| q4 | 0.021798, 84/93 | 4.181 | 0.8985 |
| mix:32 (93 tokens) / mix:256 | 0.016279, 88/93 | 3.975 | 0.8820 |
| mix (8192, the server default) | = q8 below 8192 tokens | 4.133 | 0.8877 |

Against the reference with the same rounding (`INKWELL_Q4_REF_KV`): q8 KLD 0.001104 (92/93), q4 0.000789 (91/93)
(CUDA: 0.003996 and 0.006531). The kernels round as the reference does; what is left is values a hair apart that
land on different steps. The CUDA engine measured q8 0.008508 (89/93) and q4 0.025773 (84/93) on the same text.
With 8 bits the perplexity moves by 0.2% and the long-text NLL by 0.5%; with 4 bits about 1.3% and 1.7%.

## Speed and memory

Generation, "The capital of France is", greedy 128 tokens, alternated (`INKWELL_CTX`):

| context | f16 | mix | q8 |
|---|---|---|---|
| 4096 (0.50 GiB own buffers) | 61.2, 61.1, 60.9 | 57.4, 62.0, 62.3 | 61.5, 62.1, 62.1 |
| 32768 (f16 1.25 GiB, mix and q8 1.00 GiB) | does not run | 58.1, 61.6, 61.7 | 61.0, 62.3, 61.7 |

At 32768 tokens the f16 KV does not fit next to the 16.03 GiB of mapped weights: the first command buffer fails
with "Insufficient Memory" (17.67 GiB allocated against the 17.76 GiB the GPU may use). With `mix` (the server's
default) it runs. Generation is as fast in every mode within the noise (the first run of a mode after another
one is the slow one). The f16 text is the one before; mix and q8 give the same text as each other, apart from f16
from the 75th token on.

## Commands

```
bash q4.sh kld <build> <out> INKWELL_KV=q8 [INKWELL_Q4_REF_KV=q8]
bash q4.sh ppl <build> <out> INKWELL_Q4_PREFILL=1 INKWELL_KV=mix:256
bash q4.sh qsa <build> <out> INKWELL_Q4_PREFILL=1 INKWELL_KV=q4
bash q4.sh speed <build> <out> INKWELL_KV=mix INKWELL_CTX=32768
```
