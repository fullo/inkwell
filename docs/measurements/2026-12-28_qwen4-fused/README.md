# Qwen4 decode: two fused kernels (A4)

**Run on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB), Qwen4-35B-A3B UD-IQ4_XS, KV `mix`. Harness: `q4.sh` (the
same as in the earlier steps). Raw output in `runs/`.

## Where the time of a token goes

I could not use Nsight Compute 2026.4 here. With `--graph-profiling node` it printed nothing for 11 minutes with
the GPU idle, and with `--launch-count 40` it hit the 5-minute timeout too, so I stopped both. I measured inside the
engine instead:

- `INKWELL_NO_GRAPH=1 INKWELL_Q4_PROF=1` synchronizes after each part of the step and prints the milliseconds per
  token (`decode ms/token: …`). It adds about 160 synchronizations to every token, so it shows the order of the
  parts but not their real cost (`runs/dup/prof*.err`).
- Running a part twice in the graph gives its real cost. `hc_mix` and the output projection only read `res` and
  `x`, so running them twice leaves the output the same (same text, `md5` 5419cbb1) and the extra time is their
  cost. I did this with a temporary build that is not in the commit (`runs/dup/d-*`). Leaving the MoE out gave
  9.9 ms per token, so the MoE costs about 6.6 ms (`runs/dup`, first ablation).

| part | ms per token, out of 16.5 |
|---|---|
| MoE (40 layers) | ≈ 6.6 |
| hc_mix (80 per token, 5 launches each) | 2.29 (28.6 µs each) |
| output projection (248320 × 2048) | 1.26 (≈ 330 GB/s, close to the bandwidth) |

The weights of one `hc_mix` are only 3.9 MB: `down` is Q8_0 260 × 8192 and `up` is Q6_K 8192 × 256. At the
card's bandwidth that is about 10 µs, against 28.6 µs measured. The other 19 µs is launches and small kernels
(`q4_gnorm` runs on 4 CTAs, `q4_hc_lo` on 1).

## The two kernels

1. **`q4_hc_down`** does the grouped rms norm of `res`, the Q8_0 `down` projection, `/hc` and silu in one launch,
   in place of `q4_gnorm` + `gemv_q8_0` + `q4_hc_lo`. Each of the 65 CTAs computes 4 rows as partial dot products
   per stream, Σ W·res·w. Four more CTAs compute the sum of squares of each stream. The last CTA to finish (atomic
   counter, which it resets) multiplies by the scales and applies silu. `q4_hc_mixed_n` then applies the same
   scale to `res`, so `xn` is no longer written. That makes 3 launches per `hc_mix` instead of 5. The math is the
   same with the products added in another order. `INKWELL_Q4_HC_FUSED=0` brings back the old path.
2. **`q4_gemv2_*`** computes the gate and up projections and swiglu in one launch: one warp per row of both
   matrices, x staged once. It runs for the routed experts (8 slots) and for the shared expert. When the two
   matrices differ in type or shape, the old three launches stay. `INKWELL_Q4_FFN_FUSED=0` brings them back.

## Quality (`runs/final`)

| | fused (default) | `HC_FUSED=0 FFN_FUSED=0` |
|---|---|---|
| kld93: mean KLD, same top-1 | 0.000079, 93/93 | 0.000079, 93/93 |
| ppl, 387 tokens | 4.070 | 4.086 |
| NLL from 2052 (QSA selects) | 0.8777 | 0.8754 |
| greedy text, 128 tokens | 5419cbb1 | 5419cbb1 |

The KLD against the CPU reference is unchanged to six digits. The perplexities move by rounding, in both
directions: the 387-token perplexity is lower, the QSA NLL higher by 0.0023. For comparison, the prompt read in
chunks and token by token differ by 0.0087 on the QSA NLL. Inkling's `logprobs` match the baseline's byte for byte.

## Speed, A/B alternated ×3 (128 tokens, greedy)

| step | before | after |
|---|---|---|
| hc fused (`runs/ab-hc`) | 60.9, 60.4, 60.7 | 64.5, 64.7, 64.8 tok/s |
| gate+up+swiglu, on top (`runs/ab-ffn`) | 64.2, 64.4, 64.3 | 66.0, 65.7, 65.5 tok/s |
| both, final binary (`runs/final/sp-*`) | 60.4, 60.1, 60.5 | 65.1, 65.7, 66.2 tok/s |

Together: **60.3 → 65.7 tok/s (+9%)** at the same quality. Prefill uses other kernels (`_b`) and does not change.
