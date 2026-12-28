# Qwen4 on CUDA: quantized KV for the 10 full-attention layers (INKWELL_KV)

**Measured on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB). Raw output in `runs/`, harness `q4.sh`.

## What changed

`INKWELL_KV` (`serve --kv`, default `mix`) now also sets the KV of Qwen4's full-attention layers:

- `f16`: as before (the default of `qwen4-gpu`, which does not set it);
- `q8`: every position in 8 bits, groups of 32 values with an f16 scale (amax/127);
- `q4`: every position in 4 bits (-7..7, scale amax/7);
- `mix[:N]` (N = 8192 by default): the latest N positions in an 8-bit ring, every position in the 4-bit store.
  Below N tokens it is the same as `q8`.

Per position and layer, K and V of the 2 KV heads take 2048 bytes in f16, 1088 in 8 bits and 576 in 4 bits. A ring
row records the position it holds, and a row is read from the ring only when it still holds that position, else from
the 4-bit store. So going back to an earlier state (the server's snapshots) never reads a later position's row.
`INKWELL_Q4_REF_KV=q8|q4` applies the same rounding to the CPU reference's K and V, to check the kernels.

## Quality (GPU vs the f32 CPU reference unless said)

| KV | KLD, 93 tokens | ppl, 387 tokens (chunks) | NLL from 2052, 2300 tokens (chunks) |
|---|---|---|---|
| f16 | 0.000079, 93/93 | 4.073 | 0.8841 |
| q8 | 0.008508, 89/93 | 4.049 | 0.8574 |
| q4 | 0.025773, 84/93 | 4.206 | 0.9042 |
| mix:256 (4-bit past 256 positions) | 0.008508, 89/93 (all inside the ring) | 4.126 | 0.9100 |
| mix (8192, the server default) | = q8 below 8192 tokens | | 0.8574 |

The kernels check out against the reference with the same rounding (`INKWELL_Q4_REF_KV`): KLD 0.003996 (91/93)
for q8 and 0.006531 (90/93) for q4. What is left is rounding flips: values that the GPU and CPU compute a little
differently land on different steps. So the KLD above is the cost of the format itself. With 8 bits the
perplexity and the long-text NLL do not get worse (they move within the noise, here downwards). With 4 bits they
get about 3% worse, so `mix` keeps the latest 8192 positions in 8 bits. Contexts up to 8192 tokens get q8 quality
and only the older part of longer contexts is in 4 bits.

## Speed

Generation, "The capital of France is", greedy 128 tokens, alternated:

| context | f16 | mix | q8 |
|---|---|---|---|
| 4096 (6743 / 6768 slots) | 54.0, 63.7, 63.3 | 54.6, 62.6, 62.6 | |
| 32768 (6267 / 6500 / 6451 slots) | 60.7, 60.7, 61.3 | 61.9, 61.4, 61.6 | 61.6, 61.5, 61.3 |

The first run of the 4096 pair comes right after another process: both modes show it. At 32K the KV in 8/4 bits
leaves room for 233 more experts in VRAM; generation is about 1% faster. The gain is in the contexts that fit:
at 128K the f16 KV takes 2.6 GiB, mix 0.8 GiB. Prompt reading of the 2300-token text: 437.3 tok/s f16, 437.2 mix.
Text with mix differs from f16 from the 10th word on (`spd_mix_1.out`: "not Lyon" instead of "not London"); f16 gives the same text as before.
Inkling's `logprobs` are byte for byte the baseline's.
