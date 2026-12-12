# Prompt GEMMs on the Metal 4 matrix units, M5 Pro, 2026-12-12

Same Mac as [../2026-12-12_v0.7.3-mac-m5](../2026-12-12_v0.7.3-mac-m5/results.md): MacBook Pro, Apple M5 Pro (20-core
GPU, 24 GB), macOS 27.2.1. Fast `UD-IQ3_XXS` and ultra-fast `UD-IQ2_XXS` models. Three builds:
- **base**: `main` at 7536051 (v0.7.4);
- **split**: this change, the default: the prompt GEMMs on the matrix units of Metal 4, each f32 operand as two
  halves (hi + lo), three products hi·hi + lo·hi + hi·lo with f32 sums;
- **half**: the first version of the change, plain half operands (the arithmetic of `INKWELL_METAL_TENSOR_HALF=1`).

The one-token path (writing, `gpu-check`, the perplexity one token at a time) is not touched: its numbers are the
same digits in every build. Commands in [commands.sh](commands.sh), the load before each one in [load.log](load.log);
every command ran detached from the session, one at a time, under `caffeinate -dims`.

## Why

The profile of a 2,000-token prompt on v0.7.4 (`INKWELL_METAL_CHUNKED_ONLY=1 INKWELL_METAL_PROFILE=1 metal-prefill`):
the GEMMs of the experts took 2.85 of 5.11 GPU seconds (56%), the dense GEMMs another 15%. 48 layer visits × 16,000
expert assignments × 15.9 MFLOP is 12.2 TFLOP in 2.85 s, about 4.3 TFLOPS: the f32 simdgroup units were the limit,
not the weights. llama.cpp on M5 chips runs its GEMMs (and flash attention) with the Metal 4 tensor API on the matrix
units of the GPU cores (`kernel_mul_mm_id_tensor` in `ggml/src/ggml-metal/kernels/mul_mm_tensor.metal`, enabled for
M5/M6/A19/A20 in `ggml-metal-device.m`; read in the llama.cpp v1.1.0 sources of `bench/corpus`). The llama.cpp numbers
of [../2026-12-12_llamacpp-mac-m5](../2026-12-12_llamacpp-mac-m5/results.md) were not measured again.

## Speed, tokens/s, three alternated runs

| | base | split | half |
|---|---|---|---|
| IQ3, prompt of 2,000 tokens in chunks | 395.1 / 395.5 / 395.2 | **542.8 / 544.9 / 546.9** (+38%) | 650.3 / 649.1 / 650.1 (+64%) |
| IQ2, same | 398.8 / 394.9 / 398.9 | **554.2 / 558.2 / 558.6** (+40%) | 661.0 / 659.1 / 660.5 (+66%) |
| IQ3, writing 128 tokens | 52.32 / 52.32 / 52.26 | 52.27 / 52.27 / 52.24 | 52.47 / 52.36 / 52.44 |
| IQ2, writing 128 tokens | 56.51 / 55.51 / 56.39 | 56.41 / 56.33 / 56.41 | 56.47 / 56.42 / 56.39 |

For reference, llama.cpp v1.1.1 read the 2,020-token request at 447.1 (IQ3) and 456.9 (IQ2) tokens/s on this Mac.

## Accuracy

Prompt of 2,000 tokens in chunks against one token at a time (`metal-prefill`):

| | base | split | half |
|---|---|---|---|
| IQ3: KL, greedy tokens identical | 1.26e-4, 16 of 16 | **8.81e-5, 16 of 16** | 1.76e-4, 9 of 16 |
| IQ2 | 5.46e-5, 16 of 16 | **3.93e-5, 16 of 16** | 3.66e-4, 16 of 16 |

Perplexity of the first 4,000 tokens of `docs/storia.md` as it is at 7536051 (the same text for all builds), in
chunks; one token at a time it is the same in every build (IQ3 f16 3.7228, q8 3.7198; IQ2 f16 3.9271, q8 3.9313).
In brackets: the share of positions whose top token is the same as one token at a time, and the mean |ΔNLL|.

| model, KV | base | split | half |
|---|---|---|---|
| IQ3 f16 | 3.7181 (98.80%, 2.61e-2) | 3.7203 (98.55%, 3.19e-2) | 3.7309 (97.62%, 4.65e-2) |
| IQ3 q8 | 3.7177 (97.82%, 3.96e-2) | 3.7140 (98.42%, 4.28e-2) | 3.7228 (97.52%, 4.81e-2) |
| IQ2 f16 | 3.9305 (98.00%, 3.87e-2) | 3.9300 (98.27%, 3.29e-2) | 3.9284 (96.97%, 5.35e-2) |
| IQ2 q8 | 3.9360 (97.70%, 4.17e-2) | 3.9299 (97.80%, 4.10e-2) | 3.9452 (97.37%, 5.43e-2) |

The split build stays inside the differences of the base build between the two paths (better in three cells out of
four, slightly worse at IQ3 f16); plain half moves every cell away from the one-token path, so it is not the default.

`metal-test` (check 7, every weight type against the CPU): split within 1.7e-6 of the largest output of the f64
reference (the f32 GEMM: 3.9e-7); half within 9.6e-7 of a reference with both operands rounded to half first.
`gpu-check` gives the same lines in every build.

## Tried after, not kept

Same prompt of 2,000 tokens, IQ3, two runs each, against 545 tokens/s of the split build:

- Tiles of 64 activation rows (each weight tile dequantized once for twice the rows, four slices of 16, moe_sort
  tiles of 64): the same KL digits (8.81e-5), 450 / 443 tokens/s. More threadgroup memory a threadgroup (24 KB
  against 12 KB plus the grids) and half as many threadgroups.
- One matmul over the 32 rows of a full tile instead of two over 16: the same KL digits, 512 / 526 tokens/s.
- Without the tensor kernels (`INKWELL_METAL_NO_TENSOR=1`) the build gives the same lines as v0.7.4 (7536051) in
  `metal-prefill` (2,000 tokens, both models: KL, logits, 16 tokens) and the same chunked perplexity (IQ3 f16 3.7181).

The global attention of long prompts: [attention-attempts.md](attention-attempts.md).
