# Qwen4 on CUDA, step 3: the prompt read in chunks

**Measured on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8). Before: step 2 (one CUDA graph per
token, `docs/measurements/2026-12-28_qwen4-graph`). Raw output in `runs/` (the per-position lines of the two
2300-token checks are in `*.positions.gz`), harness `q4.sh`.

## What changed

`Engine::prefill(tokens, all)` (qwen4_gpu.rs) reads the prompt in chunks of up to `INKWELL_Q4_PT` tokens (default
512) instead of one token per step; `qwen4-gpu` uses it with `INKWELL_Q4_PREFILL=1`.

- Every matrix product of a chunk is a tiled f32 GEMM (`gemm_impl` of kernels5.cu, only its GEMM part and
  `moe_sort` are compiled in): the dense weights over the whole chunk, the experts grouped (the chunk's picks sorted
  by expert, one grid column per expert).
- Experts in RAM: before the expert GEMMs of a layer, the experts the chunk picks that are in RAM are copied by DMA
  to a staging area in VRAM (`INKWELL_Q4_STAGE`, default 128 experts) and the layer's address tables point there
  for the GEMMs; the tables are put back after. Without the staging the GEMMs read them over PCIe (first version,
  108.6 tok/s on the long text).
- The `_b` kernels of kernels_qwen4.cu do the per-token steps over the chunk: the hyper-connection mix and combine,
  the PLE (its ring before the chunk, then inside it), the delta-net convolution and the delta rule (one CTA per
  value head, the state column in registers, the chunk's tokens in order), the attention of every query of the
  chunk with the QSA selection per token, the router top-k and the expert outputs.
- The CPU computes the PLE rows of the chunk (hash lookups), as for one token.
- Only the rows that are needed go through the output matrix: the last one, or every row for `check`, `nll` or
  `dump` (one GEMV each).

## Quality

| | token by token (step 2) | chunks |
|---|---|---|
| GPU vs CPU, 93 tokens (`kld`) | KLD 0.000079, 93/93, max 1.12 | the same digits (also with `INKWELL_Q4_PT=16`: 6 chunks; and with the staging) |
| GPU vs CPU, 387 tokens (`kld387`) | KLD 0.001826, 380/387 | KLD 0.000976, 384/387 |
| GPU vs CPU, 2300 tokens (`kld2300`, QSA choosing past 2052) | KLD 0.005203, 2235/2300 | KLD 0.004979, 2235/2300 |
| perplexity, 387 tokens (`ppl`) | 4.086 (NLL 1.4076) | 4.073 (NLL 1.4044) |
| NLL from 2052 of the 2300-token text (`qsa`) | 0.8754 (ppl 2.400) | 0.8841 (ppl 2.421) |
| Inkling IQ3 `logprobs` | | byte for byte the baseline's |

The two GPU paths sum in a different order (GEMM tiles against GEMVs), so they part from position ~118 on, where
an expert pick flips; against the CPU reference the chunked path is as close as the token-by-token one, or closer
(the 387- and 2300-token checks above). The perplexity and the long-text NLL move within that noise: on the same
2300-token text the Metal engine gives 0.8817 (`docs/measurements/2026-12-27_qwen4-metal`).

## Speed

The 2300-token text (`pre2300`: prompt only, the last row through the output; `qsa` also computes the output of
every row for the NLL):

| | tok/s |
|---|---|
| baseline (3ce750f), token by token | 21.4 |
| step 2, token by token (graph) | 63.8 |
| chunks, first version (experts in RAM read over PCIe, every row output) | 108.6 |
| chunks + staging, every row output (`qsa_stage`, `qsa_stage2`) | 241.8, 246.7 |
| chunks + staging, `INKWELL_Q4_PT=512` (default) | **441.5** |
| `INKWELL_Q4_PT=1024` | 534.4 |
| `INKWELL_Q4_PT=2048` | 607.8 |

Time per kind of step with `INKWELL_Q4_PROF=1` at PT 512 (synchronizing after each): experts 3.04 s, delta net
0.94 s, hyper-connections 0.65 s, full attention 0.51 s, PLE rows on the CPU 0.07 s. A larger chunk halves the
staging per token but takes VRAM from the experts (PT 2048: 6190 expert slots instead of 6743), which slows the
generation, so the default stays 512.

The chunk buffers and the staging area are allocated before the experts: 6743 slots in VRAM instead of 7054.
Generation, "The capital of France is", greedy 128 tokens, alternated:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| default buffers | 54.0 (first run after the build) | 63.0 | 63.2 |
| `INKWELL_Q4_STAGE=0 INKWELL_Q4_PT=16` | 64.5 | 63.8 | 63.4 |

The text is the same as step 2's (`spd_def1.out` and `../2026-12-28_qwen4-graph/runs/graph1.out` are identical).

## Commands

```
bash q4.sh kld      <build> <out> INKWELL_Q4_PREFILL=1 [INKWELL_Q4_PT=16]
bash q4.sh kld387   <build> <out> [INKWELL_Q4_PREFILL=1]
bash q4.sh kld2300  <build> <out> [INKWELL_Q4_PREFILL=1]
bash q4.sh ppl      <build> <out> INKWELL_Q4_PREFILL=1
bash q4.sh qsa      <build> <out> INKWELL_Q4_PREFILL=1 [INKWELL_Q4_PROF=1]
bash q4.sh pre2300  <build> <out> INKWELL_Q4_PREFILL=1 INKWELL_Q4_PROF=1 INKWELL_Q4_PT=512|1024|2048
bash q4.sh speed    <build> <out> [INKWELL_Q4_STAGE=0 INKWELL_Q4_PT=16]
bash q4.sh inkling  <build> <out>
```
