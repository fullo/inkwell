# Qwen4 on Metal, step 1: the prompt read in chunks

**Measured on 2026-12-28 on slipstream** (MacBook Pro M5 Pro, 24 GB). Before: `af663ed`, the last commit that builds
on macOS (`1c44b1d` did not: the Qwen4 server used CUDA-only engine calls). Raw output in `runs/` (the per-position
lines of the 2300-token checks in `*.positions.gz`), harness `q4.sh` (run from the repository root, `MODELS` = the
models folder).

## What changed

`Engine::prefill(tokens, all)` of metal/qwen4.rs reads the prompt in chunks of up to `INKWELL_Q4_PT` tokens (default
512), as the CUDA engine (`docs/measurements/2026-12-28_qwen4-prefill`); `qwen4-gpu` uses it with
`INKWELL_Q4_PREFILL=1`, on macOS too now.

- The matrix products of a chunk are the f32 simdgroup GEMM of kernels.metal (`gemm_impl`, unchanged: the Inkling
  engine compiles the same file), plus `gemm_iq3_s` in kernels_qwen4.metal for the IQ3_S down experts. The experts
  are grouped with `moe_sort`. No staging: on unified memory every expert is where the GPU reads it.
- The router logits of a chunk are GEMVs, one per token, the arithmetic of the one-token path. With the router in
  the GEMM, one expert pick flipped at position 221 of the 2300-token text (an almost-tie) and the delta-net
  states carried the difference along: mean KLD 0.0055 on 600 tokens instead of 0.0024 (`kld600_chunk`,
  `kld600_tensor` with the tensor GEMM: 0.0068, `kld600_pt64`: the same flip with 64-token chunks;
  `INKWELL_Q4_GEMV=1`, every product a GEMV, gave the token path's numbers). The router is 256 x 2048: the GEMVs
  cost nothing measurable. `INKWELL_Q4_ROUTER_GEMM=1` puts it back in the GEMM.
- The `_b` kernels of kernels_qwen4.metal (ports of kernels_qwen4.cu) do the per-token steps over the chunk: the
  hyper-connection mix and combine, the PLE (its ring, then the chunk), the delta-net convolution and the delta
  rule (one threadgroup per value head, the state column in registers), the attention of every query with the QSA
  selection per token, the router top-k, the expert outputs, the LoRA.
- The CPU computes the PLE rows of chunk i + 1 (hash lookups in the 11.5 GB table) while the GPU reads chunk i.
- Only the needed rows go through the output matrix: the last one, or every row for `check`, `nll` or `dump`.

## Quality

| | token by token (before) | chunks |
|---|---|---|
| GPU vs CPU, 93 tokens (`kld`) | KLD 0.000558, 93/93, max 1.3135 | 0.000558, 93/93, max 1.3134 (also with `INKWELL_Q4_PT=16`) |
| GPU vs CPU, 387 tokens (`kld387`) | 0.000267, 387/387 | 0.000261, 387/387 (router in the GEMM) |
| GPU vs CPU, first 600 tokens of the 2300-token text | 0.002398, 586/600 | 0.002391, 587/600 (`kld600_rgemv`) |
| GPU vs CPU, 2300 tokens (`kld2300`) | 0.002580, 2255/2300 (`../2026-12-27_qwen4-metal`) | 0.002623, 2262/2300 (`kld2300_chunk2`) |
| perplexity, 387 tokens (`ppl`) | 4.126 (NLL 1.4173) | 4.126 (NLL 1.4173) |
| NLL from 2052 of the 2300-token text (`qsa`) | 0.8817 (ppl 2.415) | 0.8832 (ppl 2.419) |
| Inkling IQ2 `logprobs` | | byte for byte the baseline's (`inkling_base`, `inkling_s3`) |

The two paths sum in a different order (GEMM tiles against GEMVs); from position 221 of the long text they part a
little (an expert of one layer), and against the CPU reference the chunks are as close as the token path.

## Speed

The 2300-token text, prompt only (`pre2300`), alternated, Mac idle, after a warm-up run:

| | run 1 | run 2 | run 3 | median |
|---|---|---|---|---|
| before (`af663ed`), one token at a time | 50.7 | 48.4 | 50.6 | 50.6 |
| chunks of 512, PLE rows before each chunk | 304.4 | 304.5 | 305.1 | 304.5 |
| chunks of 512, PLE rows of the next chunk alongside the GPU (default) | 400.7 | 408.3 | 402.4 | **402.4** |

The PLE rows took 2.2 s of the 7.4 s (`prof_s3`); computed alongside, the CPU is out of the way (`prof_s4`:
PLE rows 1.0 s on the CPU, GPU steps: experts 2.28 s, delta net 1.36 s, hyper-connections 0.64 s, attention 0.57 s).

Chunk size (before the overlap, alternated 512 / 256 / 1024): 256: 274.8, 273.9, 255.5; 512: 299.2, 303.8, 366.9;
1024: 315.8, 322.6, 313.2. 1024 is 4% faster and takes 0.6 GB more; 2048 does not fit (the command buffer fails
with "Insufficient Memory": 1.75 GiB of chunk buffers next to 16 GiB of weights over the 17.76 GiB the GPU may use).
The default stays 512.

The first chunked run after a run of the CPU reference (13 GB) is slower (136-196 tok/s): the system has to bring
back the weights the reference pushed out of memory. Every timing above comes after a warm-up.

## Commands

```
bash q4.sh kld     <build> <out> INKWELL_Q4_PREFILL=1 [INKWELL_Q4_PT=16]
bash q4.sh kld387  <build> <out> [INKWELL_Q4_PREFILL=1] [INKWELL_Q4_GEMV=1]
bash q4.sh kld2300 <build> <out> [INKWELL_Q4_PREFILL=1]
bash q4.sh ppl     <build> <out> [INKWELL_Q4_PREFILL=1]
bash q4.sh qsa     <build> <out> [INKWELL_Q4_PREFILL=1]
bash q4.sh pre2300 <build> <out> [INKWELL_Q4_PREFILL=1] [INKWELL_Q4_PT=N] [INKWELL_Q4_PROF=1]
bash q4.sh inkling <build> <out>
# the first 600 tokens of the long text:
cut -d, -f1-600 docs/measurements/2026-12-27_qwen4-metal/qsa-ids.txt > ids600.txt
INKWELL_Q4_PREFILL=1 INKWELL_Q4_CHECK=600 <build> qwen4-gpu <model> @ids600.txt 1
```
