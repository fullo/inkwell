# Mistral 5 Nano on CUDA: first engine, expert cache, graph, prompt in chunks (2026-12-28)

What was built: `inkwell mistral5-gpu` (src/mistral5_gpu.rs, src/kernels_mistral5.cu), the CUDA path of
Mistral 5 Nano (GGUF arch `nemochonk`), checked against the CPU oracle `inkwell mistral5-ref`
(docs/measurements/2026-12-28_nano-oracle). It is a command-line path only: no server, no quantized KV, no
checkpoints, no LoRA yet.

## Setup

- Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, the same file and SHA-256 as the oracle measurement.
- Machine: TELETRAN-1, Ryzen 5 3600, 48 GB DDR4, RTX 5060 Ti 16 GB (driver 621.47), Windows 11. Kernels
  compiled at run time with NVRTC (compute_120), no CUDA toolkit.
- The weights stay in their GGUF blocks (MXFP4 experts, Q8_0, BF16, F32). Everything except the routed experts
  and the token embedding goes into VRAM. The embedding row is dequantized by the host from the mapped file.
- Routed experts: 28 MoE layers × 512 experts, 44.6 GiB. About 2950 to 3030 of the 14336 experts get a VRAM slot
  (768 MiB are kept free). The others are copied from the memory-mapped file when they are picked.
- Context 4096 (default), f16 KV cache, f32 recurrent states.
- Timing: quiet PC (only desktop apps; GPU at 0% and 620 MiB before each run). Each A/B has 3 interleaved
  runs; the median is given. Every run loads the model again from the file.

## The steps

1. **First correct engine.** One token at a time, one kernel per step of the CPU reference: hyper-connection
   read/write, DeltaProduct (conv + 3 Householder updates per token, the state in registers), attention with
   the lightning indexer, router top-10, latent experts, shared expert, dense FFN, output head. GEMVs from
   kernels.cu plus an MXFP4 GEMV. At first the experts sit in fixed slots (round-robin, lowest ids first), and a
   miss is copied into a staging slot after the router.
2. **Expert cache.** A global LRU over the VRAM slots: a miss takes the slot used longest ago (the hits of the
   same call are marked first, so a miss never evicts another pick of that call). The misses are copied by
   rayon threads from the mapped file into pinned memory, then one DMA per expert.
   `INKWELL_N5_NO_LRU=1` gives the fixed slots back, and `INKWELL_N5_PIN_STAGE=0` makes the driver copy
   straight from the file.
3. **CUDA graph and indexer selection on the GPU.** The stacked projections (q/k/v/beta/alpha/gate of
   DeltaProduct, q/k/v/indexer key of attention) are one GEMV each. The indexer top-2048 is a bitwise
   threshold search on order-preserving keys, with ties going to the lower cell, compacted by a block scan, so
   no host sync is needed. The step is captured as 29 graphs: each MoE router ends a piece, and the host
   routes between pieces. `INKWELL_NO_GRAPH=1` launches the kernels one by one. `INKWELL_N5_HOST_SELECT=1`
   does the top-k on the host and turns the graph off.
4. **Prompt in chunks of 512.** `INKWELL_N5_CHUNK=T` (default 512; 0 means one token at a time). Every layer
   runs on all the tokens of a chunk at once:
   - tiled GEMMs (kernels5.cu, plus an MXFP4 version grouped by expert);
   - conv and DeltaProduct walk the tokens inside one kernel;
   - per-token indexer scores and selection;
   - attention with an online softmax per (head, token).

   Per MoE layer, the host reads the picks of the whole chunk and gives a VRAM slot to every expert the chunk
   picks (LRU). The hits' GEMMs run first, then the misses in groups of 32 as their copies land, through two
   pinned halves. The latent-down projection and the shared expert run while the host routes.

## Quality

KLD(oracle || GPU) and the top-1 match per next-token prediction (`tools/kld.py` of the oracle measurement),
on the 371-token prompt of the oracle (`prompt-ids.txt`):

| run | KLD mean | p99 | max | same top-1 | perplexity (oracle 4.246) |
|---|---|---|---|---|---|
| step 1, one token at a time, dense | 0.00012 | | | 370/371 (`INKWELL_N5_CHECK`) | |
| step 3, one token at a time, dense | 0.00012 | 0.0027 | 0.0148 | 99.7% | 4.252 |
| step 4, chunks of 512, dense | 0.00004 | 0.0010 | 0.0043 | 99.7% | 4.248 |
| step 1, indexer top-k 64 (vs oracle top-k 64) | 0.000044 | | | 370/371 | |
| step 3, top-k 64 | 0.00004 | | 0.0027 | 99.7% | |
| step 4, chunks of 512, top-k 64 | 0.00007 | 0.0014 | 0.0067 | 99.7% | 4.250 |

- The LRU (step 2) gives byte-identical logits to the fixed slots. The graph and GPU selection (step 3) give
  byte-identical dense logits to step 2. With top-k 64, GPU selection and host selection give the same bytes.
- Chunks of 50, 100 and 512 give byte-identical logits: a GEMM row does not depend on the number of rows,
  and attention is per token.
- Against llama.cpp (prefill path) the GPU is where the oracle is: KLD 0.00192 (chunks) and 0.00199 (token by
  token), against 0.00189 for the oracle.

The real sparse indexer: `build.md` from the Inkwell docs, 3138 tokens (`ink-build12k.txt` from the oracle
run), oracle logits from position 1900 (`INKWELL_DUMP_FROM=1900`, 29 min on the CPU). Positions 2149 to 3136
(988 predictions, each attending to 2048 of up to 3137 cells):

| run | KLD mean | p99 | max | same top-1 | perplexity (oracle 5.497) |
|---|---|---|---|---|---|
| one token at a time (graph, GPU selection) | 0.00010 | 0.0019 | 0.0077 | 99.8% | 5.504 |
| chunks of 512 | 0.00008 | 0.0016 | 0.0122 | 99.7% | 5.500 |

## Speed (quiet PC, median of 3)

Decode: prompt `1,2599,9056,1398,10188,1460` ("The capital of France is"), 64 tokens greedy, 63 timed.
All runs generate the same text.

| build | tok/s (3 runs) | median | experts copied | host copying |
|---|---|---|---|---|
| step 1, fixed slots | 3.95, 7.00, 7.07 | 7.00 | 79.5% | |
| step 2, LRU, driver copies | 12.94, 13.42, 13.33 | 13.33 | 16.7% | |
| step 2, LRU, pinned staging | 4.86 (cold page cache), 15.25, 15.19 | 15.19 | 16.7% | 30 ms/token |
| step 3, graph | 15.92, 15.92, 15.96 | 15.92 | 17.0% | 30 ms/token |
| step 3, `INKWELL_NO_GRAPH=1` | 15.56, 15.64, 15.53 | 15.56 | 17.0% | 30 ms/token |

The step 1 and step 2 driver-copy rows are from an earlier A/B on the same quiet PC. The graph gains 2.3%:
about half of the 63 ms of a token is the host copying 47 experts from the mapped file. Step 3 has 46 fewer
slots than step 2 (2943 against 2989) because the chunk buffers take about 300 MiB.

Prompt:

| prompt | mode | tok/s (3 runs) | median | experts copied |
|---|---|---|---|---|
| 371 tokens | one token at a time | 5.90, 5.80, 6.22 | 5.90 | 21.8% of picks |
| 371 tokens | chunks of 512 | 65.52, 60.94, 41.47 | 60.94 | 9685 copies (9.3% of picks) |
| build.md, 3138 tokens | chunks of 512 | 57.09, 56.57, 59.07 | 57.09 | 57068 copies |
| build.md, 3138 tokens | one token at a time (1 run) | 13.86 | | 18.6% of picks |

In chunks, 89% of the prompt time is host copying (each chunk needs nearly all 512 experts of every MoE layer,
and most are not in VRAM).

## Regressions

The final binary was checked with `tools/bytes.sh` against the outputs from before this work (commit 3fafe0f).
This change touches no Inkling or Qwen4 code: src/main.rs only gains the `mistral5-gpu` command, and
src/mistral5.rs gains the module line.

- Inkling IQ3 logprobs (373 tokens + 32 generated, GPU): byte-identical (62854 bytes).
- Qwen4 and Inkling tokenizers: byte-identical.
- Qwen4 GPU vs CPU on 93 tokens (`INKWELL_Q4_CHECK=93`). Base: mean KLD 0.000079, 93/93. Four runs, three
  with the final binary and one with the step 1 binary:

  | run | mean KLD | same top | max logit difference |
  |---|---|---|---|
  | final binary, run 1 | 0.000354 | 92/93 | 1.1587 |
  | final binary, run 2 | 0.000079 | 93/93 | 1.1199 |
  | final binary, run 3 | 0.000079 | 93/93 | 1.1200 |
  | step 1 binary | 0.000079 | 93/93 | 1.1200 |

  Run 1 has one bad position (16, KLD 0.0318, other top token). Every run, base included, differs from the
  others in the last printed digits of some positions. The Qwen4 GPU path is not bit-exact from run to run,
  and once in four runs it had an outlier. This predates this work. It is worth a look on its own (a race in
  the Qwen4 expert path is the first suspect).
- Qwen4 GPU perplexity on 387 tokens: base 4.071; this binary 4.073 (run 1) and 4.070 (run 2). Same cause.

## Commands

```
# quality (one token at a time, with the CPU reference)
INKWELL_N5_CHUNK=0 INKWELL_N5_CHECK=371 inkwell mistral5-gpu <gguf> @prompt-ids.txt 8
# logits for kld.py
INKWELL_DUMP_LOGITS=gpu.bin inkwell mistral5-gpu <gguf> @prompt-ids.txt 1
INKWELL_DUMP_FROM=1900 INKWELL_DUMP_LOGITS=gpu.bin inkwell mistral5-gpu <gguf> <build.md ids> 1
INKWELL_DUMP_FROM=1900 INKWELL_DUMP_LOGITS=cpu.bin inkwell mistral5-ref <gguf> <build.md ids> 1
python tools/kld.py ids.txt cpu.bin gpu.bin
# decode speed
inkwell mistral5-gpu <gguf> 1,2599,9056,1398,10188,1460 64
```

Other switches: `INKWELL_NANO_TOPK=N` (indexer budget), `INKWELL_NANO_DENSE=1`, `INKWELL_N5_RESERVE_MB`,
`INKWELL_N5_VRAM_EXPERTS=N`, `INKWELL_N5_TRACE=FILE` (picks per MoE call), `INKWELL_N5_COUNT=FILE` and
`INKWELL_N5_PROFILE=FILE` (pick counts as a profile, and the first placement from it),
`INKWELL_N5_PROF=1` with `INKWELL_NO_GRAPH=1` (time per part), `INKWELL_N5_FUSED=0`.

## What is next

- Decode is bound by the expert copies. Candidates: a placement from a profile (`INKWELL_N5_PROFILE`), copying
  the next layer's likely experts ahead of time, and smaller experts in RAM.
- Server, quantized KV, checkpoints, LoRA.
