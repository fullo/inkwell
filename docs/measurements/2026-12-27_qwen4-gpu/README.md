# Qwen4 on CUDA, first version: how to check it (not yet run on a GPU)

Written in the cloud container, which has no GPU. What was checked there: the kernels compile with NVRTC 13.2 for
compute_120 (`inkwell qwen4-ptx`, test `qwen4_kernels_compile`), and the 118 other tests still pass. No number in
this folder comes from a GPU yet.

## What the first version does

- `src/kernels_qwen4.cu`: one kernel per step of the CPU reference (`src/qwen4.rs`): hyper-connection mix and
  combine, gated delta net (conv, l2 norm, delta rule on the 128x128 state, gated norm), full attention with the
  f16 KV cache and the QSA block selection, softmax top-8 routing, the PLE n-gram block. The matrix products use
  the GEMV kernels Inkling already has (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, BF16, F16, F32).
- `src/qwen4_gpu.rs`: loads the weights in their GGUF layout. The experts of as many layers as fit go to VRAM
  (768 MiB kept free, `INKWELL_Q4_RESERVE_MB`), the others to pinned RAM read over PCIe
  (`INKWELL_Q4_VRAM_EXPERT_LAYERS=N` forces the split). The PLE rows are gathered on the CPU.
- Known limits, on purpose for a first version: one token per forward (the prompt too), no CUDA graph, the QSA
  selection past 2052 tokens sorts the block scores on the CPU, attention uses one CTA per head (slow on long
  contexts). Speed comes after the logits match.

## Check on TELETRAN-1

Model: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (two parts, 19.11 + 10.73 GB) in `F:\GitHub\Inference\models\`.
Prompt: `docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt` (93 tokens).

1. GPU against the CPU reference, position by position:
   `set INKWELL_Q4_CHECK=93` then `inkwell qwen4-gpu <part 1> <ids> 8`.
   Pass: mean KLD and top-1 agreement at least as good as llama.cpp prefill against llama.cpp decode on the same
   text (KLD 0.0367, top-1 92.8%, oracle README); a bug shows up as KLD near 1 or above.
2. The same with `INKWELL_Q4_VRAM_EXPERT_LAYERS=0` (all experts in RAM) and `=40` if it fits: same logits
   expected, since only the place of the weights changes.
3. QSA: the 387-token text with `qwen4exp.attention.indexer.top_k` lowered to 32 in a copy of the GGUF, as in
   the oracle check, against `INKWELL_QSA_DENSE=1` and the CPU reference.
4. Then speed: generation tok/s with the split chosen by default, VRAM and RAM used.
