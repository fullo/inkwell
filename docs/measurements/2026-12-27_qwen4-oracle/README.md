# Qwen4 CPU oracle against llama.cpp (2026-12-27)

What was checked: whether `inkwell qwen4-ref` (src/qwen4.rs, the CPU reference for GGUF arch `qwen4exp`)
computes the same model as llama.cpp.

## Setup

- Model: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (2 files, 20,516,282,464 + 11,520,258,240 bytes).
- llama.cpp: master 3bc92c8, CPU build, 4 threads, default context settings (KV f16, flash attention on).
- Machine: cloud container, 4 cores, 15 GB RAM, no GPU. Speed numbers here are not engine numbers.
- Prompt: `prompt.txt` (English prose, Italian prose, Python code), 387 tokens from `llama-tokenize` (`prompt-ids.txt`).
- llama.cpp logits: `tools/dump.cpp` (whole prompt in one `llama_decode`, the prefill path) and
  `tools/dump1.cpp` (one token per `llama_decode`, the decode path). Our logits: `INKWELL_DUMP_LOGITS`.

## Results (386 next-token predictions)

| run | mean NLL | perplexity |
|---|---|---|
| llama.cpp, prefill path | 1.3937 | 4.030 |
| llama.cpp, decode path | 1.4028 | 4.066 |
| Inkwell CPU oracle | 1.4026 | 4.066 |

| pair | KLD mean | KLD median | KLD p99 | same top-1 |
|---|---|---|---|---|
| llama.cpp prefill vs llama.cpp decode | 0.03666 | 0.00810 | 0.3473 | 92.8% |
| llama.cpp prefill vs oracle | 0.04338 | 0.01030 | 0.3647 | 93.0% |
| llama.cpp decode vs oracle | 0.04471 | 0.01030 | 0.4166 | 91.0% |

Reading: the oracle is as far from llama.cpp as llama.cpp's two own paths are from each other, and its
perplexity equals llama.cpp's decode path. Small rounding differences grow along the 40 layers (the top-8
expert choice flips when two experts are close), so this model has a high noise floor: a KLD near 0.04 is
what llama.cpp gets against itself.

## Tensor-by-tensor check

With `INKWELL_QSIM=1` the oracle rounds activations as llama.cpp's CPU backend does before each matmul
(q8_0 blocks for Q8_0/IQ4_NL weights, q8_K blocks for K-quants and IQ4_XS, bf16/f16 for BF16/F16 weights,
f16 Q/K/V in attention). With it, on one token, layer 0 and layer 1 (including the PLE n-gram block) match
llama-eval-callback to the printed 4 decimals and to the tensor sums. Without it, layer 0 matches an
independent float64 computation in Python (gguf-py dequantization) to 4 decimals, while llama.cpp differs by
up to 6% on single values: that is llama.cpp's activation rounding, not a difference in the model.
