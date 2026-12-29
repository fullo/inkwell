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

## QSA (sparse attention) check

QSA keeps, for each token, the top `indexer.top_k / 4` blocks of 4 tokens plus the token's own incomplete
block. With the model's value (2048) it only selects from 2052 tokens on. A run that long did not finish in
the cloud container (it restarted twice, the model does not fit in its 15 GB of RAM). So the check lowers
`qwen4exp.attention.indexer.top_k` in the GGUF copy, the same file both programs read, then restores it:

- top_k 256 (64 blocks, selection from token 259 on): oracle vs dense attention KLD 0.0038, too small a
  change to tell a right selection from a wrong one.
- top_k 32 (8 blocks, selection from token 35 on), 351 positions of the same 387-token prompt:

| pair | KLD mean | KLD median | same top-1 |
|---|---|---|---|
| llama.cpp prefill vs llama.cpp decode | 0.06338 | 0.01212 | 91.8% |
| llama.cpp prefill vs oracle with QSA | 0.05114 | 0.01243 | 92.3% |
| llama.cpp decode vs oracle with QSA | 0.06261 | 0.01456 | 92.0% |
| llama.cpp prefill vs oracle, dense (`INKWELL_QSA_DENSE=1`) | 0.08075 | 0.01916 | 90.1% |
| llama.cpp decode vs oracle, dense | 0.07961 | 0.01984 | 89.5% |
| oracle with QSA vs oracle dense | 0.07349 | 0.01717 | 91.2% |

Mean NLL from token 35: llama.cpp prefill 1.3339, decode 1.3325, oracle with QSA 1.3552, oracle dense 1.3454.

Reading: with 8 blocks the selection changes the output (QSA vs dense KLD 0.073), and the oracle with QSA
is as close to llama.cpp as llama.cpp's two paths are to each other, while the dense oracle is further away.
Its NLL is 0.021 higher than llama.cpp's on this one text; with the real top_k (2048) the 387-token run
above has the same perplexity as llama.cpp's decode path.

## Tokenizer and chat template

- `tokenizer.ggml.pre` "qwen4" (and "qwen35") selects the Qwen3.5 pre-tokenizer regex; any other value keeps
  Inkling's. `inkwell tokenize` gives the same ids as `llama-tokenize --no-escape` on `prompt.txt` (387),
  llama.cpp's docs/build.md (first 12,000 bytes, 3,258 ids) and a 112-token edge-case text (accents, CJK,
  emoji with joiners, tabs, contractions, `<|im_start|>`/`<|im_end|>`).
- `tokenizer::qwen4_chat_prompt` renders the text-only part of the GGUF's Jinja template; the unit test holds
  strings rendered from the template with jinja2.
