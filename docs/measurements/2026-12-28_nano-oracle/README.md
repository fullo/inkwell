# Mistral 5 Nano CPU oracle against llama.cpp (2026-12-28)

What was checked: whether `inkwell mistral5-ref` (src/mistral5.rs, the CPU reference for GGUF arch `nemochonk`)
computes the same model as llama.cpp, and how much memory a CUDA engine for this model would need on
TELETRAN-1. There is no GPU engine for this model yet.

## Setup

- Model: `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` at commit f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b,
  file `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, 53,382,640,032 bytes,
  SHA-256 ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347 (the same as Hugging Face lists).
  It was converted from `mistralai/NemoChonk-Nano-95B-A7B-Preview` 8b1fcd4; the later mistralai commit 001e8a3
  only edits the README. Routed experts are MXFP4. The other tensors are Q8_0, BF16 (hc mix, indexer proj) or
  F32 (router, norms).
- llama.cpp: b13759 (fb64e154a6a6), the first tag with `src/models/nemochonk.cpp` on this machine. CPU build
  (MSVC 2022, Ninja, `GGML_NATIVE=ON`, AVX2), 12 threads, KV f16, weights mmapped, no repacking
  (`use_extra_bufts = false`: a repacked copy of 53 GB does not fit in 48 GB of RAM).
- Machine: TELETRAN-1, Ryzen 5 3600 (6 cores, 12 threads, AVX2), 48 GB DDR4, RTX 5060 Ti 16 GB (not used
  here). The 53 GB file is read through mmap from F:, so the runs are bound by the page cache.
- Prompt: `prompt.txt`, the same text as the Qwen4 oracle (English prose, Italian prose, Python code), 371
  tokens with BOS (`prompt-ids.txt`, from `llama-tokenize`).
- llama.cpp logits: `tools/dump.cpp`. It feeds the prompt in `llama_decode` calls of N tokens: the whole prompt
  (prefill path), 1 (decode path) or 64 (blocks). An optional argument overrides
  `nemochonk.attention.indexer.top_k`. Our logits: `INKWELL_DUMP_LOGITS`. `tools/kld.py` computes NLL and
  KLD(a || b) per position.

## Results (370 next-token predictions, real top_k 2048)

With 371 tokens the indexer keeps every cell, so attention is dense in both programs.

| run | mean NLL | perplexity |
|---|---|---|
| llama.cpp, prefill path | 1.4462 | 4.247 |
| llama.cpp, decode path | 1.4470 | 4.250 |
| Inkwell CPU oracle | 1.4459 | 4.246 |

| pair | KLD mean | KLD median | KLD p99 | KLD max | same top-1 |
|---|---|---|---|---|---|
| llama.cpp prefill vs llama.cpp decode | 0.00268 | 0.00097 | 0.0214 | 0.0343 | 98.1% |
| llama.cpp prefill vs oracle | 0.00189 | 0.00073 | 0.0141 | 0.0263 | 97.8% |
| llama.cpp decode vs oracle | 0.00199 | 0.00077 | 0.0218 | 0.0354 | 98.6% |

Blocks of 64 tokens (llama.cpp `n_batch = n_ubatch = 64`), positions 64 to 369 (306 predictions):

| pair | KLD mean | same top-1 |
|---|---|---|
| llama.cpp prefill vs llama.cpp blocks of 64 | 0.00036 | 100% |
| llama.cpp decode vs llama.cpp blocks of 64 | 0.00298 | 97.7% |
| llama.cpp blocks of 64 vs oracle | 0.00203 | 97.7% |

Perplexity on those positions: llama.cpp blocks of 64 3.743, oracle 3.739.

Reading: the oracle is closer to each llama.cpp path than llama.cpp's prefill and decode paths are to each
other, and its perplexity is within 0.004 of both. The noise floor of this model is about 15 times lower
than Qwen4's (KLD 0.0027 between llama.cpp's own paths, against 0.037).

### With llama.cpp's activation rounding

`INKWELL_QSIM=1` rounds the activations as llama.cpp's CPU backend does before each matmul: q8_0 blocks of 32
for Q8_0 and MXFP4 weights, bf16 for BF16 weights (this includes the hc streams before the BF16 mix), f16 for
the KV and indexer caches. Over the 370 predictions:

| pair | KLD mean |
|---|---|
| llama.cpp prefill vs oracle with QSIM | 0.00284 |
| llama.cpp decode vs oracle with QSIM | 0.00277 |
| oracle vs oracle with QSIM | 0.00203 |

Perplexity with QSIM: 4.253. Simulating the rounding does not bring the oracle closer to llama.cpp on the
whole prompt, so the oracle keeps f32 activations by default. QSIM is for the tensor-by-tensor check below.

One fix came out of QSIM: after relu² a block of 32 can hold only subnormal values. 127/amax is then infinite
and 0·inf gives NaN (layer 18, token 2). ggml's quantizer gives id 0 there; the oracle now does the same when
amax ≤ 1e-30.

## Tensor-by-tensor check

On "The capital of France is" (ids 1,2599,9056,1398,10188,1460), against `llama-eval-callback`:

- Layer 0 matches to the 4 printed decimals: attn_norm, the DeltaProduct conv output, the DeltaProduct output,
  attn_q. The mixer output is 0.2763 against 0.2765; the FFN output differs by about 0.1–0.2%.
- Layer 3 (the first MoE layer with attention) picks the same top-10 experts.
- The per-layer residual difference grows with depth (`tools/cmp_lout.py`: on the last token up to about 1.2
  in absolute value at layer 25). This is rounding amplified by small residual streams and RMS norms, and it
  does not show in the logits: the oracle predicts " Paris" (13125) with p = 0.69.
- Rounding the hc streams to bf16 before the BF16 mix, as llama.cpp's CPU matmul does, matches its tensors
  better than f32 streams (this is part of QSIM).

## Indexer (sparse attention) check

The lightning indexer keeps the top `nemochonk.attention.indexer.top_k` cells (2048 in the GGUF) and is dense
up to that many cells. On a 371-token text the selection never runs with the real value. So both programs get
a smaller top_k: `tools/dump.cpp` overrides the GGUF key at load time, the oracle reads `INKWELL_NANO_TOPK`.
The file is not modified. `INKWELL_NANO_DENSE=1` forces dense attention in the oracle.

top_k 64, positions 64 to 369 (306 predictions):

| pair | KLD mean | same top-1 |
|---|---|---|
| llama.cpp prefill k64 vs llama.cpp decode k64 | 0.00289 | — |
| llama.cpp prefill k64 vs oracle k64 | 0.00258 | 98.0% |
| llama.cpp decode k64 vs oracle k64 | 0.00256 | — |
| llama.cpp prefill k64 vs oracle dense | 0.00384 | — |
| llama.cpp decode k64 vs oracle dense | 0.00402 | — |
| oracle dense vs oracle k64 | 0.00336 | — |
| llama.cpp prefill dense vs llama.cpp prefill k64 | 0.00458 | — |

Perplexity: llama.cpp prefill k64 3.771, decode k64 3.727, oracle k64 3.743.

top_k 16, positions 16 to 369 (354 predictions):

| pair | KLD mean | same top-1 |
|---|---|---|
| llama.cpp prefill k16 vs oracle k16 | 0.00275 | 96.9% |
| llama.cpp prefill k16 vs oracle dense | 0.01734 | 93.5% |
| oracle dense vs oracle k16 | 0.01642 | — |
| llama.cpp prefill dense vs llama.cpp prefill k16 | 0.01795 | — |

Perplexity: llama.cpp prefill k16 4.067, oracle k16 4.084.

Reading: with 16 cells the selection changes the output six times more than the noise (KLD 0.017 against the
dense run), and the oracle with the selection stays at the noise floor against llama.cpp with the selection
(0.0028). With 64 cells the change is smaller (0.003–0.005) but the same order holds.

## MXFP4

`GgmlType::MXFP4` (type 39, blocks of 32 values in 17 bytes) is dequantized in src/quant.rs: an E8M0 scale
2^(e−128) (subnormal for e < 2) and the doubled e2m1 table, low nibbles for the first 16 values and high
nibbles for the last 16. The unit test `dequant_mxfp4_matches_gguf_py` is bit-exact against gguf-py at b13759
on 6 blocks with scales 0, 1, 2, 100, 127 and 200 (`src/testdata/dequant_mxfp4_golden.json`, made by
`tools/gen_mxfp4_golden.py`). The GPU and Metal engines refuse MXFP4 with a clear error; only the oracle reads it.

## Tokenizer and chat template

- `tokenizer.ggml.pre` "tekken-num3" selects the Tekken regex with digits split in groups of three from the
  right. `inkwell mistral5-tok` gives the same ids as `llama-tokenize --ids --no-escape` on `prompt.txt` (371),
  `tokenizer-edge.txt` (208: accents, CJK, emoji with joiners, tabs, long numbers, control tokens) and the first
  12,000 bytes of llama.cpp's docs/build.md (3,138).
- `tokenizer::mistral5_chat_prompt` renders the text part of the GGUF's Jinja template: system prompt,
  `[MODEL_SETTINGS]{"reasoning_effort": …}` before the first user turn, `[INST]…[/INST]`, assistant turns
  closed by `</s>`, messages of the same role joined with a blank line. The unit test holds two strings rendered
  from the template with jinja2 (`tools/render_tpl.py`, `src/testdata/mistral5_chat_*.txt`).

## Timings (CPU, 12 threads, not engine numbers)

| run | time |
|---|---|
| oracle, 371 tokens one at a time | 175–225 s (0.5–0.6 s/token) |
| llama.cpp prefill path | ~125 s |
| llama.cpp decode path | ~194 s |
| llama.cpp blocks of 64 | ~141 s |
| llama-eval-callback, 6 tokens | 83 s |

The oracle is rerun deterministically: with the final binary `oracle.bin` is byte-identical to the first run.

## Memory plan for a CUDA engine

Measured from the GGUF (`tools/mem.py`):

| part | size |
|---|---|
| routed experts (28 MoE layers, MXFP4) | 44.625 GiB |
| DeltaProduct, norms, hc | 1.961 GiB |
| shared expert, latent down/up, router | 0.992 GiB |
| output head | 0.797 GiB |
| token embedding | 0.797 GiB |
| dense MLP (layers 0, 1, 38, 39) | 0.299 GiB |
| attention and indexer (8 layers) | 0.228 GiB |
| total | 49.699 GiB |

One expert (up + down, MXFP4) is 3.188 MiB. With 10 experts per token a token reads 31.9 MiB per MoE layer,
0.872 GiB of experts per token.

Estimates, not measured:

- KV cache: 8 attention layers × (256 K + 256 V) f16 plus the 128-wide f16 indexer key ≈ 10 KiB per token:
  about 0.31 GiB at 32K, 1.25 GiB at 128K, 10 GiB at 1M.
- Recurrent state: 32 DeltaProduct layers × (24 heads × 64 × 128 f32 + conv 3 × 16896 f32) ≈ 30–50 MB per
  sequence.
- VRAM: of the 16 GB about 0.5 GB is taken by the desktop. Everything but the routed experts is 5.07 GiB;
  with the token embedding in RAM 4.28 GiB. With KV and work buffers that leaves about 8–9 GiB for
  experts, about 19% of them. About 36 GiB of experts stay in host RAM. With 35.6 GB of RAM free at the start
  of this work, a pinned copy of all of them does not fit next to the system; they must stay mmapped (or
  pinned only in part), as the Inkling engine already does with its expert cache.
- Decode: if 80% of the experts a token needs are not in VRAM (~0.7 GiB per token) and they cross PCIe Gen4 x8
  at the ~13.5 GB/s measured earlier on this machine, the copies alone take ~55 ms per token, a ceiling of
  ~15–18 tok/s before any hit rate from an expert LRU. Running the missed experts on the CPU instead is the
  other option to measure.
- Prefill: a block of tokens touches nearly all experts, so each block reads the 44.6 GiB once: ~3.3 s per
  block over PCIe, which only pays off with large blocks.

## Commands

```
# tokenizer
inkwell mistral5-tok <gguf> prompt.txt
llama-tokenize -m <gguf> -f prompt.txt --ids --no-escape --log-disable

# logits
INKWELL_DUMP_LOGITS=oracle.bin inkwell mistral5-ref <gguf> <ids> 1
nano-dump <gguf> <ids> llama_prefill.bin 371
nano-dump <gguf> <ids> llama_decode.bin 1
nano-dump <gguf> <ids> llama_chunk64.bin 64
nano-dump <gguf> <ids> llama_prefill_k64.bin 371 64
INKWELL_NANO_TOPK=64 INKWELL_DUMP_LOGITS=oracle_k64.bin inkwell mistral5-ref <gguf> <ids> 1
INKWELL_QSIM=1 INKWELL_DUMP_LOGITS=oracle_qsim.bin inkwell mistral5-ref <gguf> <ids> 1

# comparison (from = first position)
python -I tools/kld.py prompt-ids.txt llama_prefill.bin oracle.bin [from]

# tensors
llama-eval-callback -m <gguf> -p "The capital of France is" -n 1 --no-repack -t 12 -c 256 > evalcb.txt
INKWELL_QDBG=1 INKWELL_QSIM=1 inkwell mistral5-ref <gguf> 1,2599,9056,1398,10188,1460 3 2> ref6.dbg
python -I tools/cmp_lout.py evalcb.txt ref6.dbg 6
```

`nano-dump` is `tools/dump.cpp` built against llama.cpp's libraries with `tools/build_dump.cmd`.

## Inkling and Qwen4 unchanged

The base binary (d968da9) and the new one, same commands (`tools/bytes.sh`):

- Byte-identical: Inkling IQ3 logprobs (373 tokens + 32 generated, GPU, 62,854 bytes of output), the Qwen4
  tokenizer and the Inkling tokenizer on `prompt.txt`, and the Qwen4 CPU reference logits on 93 tokens
  (`INKWELL_DUMP_LOGITS`, 92,375,040 bytes) with its generated text.
- Not byte-identical, and not between two runs of the same binary either: the Qwen4 CUDA engine. Its expert
  cache swaps a different number of experts each run (4,670–4,696 swaps on 387 tokens), so the last digits
  move. Perplexity on 387 tokens, three runs each: base 4.071, 4.073, 4.073; new 4.084, 4.081, 4.070. With
  `INKWELL_Q4_CHECK=93` (CUDA against the CPU reference) both binaries print mean KLD 0.000079, the same top-1
  on 93/93 positions, max |dlogit| 1.1200 and the same generated text; single positions move by 0.000001 in
  KLD or 0.0001 in |dlogit|.
- The changes outside the new files only add MXFP4 to the type enum (type 39 was `Other(39)` before, refused
  the same way) and to the matches that refuse it, plus the "nemochonk" error in model.rs.
