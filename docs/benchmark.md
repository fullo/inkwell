# Inkwell benchmarks

*[Leggi in italiano](benchmark.it.md) · [back to the README](../README.md)*

Every number on this page was measured with **Inkwell v0.6.0** (tag f6434e1; the same engine as main 20d3f0e) on one
machine: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47), Windows 11, with
0.9-1.4 GB of VRAM held by the desktop and no other engine running. Each measurement has a folder with the raw output,
the exact commands and the environment: [measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md). The llama.cpp numbers come from
llama-server build b12858 and carry their date. The benchmark tables of earlier versions are in the history
([appendix](history.md#appendix-the-benchmark-page-before-v06)).

## How to read this page

- **tokens/s** is words per second, roughly: a token is about three quarters of an English word.
- **Prompt** (prefill) is how fast Inkwell reads what you send: the conversation, a document, a book.
- **Generation** (decode) is how fast it writes the answer.
- **Context** is how much text is already in the model's memory when the measure is taken. Reading and writing slow
  down as the context grows, because every new token looks back at all of it.
- **KV** is how that memory is stored: `f16` (16 bits, the reference), `q8` (8 bits), `q4` (4 bits) or `mix`
  (the latest 8,192 tokens at 8 bits, older ones at 4 bits, the default).
- **VRAM** is the graphics memory used; **experts in RAM** is the part of the model that did not fit and is read
  from the PC's memory over PCIe. The token-embedding table (0.23-0.46 GiB) always stays in RAM and is not counted.
- **Same top-1 token** is how often the model, given the same text, would choose the same next token as the
  reference. Higher is better.
- **ΔNLL** is how much more "surprised" the model is by the real text than the reference, in nats per token. Lower
  is better; +0.001 means about 0.1% more perplexity (e^0.001 ≈ 1.001).

## Method

- **Corpus**: the llama.cpp sources at tag `v1.1.0` (commit `1715275226`), cloned into `bench/corpus/`; see
  [Reproducing](#reproducing).
- **Speed**: `bench/bench.ps1 speed` or `inkwell matrix <model> <kv> <context>`: read <context> tokens of the corpus,
  then generate 128 tokens greedily. 3 runs per configuration, median and range.
- **Quality**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: the first 32,768 tokens of the corpus are fed to the
  model (teacher forcing), and at every position its prediction is compared with the one UD-Q8_K_XL made with f16
  KV. One run per row; the noise band below says how far one run can move.
- **llama.cpp**: llama-server (`-fa on -ngl 999 -np 1`), the same file and corpus, `cache_prompt: false`, 128
  generated tokens, 3 requests, timings from the server's own log. `llama-bench` is not used for prompt speed: at
  128K tokens with 8-bit memory it gave 807 tokens/s where llama-server read 1,051 (2026-12-04).

## The modes

| mode | file | size | for |
|---|---|---|---|
| precise | `Inkling-2-Mini-official-NVFP4.gguf` (built from the official weights) | 15.6 GB | normal conversations, up to 65,536 tokens by default |
| precise (fallback) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | used when the file above is missing (not measured with v0.6) |
| fast | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | long conversations on a 16 GB card |
| ultra-fast | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | meant for 12 GB cards (not tested on one), or when nothing else fits |

## Speed

Tokens/s, median of 3 runs ([fast 32K/128K](measurements/2026-12-05_v0.6/0-same-bit-iq3/README.md), [fast 256K](measurements/2026-12-05_v0.6/3-speed256k/results.md),
[precise and ultra-fast](measurements/2026-12-05_v0.6/4-speed-modes/results.md)).

| weights | KV | context | prompt | generation | VRAM | experts in RAM |
|---|---|---|---|---|---|---|
| official NVFP4 | mix | 32K | 813 | 45.7 | 15.1 GiB | 1.42 GiB |
| official NVFP4 | q8 | 32K | 811 | 44.8 | 15.2 GiB | 1.42 GiB |
| official NVFP4 | mix | 128K | 610 | 35.4 | 15.2 GiB | about 2.1 GiB |
| official NVFP4 | q8 | 128K | 485 | 28.0 | 15.0 GiB | about 3.2 GiB |
| UD-IQ3_XXS | q8 | 32K | 1,861 | 68.5 | 14.4 GiB | none |
| UD-IQ3_XXS | mix | 32K | 1,864 | 70.8 | 14.3 GiB | none |
| UD-IQ3_XXS | q4 | 32K | 1,869 | 71.5 | 14.2 GiB | none |
| UD-IQ3_XXS | q8 | 128K | 1,321 | 52.7 | 15.2 GiB | none |
| UD-IQ3_XXS | mix | 128K | 1,458 | 59.0 | 15.1 GiB | none |
| UD-IQ3_XXS | q4 | 128K | 1,461 | 60.3 | 15.0 GiB | none |
| UD-IQ3_XXS | q8 | 256K | 409 | 29.9 | 15.1-15.3 GiB | 1.82 GiB |
| UD-IQ3_XXS | mix | 256K | 921 | 48.8 | 15.0 GiB | none |
| UD-IQ3_XXS | q4 | 256K | 923 | 50.5 | 14.9 GiB | none |
| UD-IQ2_XXS | mix | 32K | 1,554 | 72.4 | 11.1 GiB | none |
| UD-IQ2_XXS | q8 | 32K | 1,549 | 69.9 | 11.3 GiB | none |
| UD-IQ2_XXS | mix | 128K | 1,259 | 60.0 | 12.0 GiB | none |
| UD-IQ2_XXS | q8 | 128K | 1,243 | 54.0 | 13.3-13.7 GiB | none |

- Precise mode does not fit in 16 GB: part of the experts is read from RAM over PCIe, more as the context grows and
  the KV takes their place. At 128K mixed memory generates 26% faster than 8-bit memory (35.4 against 28.0) because
  it leaves about 1 GiB more of experts on the card.
- With 8-bit memory at 256K the fast weights no longer fit either: 1.82 GiB of experts go to RAM and generation drops
  to 29.9 tokens/s. With 4-bit or mixed memory everything stays on the card.
- Since v0.6 the prompt chunk (512, 1,024 or 2,048 tokens) is the largest that fits in the free VRAM at startup
  (`INKWELL_PT` forces it), so the VRAM column is close to 16 GiB.

## Quality

Against UD-Q8_K_XL with f16 KV, 32,768 tokens ([measurement 1](measurements/2026-12-05_v0.6/1-quality/results.md)):

| weights | mode | KV | same top-1 token | ΔNLL (nats/token) |
|---|---|---|---|---|
| official NVFP4 | precise | f16 | 97.28% | +0.0011 |
| official NVFP4 | precise | q8 | 97.30% | +0.0019 |
| official NVFP4 | precise | mix | 97.24% | +0.0019 |
| official NVFP4 | precise | q4 | 97.04% | +0.0024 |
| UD-IQ3_XXS | fast | f16 | 95.92% | +0.0057 |
| UD-IQ3_XXS | fast | q8 | 95.93% | +0.0056 |
| UD-IQ3_XXS | fast | mix | 95.92% | +0.0059 |
| UD-IQ3_XXS | fast | q4 | 95.87% | +0.0060 |
| UD-IQ2_XXS | ultra-fast | f16 | 92.26% | +0.0262 |
| UD-IQ2_XXS | ultra-fast | q8 | 92.28% | +0.0262 |
| UD-IQ2_XXS | ultra-fast | mix | 92.24% | +0.0267 |
| UD-IQ2_XXS | ultra-fast | q4 | 92.18% | +0.0274 |

- **Noise band**: the same run repeated 3 times (UD-IQ3_XXS, q4) gave ΔNLL +0.0056 to +0.0066. The GPU does not add
  numbers in a fixed order, so differences below about 0.001 are noise: for UD-IQ3_XXS the four KV formats cannot be
  told apart at 32K tokens.
- **The KV format alone**, at 49,152 tokens against f16 KV with the same weights (UD-IQ3_XXS,
  [measurement 2](measurements/2026-12-05_v0.6/2-kvcost/results.md)): q8 98.51% same top-1 token and ΔNLL −0.0003, mix 98.31% and −0.0002 (both
  within noise of zero); q4 97.85% and +0.0007 (+0.0001 to +0.0015 in 3 runs).
- The precise file is the closest to the reference (+0.0011 with f16 KV, a fifth of UD-IQ3_XXS); UD-IQ2_XXS costs
  4.6 times UD-IQ3_XXS: about one prediction in 13 differs from the reference.

## Inkwell and llama.cpp, same bits

Same card, same file, Inkwell's `q8` against llama.cpp's `q8_0` and `q4` against `q4_0` (the same format: groups of
32 values with a 16-bit scale). Prompt / generation in tokens/s.

**Fast file (UD-IQ3_XXS).** Inkwell: median of 3 runs. llama.cpp: median of 3 requests on 2026-12-05 (32K, 128K) and
first request on 2026-12-04 (256K) ([data](measurements/2026-12-05_v0.6/0-same-bit-iq3/README.md), [llama.cpp 2026-12-04](measurements/2026-12-04_llamacpp/README.md)).

| memory | context | Inkwell 0.6 | llama.cpp | Inkwell faster by (prompt / generation) |
|---|---|---|---|---|
| 8 bits | 32K | 1,861 / 68.5 | 1,389 / 57.6 | 34% / 19% |
| 8 bits | 128K | 1,321 / 52.7 | 1,068 / 42.6 | 24% / 24% |
| 8 bits | 256K | 409 / 29.9 (1.82 GiB of experts in RAM) | 60 / 3.8 (\*) | |
| 4 bits | 32K | 1,869 / 71.5 | 1,428 / 58.4 | 31% / 22% |
| 4 bits | 128K | 1,461 / 60.3 | 1,075 / 43.0 | 36% / 40% |
| 4 bits | 256K | 923 / 50.5 | 693 / 30.1 (\*\*) | 33% / 68% |

(\*) 8-bit memory at 256K does not fit on the card with every layer on the GPU and runs from system memory: measured
with `llama-bench` on 2026-12-02, one run; reading 262,144 tokens at 60 tokens/s takes over an hour, so it was not
measured again. (\*\*) First of three requests: llama-server read the second and third 256K prompts at 365 and 201
tokens/s (384, 734 and 1,311 s per request), generation 30.7. The cause was not investigated.

**Precise file (official NVFP4), 8-bit memory, 32K tokens.** Neither engine fits this file in 16 GB; llama.cpp keeps
the experts of N layers on the CPU (`-ncmoe N`), Inkwell reads part of the experts from RAM over PCIe
([measurement 5](measurements/2026-12-05_v0.6/5-llama-nvfp4/results.md), [5b](measurements/2026-12-05_v0.6/5b-llama-ncmoe/results.md)):

| engine | setting | prompt | generation |
|---|---|---|---|
| Inkwell 0.6 | `--kv q8` | 811 | 44.8 |
| llama.cpp | `-ncmoe 2` (its fastest) | 1,336 | 49.2 |
| llama.cpp | `-ncmoe 3` | 1,202 | 46.4 |
| llama.cpp | `-ncmoe 4` | 1,076 | 43.6 |
| llama.cpp | `-ncmoe 6` | 926 | 39.8 |
| llama.cpp | `-ncmoe 8` | 628 | 30.9 |
| llama.cpp | `-ncmoe 0` | 112 | 6.6 (does not fit, runs from system memory) |

On the precise file a tuned llama.cpp reads 65% faster and generates 10% faster than Inkwell 0.6.

## Long context

- **Resume after a restart** ([measurement 6](measurements/2026-12-05_v0.6/6-resume/results.md)): a 130,676-token conversation and a question,
  then the server is stopped and started again and the same conversation comes with a second question.

  | | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit |
  |---|---|---|---|---|
  | first request | 125.0 s | 131.5 s | 98.4 s | 130.6 s |
  | state saved to disk | automatic, 3.04 GB | by hand (`/slots/0?action=save`): 6.4 s, 2.66 GB | automatic, 2.73 GB | by hand: 3.6 s, 1.42 GB |
  | server start | 5.2 s | 11.0 s | 5.2 s | 11.0 s |
  | restore | automatic, 0.71 s inside the request | by hand (`action=restore`): 2.1 s | automatic, 0.55 s | by hand: 1.7 s |
  | answer (Inkwell: restore included) | 2.7 s | 3.0 s | 2.7 s | 3.8 s |
  | **from start to answer** | **7.9 s** | **16.1 s** | **7.9 s** | **16.5 s** |
  | without the manual save and restore | the same | 139.9 s (reads everything again) | the same | 139.6 s |

  llama.cpp measured on 2026-12-04. With 4-bit memory the v0.6 cache file is larger than needed: each checkpoint
  saves the sliding-window ring sized for 1,024 positions plus a 2,048-token prompt chunk, where 1,024 would be
  enough to resume.
- **Needle in a haystack** ([measurement 7](measurements/2026-12-05_v0.6/7-niah/results.md)): a 5-digit code hidden at 10%, 50% and 90% of the
  corpus, asked for at the end (`reasoning_effort: low`, 600 answer tokens), the same texts for both engines.

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell 0.6, 8-bit | 3/3 (26-28 s) | 3/3 (53-54 s) | 3/3 (117-120 s) | - |
  | llama.cpp, 8-bit (2026-12-04) | 3/3 | 3/3 | 3/3 (129-132 s) | - |
  | Inkwell 0.6, 4-bit | 3/3 (27-28 s) | 3/3 (51-53 s) | 3/3 (116-117 s) | 3/3 (290-294 s) |
  | llama.cpp, 4-bit (2026-12-04) | 3/3 | 3/3 | 3/3 (134-138 s) | 3/3 (384, 734, 1,311 s) |

  21 of 21 for both. Times are the whole request.
- **Largest context with every layer on the GPU** ([measurement 8](measurements/2026-12-05_v0.6/8-maxctx/results.md)), a short request after
  the start:

  | | context | starts | experts in RAM | generation, short prompt |
  |---|---|---|---|---|
  | Inkwell 0.6, 4-bit | 327,680 | yes | 0.24 GiB | 73.9 tokens/s |
  | Inkwell 0.6, 4-bit | 393,216 | yes | 0.97 GiB | 58.6 tokens/s |
  | Inkwell 0.6, 8-bit | 327,680 | yes | 2.76 GiB | 38.5 tokens/s |
  | Inkwell 0.6, 8-bit | 393,216 | yes | 3.83 GiB | 32.0 tokens/s |
  | llama.cpp, 4-bit (2026-12-03) | 327,680 | yes | - | not measured |
  | llama.cpp, 4-bit (2026-12-03) | 393,216 | refused | - | - |
  | llama.cpp, 8-bit (2026-12-04) | 262,144 and 327,680 | yes, with "failed to fit params to free device memory": it runs from system memory | - | 5.9 tokens/s |

## Checks

[Measurement 9](measurements/2026-12-05_v0.6/9-checks/results.md): the card reads its memory at 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`,
the specification says 448 GB/s). Against the CPU reference on a 25-token prompt: median KL 0.0012 per token when
generating one token at a time (`gpu-check`), 0.014 at the end of a batched prompt read (`pcheck`); the greedy token
differs at 2 of 41 positions, both near-ties.

[Measurement 10](measurements/2026-12-05_v0.6/10-console/results.md): with a 929-token prompt and 256 generated tokens, an open console costs
0.9% of the generation speed in cumulative mode and 4.2% in token-by-token mode with no pause.

## Reproducing

`bench/bench.sh` (Linux, macOS, Git Bash) and `bench\bench.ps1` (Windows PowerShell) run the same measurements the same
way on any machine and write the results to `bench/results/<date>_<commit>/`:

```powershell
cargo build --release
.\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # prompt and generation speed
.\bench\bench.ps1 ref -ModelRef models\Inkling-2-Mini-UD-Q8_K_XL.gguf               # once: the quality reference
.\bench\bench.ps1 quality -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf              # same top-1 token and ΔNLL
.\bench\bench.ps1 noise -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # how much ppl moves between runs
.\bench\bench.ps1 niah -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                 # needle in a haystack at 128K
.\bench\bench.ps1 all -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                  # everything above but ref
```

```bash
cargo build --release
MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf bench/bench.sh all
MODEL_REF=models/Inkling-2-Mini-UD-Q8_K_XL.gguf bench/bench.sh ref
```

What makes the numbers comparable between machines and runs:

- **Fixed corpus.** The text is the llama.cpp source tree at tag `v1.1.0` (commit `1715275226`), cloned into
  `bench/corpus/` without line-ending conversion; the scripts check the commit and that no file changed. Files are
  named relative to the corpus folder with `/`, so the text is the same on Windows and Linux.
- **Several runs.** Every speed is measured `-Repeat` / `REPEAT` times (default 3); the summary gives the median and
  the range (min-max). One run can be off by 10% (a background program, the GPU clock): look at the range before
  trusting a difference.
- **A noise band for quality.** `noise` repeats the same ppl run (default 3 times, q4 KV). The GPU does not add
  numbers in a fixed order, so ΔNLL moves by about ±0.0005 between identical runs; two builds whose ΔNLL differ by
  less than the band are equal.
- **The reference is rebuilt, not shipped.** `ref` runs UD-Q8_K_XL with f16 KV over the first 32,768 corpus tokens
  and saves its predictions in `bench/corpus/ref_q8xl_32k.bin` (256 KB). It needs that 23 GB file once.
- **The environment is recorded.** `env.json` holds the Inkwell commit (and whether the tree had changes), the model,
  the corpus, the GPU name, driver, maximum clocks, temperature and any other program using the GPU (the scripts warn
  when there is one).

Settings: `-Kvs` / `KVS` (default `q8 mix q4`), `-Ctxs` / `CTXS` (default `32768 131072`), `-NiahCtx` / `NIAH_CTX`,
`-Inkwell` / `INKWELL` (default `target/release/inkwell`), `-Out` / `OUT`. Paths not given come from `inkwell.json`.

The single commands still work on their own:

```powershell
inkwell matrix <model.gguf> mix 32768 <label>          # one JSON line: prompt and generation speed, VRAM, RAM
inkwell ppl --model <ref.gguf> --n 32768 --kv f16 --save ref.bin
inkwell ppl --model <model.gguf> --n 32768 --kv mix --ref ref.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

The corpus is set with `--corpus`, `INKWELL_CORPUS` or `corpus` in `inkwell.json`. Numbers measured on the old
corpus (the Unsloth copy of llama.cpp, with absolute file paths in the text) are not comparable with the ones from
the scripts.
