# Inkwell benchmarks

*[Leggi in italiano](benchmark.it.md) · [back to the README](../README.md) · [configure Inkwell for your hardware](https://fullo.github.io/inkwell/configure.html)*

This page has every measured number of **Inkwell 0.8**, how each one was measured, and how the speed changed from one
version to the next.

**CUDA.** The machine: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47),
Windows 11, with 0.35-0.68 GiB of VRAM held by the desktop and no other engine running. Most numbers were measured
on 2026-12-12 with the code of 0.7.4 (`main` at a03ef48): the CUDA kernels of 0.8 are the same. On 2026-12-13 0.8 was
measured again: it reads and generates within 1% of those numbers from 32K to 256K tokens, and in the public requests
it was as fast as the 0.7.4 binary run the same afternoon ([section 4 of the 0.8 data](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).
A few numbers come from 0.7.0, in cases where every expert stays on the card: there 0.7.0 runs the same CUDA code as
0.8, and the line says so. One part of 0.8 did change: the files of the disk cache carry checksums, so
[the resume after a restart](#resume-after-a-restart) gives 0.7.4 and 0.8 separately. Raw data, commands and the
state of the GPU: [measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md) and
[measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md).

**llama.cpp.** The two newest public builds on 2026-12-12, measured the same day on the same PC: the official build
b13171 (commit 88405c1) and Unsloth's build b13146 (b13146-mix-b2e591c). Following the project rule, llama.cpp is
measured again only when its build changes.

**Mac.** Inkwell 0.8 on a MacBook Pro M5 Pro with 24 GB: [the Mac section](#on-a-mac).

Every file, text and command needed to repeat the measurements is listed in [Reproducing](#reproducing). The numbers
of earlier versions are in [Earlier versions](#earlier-versions).

## How to read this page

- **tokens/s** is words per second, roughly: a token is about three quarters of an English word.
- **Prompt** (prefill) is how fast Inkwell reads what you send: the conversation, a document, a book.
- **Generation** (decode) is how fast it writes the answer.
- **Context** is how much text is already in the model's memory when the measure is taken. Reading and writing slow
  down as the context grows, because every new token looks back at all of it.
- **KV** is how that memory is stored: `f16` (16 bits, the reference), `q8` (8 bits), `q4` (4 bits) or `mix`
  (the latest 8,192 tokens at 8 bits, older ones at 4 bits, the default).
- **VRAM** is the graphics memory used; **in system memory** is the part of the model that did not fit on the card
  and stays in the PC's memory. On this page it includes the token-embedding table (0.24 GiB), which always stays
  there.
- **Same top-1 token** is how often the model, given the same text, would choose the same next token as the
  reference. Higher is better.
- **ΔNLL** is how much more "surprised" the model is by the real text than the reference, in nats per token. Lower
  is better; +0.001 means about 0.1% more perplexity (e^0.001 ≈ 1.001).

## Version by version

The same tests, run with each version that has them. A bar is drawn only when the test is the same: the same
command, the same model file, the same text and the same KV bits. Where a version has no such measurement there is no
bar, and nothing is estimated. The charts are drawn by `tools/plot_versions.py`, which names the source of every
number.

![Inkwell on CUDA, version by version](versions_cuda.png)

**CUDA** (RTX 5060 Ti 16 GB, `inkwell matrix` on the llama.cpp v1.1.0 sources, 128 generated tokens). Sources: v0.6.0
[measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md), v0.7.0
[measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md), v0.7.4
[measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md), v0.8.0
[measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed).

- **When part of the model is in system memory, every version is faster.** v0.7.0 reads prompts 1.5-1.9 times as fast
  as v0.6, because it copies the experts kept in RAM to the card in bulk while it reads. v0.7.4 writes 1.2-1.5 times as
  fast as v0.7.0, because the card moves the experts it needs while it writes (the expert cache). 0.8 runs the same
  CUDA kernels as 0.7.4 and measures the same.
- **When everything is on the card** (the fast file with 4-bit memory at 32K), every version from 0.6 on reads at
  1,869-1,896 tokens/s and writes at 70.9-71.5 tokens/s: these versions changed what happens when the model does not
  fit, not this case.
- **0.8.2** (not drawn yet): `matrix` at 32K with 8-bit memory, against 0.8.1 code on the same day, prompt / generation
  in tokens/s: precise 1,315 / 61.5 → 1,311 / 61.0, fast 1,887 / 68.2 → 1,886 / 68.2
  ([data](measurements/2026-12-21_splitk/results.md)). With `INKWELL_LOAN=1` the precise file reads at 1,516 and writes
  at 62.2 ([data](measurements/2026-12-21_prompt-loan-small/results.md)). The precise generation changes with the text
  that is generated, because each text copies a different number of experts from RAM: at 24K 65.1 → 61.2 (131 → 389
  experts copied), at 49K 57.2 → 57.2 (400 → 396); one decode step costs the same (15.34 → 15.32 ms) and prompt
  reading costs 0.3-0.5% ([data](measurements/2026-12-21_release-0.8.2/results.md)).
- **0.9.0** does not change the engine (same weights, kernels and defaults; the generated text is the same,
  [PR 128](https://github.com/fullo/inkwell/pull/128)) and has no speed measurements of its own: for 0.9.0 the numbers
  of 0.8.2 hold and, where stated, those of 0.8.1.
- Not measured: 0.8 with the precise file at 128K. Versions 0.7.1-0.7.3 changed only the Mac engine and were not
  measured on CUDA. Versions before 0.6 were measured on an older copy of the text (with absolute file paths in it),
  so they are not comparable and are not drawn; they are in the [history](history.md#timeline).

![Inkwell on a Mac, version by version](versions_metal.png)

**Mac** (M5 Pro 24 GB, 16-bit KV, `inkwell metal-prefill` with 2,000 tokens and `inkwell metal-gen` with 128 tokens
after a 22-token prompt, median of three runs). Sources: v0.7.2 and v0.7.3
[measurements/2026-12-12_v0.7.3-mac-m5](measurements/2026-12-12_v0.7.3-mac-m5/results.md) (the v0.7.2 binary run
the same morning on the same Mac), v0.8.0 [measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md).

- v0.7.3 reads 1.21 times as fast as v0.7.2 and writes 1.18 times as fast; 0.8 reads 1.45 times as fast as v0.7.3 (the
  fast file; 1.39 times the ultra-fast one), because it runs the prompt on the matrix units of the M5, and writes at the
  same speed.
- Not measured: v0.7.1 ran only on an M1 Pro, and v0.7.4 was not measured on the M5 Pro.

## Method

- **Corpus**: the llama.cpp sources at tag `v1.1.0` (commit `1715275226`), cloned into `bench/corpus/`; see
  [Reproducing](#reproducing).
- **Speed**: `inkwell matrix <model> <kv> <context>`: read <context> tokens of the corpus, then generate 128 tokens
  greedily. In the precise rows 3 runs, median; in the fast rows where every expert stays on the card one run per
  cell (the 3-run medians of 0.7.0 are within 0.7% of them).
- **Quality**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: the first 32,768 tokens of the corpus are fed to the
  model (teacher forcing), and at every position its prediction is compared with the one UD-Q8_K_XL made with f16
  KV. One run per row; the noise band below says how far one run can move.
- **Requests like real use**: five public requests of 2-5K tokens and an opening of *I promessi sposi* (Project
  Gutenberg), sent to each server's chat API with temperature 0 and 512 answer tokens, precise file, 8-bit memory,
  context 33,792 tokens, three rounds with the engines alternated; timings from the server's answer.
- **llama.cpp**: llama-server (`-ngl 999 -fa on -np 1`, everything else at its default), the same files, corpus and
  client scripts, no prompt cache, 128 generated tokens on the corpus, 3 alternated runs, timings from the server.
  Before every cell the smallest `-ncmoe` that leaves 400 MiB of VRAM free after loading was found: without it, at
  256K with `q8_0` both builds fill the card and the Windows driver moves the rest to shared system memory without
  an error (the official build then read at about 50 tokens/s).
  `llama-bench` is not used for prompt speed: at 128K tokens with 8-bit memory it gave 807 tokens/s where
  llama-server read 1,051 (Unsloth build b12858, 2026-12-04).

## The modes

| mode | file | size | for |
|---|---|---|---|
| precise | `Inkling-2-Mini-official-NVFP4.gguf` (built from the official weights) | 15.6 GB | normal conversations, up to 65,536 tokens by default |
| precise (fallback) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | used when the file above is missing (not measured) |
| fast | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | long conversations on a 16 GB card |
| ultra-fast | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | meant for 12 GB cards (not tested on one), or when nothing else fits |

The files are those of Unsloth revision 8078d14; `inkwell verify` found the same SHA-256 in the 0.8 measurements
([section 0](measurements/2026-12-13_v0.8-cuda/results.md#0-model-files-rawverify)). Checksums and download commands:
[models.md](measurements/2026-12-09_v0.7-release/models.md).

## Speed

Tokens/s, prompt / generation ([fast file](measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits),
[precise mode](measurements/2026-12-12_v0.7.4-release/results.md#precise-mode-at-32k-and-128k),
[393,216 tokens](measurements/2026-12-12_v0.7.4-release/results.md#long-contexts); the rows with experts in system
memory: [0.8.1](measurements/2026-12-21_v0.8.1-readme/results.md#matrix)). VRAM and system memory are the values the engine reported in each run
(`raw/C`, `raw/modes`).

| weights | KV | context | prompt | generation | VRAM | in system memory |
|---|---|---|---|---|---|---|
| official NVFP4 | mix | 32K | 1,327 | 62.3 | 15.4 GiB | 1.97 GiB |
| official NVFP4 | q8 | 32K | 1,316 | 59.8 | 15.4 GiB | 2.09 GiB |
| official NVFP4 | mix | 128K | 1,019 | 49.3 | 15.4 GiB | 2.81 GiB |
| official NVFP4 | q8 | 128K | 914 | 42.4 | 15.4 GiB | 3.69 GiB |
| UD-IQ3_XXS | q8 | 32K | 1,885 | 68.0 | 14.6 GiB | 0.24 GiB |
| UD-IQ3_XXS | mix | 32K | 1,891 | 70.3 | 14.5 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 32K | 1,896 | 71.1 | 14.4 GiB | 0.24 GiB |
| UD-IQ3_XXS | q8 | 128K | 1,336 | 52.5 | 15.4 GiB | 0.24 GiB |
| UD-IQ3_XXS | mix | 128K | 1,473 | 58.7 | 15.3 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 128K | 1,476 | 60.0 | 15.2 GiB | 0.24 GiB |
| UD-IQ3_XXS | q8 | 256K | 891 | 37.8 | 15.4 GiB | 2.17 GiB (1.93 GiB of experts) |
| UD-IQ3_XXS | mix | 256K | 929 | 48.8 | 15.2 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 256K | 931 | 50.5 | 15.0 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 393,216 | 774 | 41.4 | | 1.29 GiB |
| UD-IQ2_XXS | mix | 32K | 1,580 | 72.5 | 11.1 GiB | 0.23 GiB |
| UD-IQ2_XXS | q8 | 32K | 1,575 | 69.9 | 11.2 GiB | 0.23 GiB |
| UD-IQ2_XXS | mix | 128K | 1,277 | 60.1 | 12.5 GiB | 0.23 GiB |
| UD-IQ2_XXS | q8 | 128K | 1,251 | 53.6 | 13.4 GiB | 0.23 GiB |

- Precise rows, the 256K row with 8-bit memory and the 393,216 row: **0.8.1** (2026-12-20/21), median of 3 runs,
  where experts are in system memory, the expert cache works and the elastic places of 0.8.1 hold some of them in the
  KV not yet used. Here the prompt fills the context, so the places leave while it is read: they add 1-4% to prompt
  reading at 32K and 12-26% at 128K and 256K, and do not change generation. Other fast rows: 0.8 (code of 0.7.4), one run. UD-IQ2_XXS rows: measured with 0.7.0
  ([measurement 4](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs)), where
  every expert stays on the card and 0.7.0 runs the same CUDA code as 0.8.
- **The precise file does not fit in 16 GB.** Inkwell keeps the least used experts in system memory, copies them to
  the card in bulk while it reads a prompt, and while it writes the card swaps a needed expert with the one used
  least recently ([how](../README.md#which-experts-go-to-system-memory)).
- The precise 32K row with 8-bit memory reads 1,316 and writes 59.8 here, and 1,317 / 59.9 in the comparison table
  below: the two are different runs of the same night (`raw/modes` and `raw/A`).
- Since v0.6 the prompt chunk (512, 1,024 or 2,048 tokens) is the largest that fits in the free VRAM at startup
  (`INKWELL_PT` forces it), so the VRAM column is close to 16 GiB.
- **Windows and Linux.** On the same PC, Ubuntu 24.04 in WSL2 with the same commit, `inkwell matrix` at 32K with
  8-bit memory: precise 1,252 / 60.1 on Windows and 1,176 / 59.3 on Linux, fast 1,888 / 68.0 and 1,817 / 66.8. Linux
  reads 4-6% and writes 1-2% slower, and compiles the kernels again at every start (53 s, under 1 s on Windows)
  ([data](measurements/2026-12-12_v0.7.4-release/results.md#windows-against-linux)).

## Requests like real use

Precise file, 8-bit memory, context 33,792 tokens, 512 answer tokens, temperature 0, no prompt cache, three rounds.
Five public requests written before any engine was started (a review of a Python script, a C function from a
specification, a translation from Italian to English, reasoning on a CSV table, several turns with tools;
[the requests](measurements/2026-12-09_v0.7-release/K/requests/)), and an opening of chapter I of *I promessi sposi*.
Prompt / generation in tokens/s (Inkwell 0.8.1: [data](measurements/2026-12-21_v0.8.1-readme/results.md#requests); llama.cpp, 2026-12-12:
[data](measurements/2026-12-12_v0.7.4-release/results.md#public-requests)).

| | Inkwell 0.8.1 | llama.cpp Unsloth b13146, `-ncmoe 1` | llama.cpp official b13171, `-ncmoe 1` |
|---|---|---|---|
| mean of the five public requests (1.9K-4.8K tokens) | **1,394** / **69.9** | 1,375 / 61.1 | 1,328 / 56.8 |
| opening of *I promessi sposi* (4,348 tokens) | 1,392 / **69.1** | **1,444** / 61.5 | 1,355 / 56.6 |

- On the five requests Inkwell writes 14% faster than Unsloth's build and reads 1% faster; on the opening of the novel
  it writes 12% faster and reads 4% slower. With 0.8 (2026-12-12) Inkwell read 1,340 / 68.8 and 1,352 / 68.0.
- **Every answer reached the 512-token limit. Only speed was measured, not the quality of the answers.**
- With 0.8, on 2026-12-13, the same requests gave 1,285 / 66.6 and 1,307 / 65.7: 3-4% below its numbers of
  2026-12-12. The 0.7.4 binary, run on the same afternoon and alternated with 0.8, was just as slow (1,227 / 65.1 against 0.8's
  1,270 / 66.6, two rounds each), so the gap comes from the state of the PC that day
  ([data](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).
- With the whole first part of the novel (Introduction and chapters I-IX, 99,206 tokens, context 131,072) Inkwell
  read the prompt at 1,046 tokens/s and wrote at 50.7 with 0.8.1 (mean of two runs, [data](measurements/2026-12-21_v0.8.1-readme/results.md#requests)).
  With 0.8 it read at 845 and wrote at 49.7 with the bulk copy, and read at 414 and wrote at 50.2 without it
  (`INKWELL_NO_STAGE_EXPERTS=1`), mean of two runs
  ([data](measurements/2026-12-12_v0.7.4-release/results.md#public-book)). llama.cpp was not measured on this request.

## Quality

Against UD-Q8_K_XL with f16 KV, 32,768 tokens, one run per cell: same top-1 token and ΔNLL in nats per token
([data](measurements/2026-12-12_v0.7.4-release/results.md#quality)).

| weights | mode | f16 KV | q8 | mix | q4 |
|---|---|---|---|---|---|
| official NVFP4 | precise | 97.25% +0.0019 | 97.25% +0.0008 | 97.20% +0.0012 | 96.97% +0.0018 |
| UD-IQ3_XXS | fast | 95.92% +0.0061 | 95.97% +0.0061 | 95.92% +0.0062 | 95.90% +0.0065 |
| UD-IQ2_XXS | ultra-fast | 92.21% +0.0263 | 92.28% +0.0257 | 92.26% +0.0261 | 92.07% +0.0274 |

- **Noise band**: the precise file with 8-bit memory, run three times, gave 97.25-97.32% and +0.0008 to +0.0016. The
  GPU did not add numbers in a fixed order (until 0.8.1, when these runs were made), so differences below about 0.001
  are noise. After 600 generated tokens,
  when the cache has moved experts, the precise file gave 97.27% +0.0014 (8-bit) and 97.32% +0.0016 (mixed).
- **Moving experts does not change the numbers the model computes.** With `INKWELL_NO_SPLITK=1`, which fixes the
  order of the sums, the precise file with 16-bit memory gave 97.32% and +0.00125 in two runs: the same digits as 0.6
  and 0.7.
- **The KV format alone**, at 49,152 tokens against f16 KV with the same weights (UD-IQ3_XXS, measured with 0.7.0,
  where every expert stays on the card and 0.7.0 runs the same CUDA code as 0.8;
  [measurement 2](measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)):
  q8 98.51% same top-1 token and ΔNLL −0.0001, mix 98.35% and −0.0000 (both within noise of zero); q4 97.88% and
  +0.0009 (+0.0008 to +0.0014 in 3 runs).
- The precise file is the closest to the reference (+0.0019 with f16 KV, about a third of UD-IQ3_XXS); UD-IQ2_XXS
  costs 4.3 times UD-IQ3_XXS (0.0263 / 0.0061): about one prediction in 13 differs from the reference.

## Inkwell and llama.cpp, same bits

Same card, same file, Inkwell's `q8` against llama.cpp's `q8_0` and `q4` against `q4_0` (the same format: groups of
32 values with a 16-bit scale). Two llama.cpp builds, because they read prompts at very different speeds. The cause of
the difference was not looked into. Prompt / generation in tokens/s
([data](measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)).

**Fast file (UD-IQ3_XXS).**

| memory | context | Inkwell 0.8 (256K 8 bits: 0.8.1) | llama.cpp Unsloth | llama.cpp official | Inkwell against Unsloth (prompt / generation) |
|---|---|---|---|---|---|
| 8 bits | 32K | 1,885 / 68.0 | 1,393 / 62.2 | 1,136 / 60.2 | 1.35× / 1.09× |
| 8 bits | 128K | 1,336 / 52.5 | 1,060 / 45.6 | 622 / 43.4 | 1.26× / 1.15× |
| 8 bits | 256K | 891 / 37.8 (1.93 GiB of experts in system memory) | 715 / 29.4 (`-ncmoe 2`) | 291 / 19.6 (`-ncmoe 8`) | 1.25× / 1.29× |
| 4 bits | 32K | 1,896 / 71.1 | 1,401 / 62.6 | 1,135 / 59.6 | 1.35× / 1.14× |
| 4 bits | 128K | 1,476 / 60.0 | 1,065 / 44.9 | 622 / 43.2 | 1.39× / 1.34× |
| 4 bits | 256K | 931 / 50.5 | 785 / 32.2 | 382 / 31.0 | 1.19× / 1.57× |

Against the faster build (Unsloth's in every cell) Inkwell reads 1.19-1.39 times as fast and writes 1.09-1.57 times
as fast.

**Precise file (official NVFP4), 8-bit memory, 32K tokens of source code.** Neither engine fits this file in 16 GB.
llama.cpp keeps the experts of N layers on the CPU (`-ncmoe N`; 1 was the fastest in a scan of both builds,
[`raw/scan`](measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code)); Inkwell keeps the
least used experts in system memory (2.09 GiB with the token-embedding table) and moves them as described above.

| engine | setting | prompt | generation |
|---|---|---|---|
| Inkwell 0.8.1 | `--kv q8` | 1,317 | **59.9** |
| llama.cpp Unsloth b13146 | `-ncmoe 1` | **1,407** | 53.7 |
| llama.cpp official b13171 | `-ncmoe 1` | 1,146 | 50.9 |

Against Unsloth's build Inkwell reads 6% slower and writes 12% faster; against the official build it reads 15% and
writes 18% faster (Inkwell 0.8.1, [data](measurements/2026-12-21_v0.8.1-readme/results.md#against-llamacpp); llama.cpp of 2026-12-12; Inkwell 0.8 read
1,268 / 59.8).

**The same tokens as llama.cpp** (0.8, once, [section 2 of the 0.8 data](measurements/2026-12-13_v0.8-cuda/results.md#2-comparison-with-llamacpp-once-84-rawllamacmp)).
Three prompts of about 480 tokens (code, Italian prose, English prose), the fast and the precise file, f16 KV,
temperature 0. Both engines turn every prompt into the same tokens. Reading llama.cpp's 128 generated tokens,
Inkwell puts the same token first in 124-128 of 128 positions (96.9-100%); the mean difference of the
log-probability of that token is 0.017-0.043. Where the two greedy answers part, both engines put the same two tokens
on top, less than 0.25 apart in log-probability, in opposite order.

## Inkwell and Strata

[Strata](https://github.com/Niko1221/Strata) is another engine that runs Inkling-2-Mini, with a fast mode written for
this card (the RTX 5060 Ti 16 GB). Inkwell 0.8.0 (the release binary) and Strata (server 0.2.35, engine 0.1.83) ran on
2026-12-20 on the same PC, with the desktop programs that use the GPU closed, the same requests and the same quality
reference ([data](measurements/2026-12-20_strata/results.md)). Strata ran its own packs: SQ-20, the official NVFP4
weights laid out for its kernels, and SQ-15, a smaller re-quantization. Strata's drafters and its disk cache were off.
Strata's `fp8` and `k8v8` KV are compared with Inkwell's `q8`; Strata has no 4-bit K, so its `k8v4` (K at 8 bits, V
at 4) is compared with Inkwell's `q4`.

**Official weights, 32K context.** Prompt / generation in tokens/s, median of 2 runs; "short" is 6 requests of 1,946
to 4,752 tokens, "code" is 29,990 tokens of source code. Quality against UD-Q8_K_XL on the same 4,096 positions of the
llama.cpp corpus.

| engine, KV | short | code | same top-1 token | ΔNLL |
|---|---|---|---|---|
| Inkwell, `q8` | 1,368 / **69.0** | 1,380 / **60.5** | **97.83%** | **+0.0013** |
| Strata SQ-20, `fp8` | **2,092** / 66.9 | **1,626** / 59.3 | 95.53% | +0.0051 |
| Inkwell, `q4` | 1,425 / **69.7** | 1,415 / **63.9** | **97.36%** | **+0.0006** |
| Strata SQ-20, `k8v4` | **2,037** / 64.7 | **1,622** / 57.8 | 94.04% | +0.0135 |
| Strata SQ-15, `fp8` | 1,441 / 34.8 | 1,236 / 33.0 | 96.07% | +0.0055 |

- Strata reads prompts 1.2-1.5 times as fast; Inkwell writes 2-11% faster and stays closer to the reference, more so
  at 4 bits.
- **The same UD-Q4_K_XL file:** Inkwell 728 / 60.6 on the short requests and 701 / 53.2 on the code; Strata 518 / 40.4
  and 448 / 16.2.
- **Long context (131,072), 8 bits:** *I promessi sposi* (99,206 tokens) Inkwell 819 / 48.2, Strata 381 / 36.6;
  120,000 tokens of code Inkwell 553 / 43.6, Strata 325 / 32.4. At 4 bits Inkwell 1,090 / 58.3 and 1,067 / 53.7,
  Strata (`k8v4`) 375 / 38.3 and 321 / 34.8.
- **A large context on a short request** (2,115 tokens): started with 262,144 tokens instead of 32K, Strata (`fp8`)
  goes from 2,010 / 70.1 to 1,440 / 68.4, because its memory grows with the conversation; Inkwell's precise mode
  (`q8`) places its experts for the whole context at the start and goes from 1,243 / 69.4 to 485 / 57.9.
- On this PC Strata never gets its full fast mode (COMPACT asks for 15,534 MiB free, Windows leaves 15,158): it runs
  COMPACT_HYBRID, with every expert still on the card and part of the KV in the PC's memory. With the KV kept on the
  card it starts with at most 10,240 tokens.

What Strata does differently, and what Inkwell could take from it, is in
[the history](history.md#what-we-learned-from-strata).

## Long context

### Resume after a restart

A 130,676-token conversation and a question, then the server is stopped and started again and the same
conversation comes with a second question (fast file;
[data](measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart); llama.cpp: official build only).
Measured with 0.7.4, before the disk cache had checksums:

| | Inkwell 0.7.4, 8-bit | Inkwell 0.7.4, 4-bit | llama.cpp, `q8_0` | llama.cpp, `q4_0` |
|---|---|---|---|---|
| first request | 124.3 s | 99.0 s | 212.7 s | 212.5 s |
| state saved to disk | automatic, 3.04 GB | automatic, 2.73 GB | by hand (`/slots/0?action=save`): 2.66 GB, 6.8 s | by hand: 1.42 GB, 3.9 s |
| server start | 7.2 s | 7.2 s | 9.2 s | 9.1 s |
| answer after the restart | 2.9 s | 2.9 s | restore 2.1 s + 2.2 s | restore 1.6 s + 2.1 s |
| **from start to answer** | **10.1 s** | **10.1 s** | **13.4 s**, with the slot restored by hand | **12.9 s**, with the slot restored by hand |
| without the manual save and restore | the same | the same | 221.8 s (reads everything again) | 220.6 s |

**With 0.8** the files of the cache carry XXH64 checksums, checked while the file is read; the checksum runs at
6.2 GB/s on this PC, about 0.5 s for the 3.04 GB file. The resume was measured on 2026-12-13, on an afternoon when
the PC read the 10.61 GiB of weights from disk in 42 s (between 4.3 and 29 s on 2026-12-12), for both versions. Run
alternately that afternoon, two runs each, with 8-bit memory: 0.8 answered from the cache 15.2 s after the server was
up and 0.7.4 12.4 s; from start to answer 70.3-71.7 s against 71.6-73.8 s. These runs do not separate the checksums
from the reading of the file, and a clean resume of 0.8 was not measured
([data](measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).

### Needle in a haystack

A 5-digit code hidden at 10%, 50% and 90% of the corpus and asked for at the end (`reasoning_effort: low`, 600 answer
tokens), the same texts for both engines, fast file
([data](measurements/2026-12-12_v0.7.4-release/results.md#quality)).

- Inkwell **20 of 21**: 8-bit memory 9 of 9 from 32K to 128K; 4-bit memory 11 of 12 from 32K to 256K, the miss at 32K
  with the needle at 10% (the answer had no number).
- llama.cpp official b13171 **19 of 21**: it missed the 32K test with 8-bit memory and the needle at 10%, and the 256K
  test with 4-bit memory and the needle at 90%. Both times the reasoning used up the 600 tokens before the answer.
- The 32K tests repeated 5 times each with Inkwell: 8-bit memory 15 of 15, 4-bit memory 13 of 15 (28 of 30). Every
  miss used up the 600-token limit while still reasoning.

### Largest context with every layer on the GPU

A short request after the start, generation in tokens/s (Inkwell 0.8.1: [data](measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts);
llama.cpp: [data](measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)):

| | 327,680 tokens | 393,216 tokens |
|---|---|---|
| Inkwell 0.8.1, 4-bit | 74.3 (0.39 GiB of experts in system memory) | 79.0 (1.02 GiB) |
| Inkwell 0.8.1, 8-bit | 78.8 (2.98 GiB) | 78.7 (4.05 GiB) |
| llama.cpp official, 4-bit | 67.9 | 68.8 |
| llama.cpp official, 8-bit | 7.6 (part of it in shared system memory) | not tried |

With a short prompt every expert in system memory has an elastic place in the KV not yet used, so 0.8.1 writes as fast
as with every weight on the card (0.8: 75.0 / 72.3 at 4 bits, 58.9 / 51.0 at 8 bits). With the 393,216-token context
full and 4-bit memory, Inkwell reads at 774 tokens/s and writes at 41.4 (3 runs, 0.8.1; the places have left).
llama.cpp was not measured with these contexts full. With 8-bit memory at 262,144 tokens the official llama.cpp build
started and generated at 68.2 tokens/s.

## Checks

- **GPU against the CPU reference, with limits** (0.8, [section 1 of the 0.8 data](measurements/2026-12-13_v0.8-cuda/results.md#1-gpu-check--pcheck-thresholds-84-rawcheck-rawcheck_limits)).
  `gpu-check` (writing, 114 steps) and `pcheck` (prompt reading, 33 steps) compare the GPU with the plain CPU
  implementation of the model on an 82-token prompt, for the three files and three KV formats. Since 0.8 they end with
  PASS or FAIL against limits: largest KL 0.35, mean KL 0.03, at least 85% of the steps with the same top token. The
  worst run without a fault had a largest KL of 0.173 and 30 of 33 steps in agreement; all 13 runs without a fault
  passed. Two faults put in on purpose (`rmsnorm` and `pos_add` skipped) gave FAIL. Two others (`moe_combine`,
  `attn_decode`) did not change the result, so the skip did not remove those kernels; the limits were not tested on
  them.
- **Memory bandwidth** ([measurement 9](measurements/2026-12-05_v0.6/9-checks/results.md), with v0.6.0 and not repeated):
  the card reads its memory at 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`; the specification says 448 GB/s).
- **Cost of an open console** (0.8.1, precise mode, 929-token prompt, 256 generated tokens, 3 runs,
  [data](measurements/2026-12-21_v0.8.1-readme/results.md#console-cost)): console closed 75.0 tokens/s, open in
  cumulative mode 73.9 (−1.5%), open token by token with no pause 71.5 (−4.7%).
- **API key** (0.8, [section 3 of the 0.8 data](measurements/2026-12-13_v0.8-cuda/results.md#3-api-key-pi-and-inkpen-rawauth)):
  401 without the key or with a wrong one, 403 with a foreign `Origin`, a server on `0.0.0.0` without a key refuses to
  start; pi with Inkpen answered a task through the key.

## On a Mac

Inkwell 0.8 on a MacBook Pro M5 Pro with 24 GB (20-core GPU, macOS 27.2.1, `main` 6546f23). Every number, the
comparison with llama.cpp on the same Mac and the commands are in the [macOS section of the README](../README.md#macos-apple-silicon);
the raw data in [measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md).

| what | fast `UD-IQ3_XXS` | ultra-fast `UD-IQ2_XXS` |
|---|---|---|
| prompt reading, 2,000 tokens | 573.9 tokens/s | 555.0 tokens/s |
| writing, 128 tokens after a short prompt, median of three runs | 52.3 tokens/s | 56.4 tokens/s |
| context with `--ctx auto` / `--ctx-ultra-fast auto` | 262,144 tokens | 262,144 tokens |

The precise file was not measured on a Mac (issue #63).

## Qwen4 and Mistral 5 Nano (0.10.0)

0.10.0 adds two engines next to Inkling's. Their numbers are in the
[README section](../README.md#other-models-qwen4-and-mistral-5-nano), with a link to the raw data of each. In short,
measured on 27-29 December 2026:

| | Qwen4-35B-A3B, PC (CUDA, `UD-IQ4_XS`) | Qwen4-35B-A3B, Mac M5 Pro (Metal, `UD-IQ3_XXS`) | Mistral 5 Nano, PC (CUDA, `MXFP4`) |
|---|---|---|---|
| GPU against the CPU reference, mean KLD | 0.000079 | 0.000558 | 0.00012 (token by token) |
| writing, 128 tokens after a short prompt | 65.7-66.2 tokens/s | 62.6 tokens/s | 15.9 tokens/s |
| prompt reading | 441.5 tokens/s (2,300 tokens) | 402.4 tokens/s (2,300 tokens) | 57.1 tokens/s (3,138 tokens) |

Sources: [qwen4-fused](measurements/2026-12-28_qwen4-fused/README.md),
[qwen4-prefill](measurements/2026-12-28_qwen4-prefill/README.md),
[qwen4-cuda](measurements/2026-12-28_qwen4-cuda/README.md),
[qwen4-metal](measurements/2026-12-27_qwen4-metal/README.md),
[qwen4-metal-decode](measurements/2026-12-28_qwen4-metal-decode/README.md),
[qwen4-metal-prefill](measurements/2026-12-28_qwen4-metal-prefill/README.md),
[nano-gpu](measurements/2026-12-28_nano-gpu/README.md). They were not compared with llama.cpp on the same machine:
for now the reference is the numbers other engines publish.

## Earlier versions

A short table for each earlier version, with the main numbers only. The raw data, the commands and the full tables
are in the folders linked; what changed in each version is in the [changelog](../CHANGELOG.md), and why in the
[history](history.md). Numbers of different rows are comparable only when the test is the same (see
[Version by version](#version-by-version)). Prompt / generation in tokens/s, RTX 5060 Ti 16 GB.

**v0.7.0** (2026-12-09, [measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md),
llama.cpp in [llamacpp/](measurements/2026-12-09_v0.7-release/llamacpp/results.md); the benchmark page of that
version: [benchmark.md at v0.7.0](https://github.com/fullo/inkwell/blob/v0.7.0/docs/benchmark.md))

| test | v0.7.0 | llama.cpp Unsloth b13075 |
|---|---|---|
| precise NVFP4, 8-bit memory, 32K | 1,269 / 45.1 | 1,225 / 47.8 (`-ncmoe 2`) |
| precise NVFP4, 8-bit memory, 128K | 725 / 28.3 | not measured |
| fast UD-IQ3_XXS, 8-bit memory, 32K / 128K | 1,888 / 68.1 · 1,335 / 52.5 | 1,344 / 59.9 · 1,036 / 43.9 |
| fast, 4-bit memory, 256K | 937 / 50.5 | 800 / 31.3 |
| fast, 8-bit memory, 256K | 777 / 31.0 (1.93 GiB of experts in system memory) | not measured |
| five public requests, precise, mean | 1,278 / 63.1 | 1,121 / 52.3 |
| resume of a 128K conversation, from start to answer | 9.2 s | 13.0 s with the slot by hand (official v1.1.1) |
| needle in a haystack, 21 tests | 19 of 21 | 21 of 21 (official v1.1.1) |
| quality, precise, f16 KV | 97.34% same top-1 token, +0.0015 | |

**v0.6.0** (2026-12-05, [measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md); the benchmark page
of that version: [benchmark.md at v0.6.0](https://github.com/fullo/inkwell/blob/v0.6.0/docs/benchmark.md))

| test | v0.6.0 | llama.cpp Unsloth b12858 |
|---|---|---|
| fast UD-IQ3_XXS, 8-bit memory, 32K / 128K | 1,861 / 68.5 · 1,321 / 52.7 | 1,389 / 57.6 · 1,068 / 42.6 |
| fast, 4-bit memory, 32K / 128K | 1,869 / 71.5 · 1,461 / 60.3 | 1,428 / 58.4 · 1,075 / 43.0 |
| fast, 4-bit / 8-bit memory, 256K | 923 / 50.5 · 409 / 29.9 (1.82 GiB of experts in system memory) | |
| precise NVFP4, 8-bit memory, 32K / 128K | 811 / 44.8 · 485 / 28.0 | 1,336 / 49.2 (`-ncmoe 2`) at 32K |

**v0.2-v0.5** (2026-12-02 to 2026-12-04). These measurements used an older copy of the text, with absolute file paths
in it, so they are not comparable with the rows above. Fast file, 4-bit memory, `inkwell matrix`, sources in
`tools/plot_history.py`:

| version | 32K | 128K | 256K |
|---|---|---|---|
| v0.2-v0.3 | 471 / 56.2 | 388 / 38.5 | 310 / 26.9 |
| v0.4 | 906 / 56.1 | 639 / 38.6 | 462 / 27.1 |
| v0.5 | 1,094 / 63.0 | 941 / 52.1 | 789 / 42.7 |
| llama.cpp Unsloth b12858 | 1,389 / 57.5 | 1,028 / 40.8 | 693 / 30.7 |

The whole benchmark page of those versions, with the comparison with llama.cpp of v0.4 and the quality on the old
text, is in [the history at v0.8.0](https://github.com/fullo/inkwell/blob/v0.8.0/docs/history.md#appendix-the-benchmark-page-before-v06);
the llama.cpp measurements of 2026-12-04 are in [measurements/2026-12-04_llamacpp](measurements/2026-12-04_llamacpp/).

## Reproducing

Everything on this page can be repeated by anyone with the same kind of card: the model files are public, the texts
are public (the llama.cpp sources, five requests written for 0.7, a novel from Project Gutenberg) and every command is
in the repository. What you need:

1. **The engine.** `cargo build --release` at tag `v0.8.0`.
2. **The model files**, at the exact revisions and with their SHA-256:
   [models.md](measurements/2026-12-09_v0.7-release/models.md). It has the `hf download` commands and the command
   that builds the precise file from the official weights. `inkwell verify <file>` checks a file against these
   checksums.
3. **llama.cpp**, if you want the comparison: the builds and the SHA-256 of their archives are at the top of
   [the 0.7.4 results](measurements/2026-12-12_v0.7.4-release/results.md).
4. **The texts.** `bench/bench.ps1 corpus` (or `bench/bench.sh corpus`) downloads the corpus and checks its commit.
   The requests are in [K/requests](measurements/2026-12-09_v0.7-release/K/requests/) with their SHA-256;
   `public/scripts/prepare_promessi.py` (in [measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/public/results.md))
   downloads *I promessi sposi* and checks its SHA-256.

Which script gives which number:

| numbers | script |
|---|---|
| everything in [measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md) | `scripts/rel.sh <stage>`, stages `scan A B C256q8 C ppl noise niah niah7b niah_llama resume resume_llama maxctx maxctx_llama console s393k modes publong`; `scripts/rel_p2.sh` (the reduced second group); `scripts/linux.sh` (Windows against Linux) |
| 0.8 speed against 0.7.4 | `scripts/speed.sh`, `scripts/b_ab.sh` and `scripts/resume_ab.sh` in [measurements/2026-12-13_v0.8-cuda](measurements/2026-12-13_v0.8-cuda/results.md) |
| gpu-check / pcheck limits, faults | `scripts/check.sh`, `check_limits.sh`, `check_fault.sh` (same folder) |
| the same tokens as llama.cpp | `scripts/llamacmp.sh`, `llama_side.py`, `compare.py` (same folder) |
| the API key, pi and Inkpen | `scripts/auth.sh`, `auth_pi.sh` (same folder) |
| Inkwell and Strata | `scripts/run_d.sh` (requests and quality), `run_e.sh` (128K), `run_f.sh` (largest context), `make_ref.py` (the quality reference for Strata) in [measurements/2026-12-20_strata](measurements/2026-12-20_strata/results.md) |
| the Mac | `run.sh` in [measurements/2026-12-13_v0.8-mac-m5/readme](measurements/2026-12-13_v0.8-mac-m5/readme/results.md) |
| the version charts | `python -I tools/plot_versions.py docs` |

`bench/bench.sh` (Linux, macOS, Git Bash) and `bench\bench.ps1` (Windows PowerShell) run the engine measurements the
same way on any machine and write the results to `bench/results/<date>_<commit>/`:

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
  numbers in a fixed order up to 0.8.1, so ΔNLL moves by about ±0.0005 between identical runs; two builds whose ΔNLL
  differ by less than the band are equal. `INKWELL_NO_SPLITK=1` fixes the order and makes ppl repeat digit for digit.
  Since 0.8.2 the split sums are added in a fixed order with the default settings too: two runs of `gpu-check`,
  `pcheck` and a greedy conversation give the same bytes ([data](measurements/2026-12-21_splitk/results.md); `noise`
  and ppl were not run again).
- **The reference is rebuilt, not shipped.** `ref` runs UD-Q8_K_XL with f16 KV over the first 32,768 corpus tokens
  and saves its predictions in `bench/corpus/ref_q8xl_32k.bin` (256 KB). It needs that 23 GB file once.
- **The environment is recorded.** `env.json` holds the Inkwell commit (and whether the tree had changes), the model,
  the corpus, the GPU name, driver, maximum clocks, temperature and any other program using the GPU (the scripts warn
  when there is one).
- **One heavy program at a time.** Close games and other engines, and check the VRAM held by other programs before
  each run: on the measurement PC a game left open held 6.6 GB.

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
