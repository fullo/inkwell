# v0.7.4 release measurements (CUDA, RTX 5060 Ti 16 GB), 2026-12-12

Inkwell `main` at a03ef48, the first commit with the expert cache managed by the GPU (PR #48): a least-recently-used cache
over the VRAM places of the experts, updated inside the CUDA graph after every router. Release build
(`cargo build --release`, md5 `9bc73692fbf7a1ff629781ab6104dc4c`). Every run has an `env.json` next to it.

- llama.cpp official **b13171** (commit 88405c1, `llama-b13171-bin-win-cuda-13.5-x64.zip`, sha256 a3dda258…) and
  Unsloth's build **b13146-mix-b2e591c** (commit 963971f, CUDA 13.3, sha256 81d397ec…), the newest of each on 2026-12-12.
- Models: `unsloth/Inkling-2-Mini-GGUF` at 8078d14 (UD-IQ3_XXS sha256 fd9cceda…, UD-IQ2_XXS 2f953a44…, UD-Q8_K_XL 2da51788…);
  precise NVFP4 GGUF sha256 aab292a2… made from `thinkingmachines/Inkling-2-Mini` (main 5703cc2: only its README changed
  since 0.7, the safetensors are the same, 65e60f51…).
- Speed numbers are tokens/s, prompt reading / generation. Medians of 3 alternated runs unless written otherwise.
- Scripts: `scripts/rel.sh` (stages `versions scan A B C256q8 ppl niah niah7b`, run first), `scripts/rel_p2.sh`
  (the second, reduced group), `scripts/linux.sh` (Windows against Linux).

What was **not** measured again and why: the expert cache only acts when some experts are in system memory
(`src/gpu.rs`, `lru_want`). With every expert on the card the CUDA code path is the one of 0.7.2/0.7.3, so the fast
file below 256K with 8-bit memory, the ultra-fast file, the KV cost at 49K, `--ctx auto` and the prompt chunk size keep
their 0.7 measurements. The same-bit table was still measured again once per Inkwell cell, so that it has numbers of one day.

## Precise file, 32K tokens of source code

Precise NVFP4 file, 8-bit memory, 32,768 tokens of the llama.cpp sources (`raw/scan`, `raw/A`).

`-ncmoe` scan first, one run each (`raw/scan`): the best value is now 1 for both builds (0.7 used 2).

| | Inkwell | Unsloth b13146 `-ncmoe 1` | official b13171 `-ncmoe 1` |
|---|---|---|---|
| prompt / generation | 1,268 / **59.8** | **1,407** / 53.7 | 1,146 / 50.9 |
| 0.7 (README) | 1,269 / 45.1 | 1,225 / 47.8 (`-ncmoe 2`, b13075) | 986 / 46.9 (`-ncmoe 2`, v1.1.1) |

Inkwell: 2.09 GiB of weights in system memory (392 experts, 1.64 GiB, plus the token-embedding table, 0.24 GiB).
Against Unsloth's build Inkwell reads 10% slower and generates 11% faster; against the official build it reads 11% and
generates 17% faster. Generation went from 45.1 to 59.8 (+33%) with the cache.

## Public requests

Precise file, 8-bit memory, context 33,792 (`raw/B`).

Medians of the per-round means, 3 rounds.

| | Inkwell | Unsloth | official |
|---|---|---|---|
| five requests 2-5K (a, b, d, e, f), mean | 1,340 / **68.8** | **1,375** / 61.1 | 1,328 / 56.8 |
| *I promessi sposi* opening (public-c) | 1,352 / **68.0** | **1,444** / 61.5 | 1,355 / 56.6 |
| 0.7, five requests / public-c | 1,278 / 63.1 · 1,323 / 52.9 | 1,121 / 52.3 · 1,210 / 52.1 | 1,052 / 51.0 · — |

## Fast file at the same bits

UD-IQ3_XXS (`raw/C`).

Inkwell: 3 runs at 256K with 8-bit memory, one run for every other cell (no expert in system memory there).
llama.cpp: 3 alternated runs, `-ngl 999 -fa on`. Before every llama.cpp cell the smallest `-ncmoe` with at least 400 MiB of
VRAM free after loading was found (`raw/C/fit`): 0 everywhere except 256K with q8_0, where both builds fill the card and
the Windows driver moves the rest to shared system memory without an error (official build: about 50 tokens/s reading,
`raw/C/lo_q8_0_262144_1.spill-ncmoe0.log`). There the official build ran with `-ncmoe 8` and Unsloth's with `-ncmoe 2`.

| KV | context | Inkwell | Unsloth | official |
|---|---|---|---|---|
| 8-bit | 32K | 1,885 / 68.0 | 1,393 / 62.2 | 1,136 / 60.2 |
| 8-bit | 128K | 1,336 / 52.5 | 1,060 / 45.6 | 622 / 43.4 |
| 8-bit | 256K | 788 / 37.8 (1.93 GiB of experts in RAM) | 715 / 29.4 (`-ncmoe 2`) | 291 / 19.6 (`-ncmoe 8`) |
| 4-bit | 32K | 1,896 / 71.1 | 1,401 / 62.6 | 1,135 / 59.6 |
| 4-bit | 128K | 1,476 / 60.0 | 1,065 / 44.9 | 622 / 43.2 |
| 4-bit | 256K | 931 / 50.5 | 785 / 32.2 | 382 / 31.0 |
| mixed | 32K / 128K / 256K | 1,891 / 70.3 · 1,473 / 58.7 · 929 / 48.8 | | |

Against the faster build (Unsloth's in every cell) Inkwell reads 1.10-1.39 times as fast and generates 1.09-1.57 times as
fast. The only Inkwell cell with experts in system memory, 256K with 8-bit memory, went from 777 / 31.0 (0.7) to
788 / 37.8 (+22% generation). The official build's 379 tokens/s at 256K with 4-bit memory in 0.7 is confirmed (382): it
was not an overflow into shared memory (it loads with 498 MiB free and reads 670 tokens/s at 110K).

## Precise mode at 32K and 128K

`inkwell matrix`, 3 runs (`raw/modes`).

| KV | 32K | 128K | in system memory 32K / 128K |
|---|---|---|---|
| 8-bit | 1,268 / 60.3 | 724 / 42.6 | 2.09 / 3.69 GiB |
| mixed | 1,310 / 62.2 | 913 / 49.3 | 1.97 / 2.81 GiB |

0.7 (README): 8-bit 1,269 / 45.1 and 725 / 28.3; mixed 1,310 / 46.6. Generation at 128K with 8-bit memory: +51%.
VRAM 15.4 GiB in every precise run.

## Quality

`raw/ppl`, `raw/niah`, `raw/niah7b`, `raw/niah_llama`.

Perplexity on 32,768 tokens of the llama.cpp sources, against UD-Q8_K_XL with 16-bit memory: share of the same top-1
token and mean ΔNLL.

| file | 16-bit | 8-bit | mixed | 4-bit |
|---|---|---|---|---|
| precise NVFP4 | 97.25% +0.0019 | 97.25% +0.0008 | 97.20% +0.0012 | 96.97% +0.0018 |
| fast UD-IQ3_XXS | 95.92% +0.0061 | 95.97% +0.0061 | 95.92% +0.0062 | 95.90% +0.0065 |
| ultra-fast UD-IQ2_XXS | 92.21% +0.0263 | 92.28% +0.0257 | 92.26% +0.0261 | 92.07% +0.0274 |

- Noise: precise 8-bit repeated twice more: 97.32% +0.0013 and 97.26% +0.0016 (with the run above: 97.25-97.32%,
  +0.0008 to +0.0016). After 600 generated tokens (the cache has moved experts): 8-bit 97.27% +0.0014, mixed 97.32% +0.0016.
- `INKWELL_NO_SPLITK=1`, precise, 16-bit, two runs: 97.32% +0.00125 both, the same digits as 0.6 and 0.7.
- Needle in a haystack, fast file (21 tests, 600-token answer limit): Inkwell **20 of 21** (8-bit 9 of 9 from 32K to 128K;
  4-bit 11 of 12, the miss at 32K with the needle at 10%: the answer had no number). Repeated 5 times at 32K: 8-bit 15 of 15,
  4-bit 13 of 15 (28 of 30, as 0.7).
- Same tests on llama.cpp official b13171: **19 of 21**. Missed: 32K 8-bit needle at 10%, and 256K 4-bit needle at 90%;
  both times the reasoning ran out of the 600 tokens before the answer (the second one had already found the number).
  0.7 measured v1.1.1 at 21 of 21.

## Long contexts

`raw/maxctx`, `raw/maxctx_llama`, `raw/s393k`.

Start with a large context and a short prompt (generation tokens/s):

| | 327,680 | 393,216 |
|---|---|---|
| Inkwell 4-bit | 75.0 (0.39 GiB of experts in RAM) | 72.3 (1.02 GiB) |
| Inkwell 8-bit | 58.9 (2.98 GiB) | 51.0 (4.05 GiB) |
| llama.cpp official 4-bit | 67.9 | 68.8 |
| llama.cpp official 8-bit | 7.6 (overflows into shared memory) | not started |

0.7: Inkwell 73.1 / 58.0 (4-bit), 36.6 / 31.7 (8-bit); llama.cpp v1.1.1 61.1 / 60.2 and 10.1. llama.cpp 8-bit at 262,144: 68.2.

393,216 tokens full, 4-bit memory, 3 runs: **767 / 41.4** (1.29 GiB in system memory; 0.7: 758 / 36.9).

## Resume after a restart

A 130,676-token conversation, one run (`raw/resume`, `raw/resume_llama`).

| | Inkwell 8-bit | Inkwell 4-bit | llama.cpp official q8_0 | q4_0 |
|---|---|---|---|---|
| first request | 124.3 s | 99.0 s | 212.7 s | 212.5 s |
| state on disk | 3.04 GB | 2.73 GB | 2.66 GB | 1.42 GB |
| server start | 7.2 s | 7.2 s | 9.2 s | 9.1 s |
| answer after the restart | 2.9 s | 2.9 s | restore 2.1 s + 2.2 s | 1.6 s + 2.1 s |
| **from start to answer** | **10.1 s** | **10.1 s** | **13.4 s** (save 6.8 s before) | **12.9 s** (save 3.9 s) |
| without the saved state | | | 221.8 s | 220.6 s |

0.7: Inkwell 9.2 s (start 6.3 s); llama.cpp v1.1.1 13.0 / 12.6 s, 229 s. The Inkwell start is 0.9 s longer: cause not measured.

## Public book

*I promessi sposi*, 99,206 tokens, one request, precise mode, context 131,072, two runs (`raw/publong`).

With the expert copy (default): **845 / 49.7**; with `INKWELL_NO_STAGE_EXPERTS=1`: 414 / 50.2.
0.7: 771 / 33.4 and 420 / 33.6.

## Console cost

Precise mode, 929-token prompt, 256 generated tokens, 3 runs (`raw/console`).

Closed 74.1, open cumulative 73.1 (−1.3%), open token by token 70.8 (−4.5%), closed again 74.3.
(0.7 measured 75.9 / 74.8 / 72.5 in fast mode, which the cache does not change.)

## Windows against Linux

WSL2 on the same PC (`raw/linux`).

Ubuntu 24.04 in WSL2 (kernel 6.18, driver 621.47), the same commit built there (sha256 260df619…), NVRTC 13.5.79 from the
PyPI wheel. `inkwell matrix`, 32K, 8-bit memory, 3 alternated runs, models copied into the WSL disk (`models.sha256`).

| | Windows | Linux |
|---|---|---|
| precise NVFP4 | 1,252 / 60.1 | 1,176 / 59.3 |
| fast UD-IQ3_XXS | 1,888 / 68.0 | 1,817 / 66.8 |

Same VRAM and the same experts in system memory; Linux reads 4-6% and generates 1-2% slower. On Linux the kernels are
compiled again at every start (53 s, under 1 s on Windows): cause not looked into.
The first attempt (`raw/linux/first-try`) ran without the models in WSL; only its Windows runs exist.
