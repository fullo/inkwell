# v0.8.1: the README rows with experts in system memory, measured again (CUDA, RTX 5060 Ti 16 GB), 2026-12-21

Inkwell 0.8.1 (`cargo build --release` of the v0.8.1 source, e82711e; md5 `659af6d3703f7536208952bb61fb3c6c`; `inkwell --version`
prints 0.8.1), with the elastic expert places on (the default). The same files, corpus, requests and commands as
[2026-12-12_v0.7.4-release](../2026-12-12_v0.7.4-release/results.md), whose numbers the README showed until now:
`scripts/readme081.sh` is its `rel.sh` with only the Inkwell stages, the 0.8.1 binary and this folder as output. One
process on the GPU at a time, 759 MiB of VRAM in use before every run (`env.json` next to every run). Run on
2026-12-20 from 23:34 to 00:51 local time.

Only the rows where some experts are in system memory were measured again: with every expert on the card 0.8.1 runs
the same code as 0.8 (the elastic places exist only when experts are in RAM, `src/gpu.rs`, `build_lru`). The llama.cpp
columns are those of 2026-12-12, same PC and same files.

"places" is the number of elastic places at load (`elastic expert places: N` in the log); "in RAM" the experts in
system memory. Prompt / generation in tokens/s; 0.8 = the 2026-12-12 numbers (code of 0.7.4, the same CUDA code as 0.8).

## Matrix

`inkwell matrix`: the prompt fills the context, median of 3 runs.

| file, KV, context | in RAM | places | 0.8 | 0.8.1 |
|---|---|---|---|---|
| precise NVFP4, q8, 32K (`raw/A`) | 392 experts, 2.09 GiB with the embedding table | 103 | 1,268 / 59.8 | 1,317 / 59.9 |
| precise, q8, 32K (`raw/modes`) | 392 | 103 | 1,268 / 60.3 | 1,316 / 59.8 |
| precise, mix, 32K | 362, 1.97 GiB | 50 | 1,310 / 62.2 | 1,327 / 62.3 |
| precise, q8, 128K | 774, 3.69 GiB | 461 | 724 / 42.6 | 914 / 42.4 |
| precise, mix, 128K | 564, 2.81 GiB | 226 | 913 / 49.3 | 1,019 / 49.3 |
| fast UD-IQ3_XXS, q8, 256K (`raw/C`) | 621, 2.17 GiB (1.93 GiB of experts) | 621 | 788 / 37.8 | 891 / 37.8 |
| fast, q4, 393,216 (`raw/s393k`) | 335, 1.29 GiB | 335 | 767 / 41.4 | 774 / 41.4 |

Here the prompt fills the whole context, so every elastic place leaves while it is read: they help the first part of the
prompt and none of the generation, which runs at the end of a full context. Generation is unchanged in every row
(within 0.5 tokens/s); prompt reading gains 1-4% at 32K, 12-26% at 128K and 256K.

## Requests

| test | places | 0.8 | 0.8.1 |
|---|---|---|---|
| five public requests 2-5K, precise q8, context 33,792, median of the per-round means, 3 rounds (`raw/B`) | 103 | 1,340 / 68.8 | 1,394 / 69.9 |
| opening of *I promessi sposi* (public-c), same server | 103 | 1,352 / 68.0 | 1,392 / 69.1 |
| *I promessi sposi*, 99,206 tokens, precise q8, context 131,072, mean of 2 runs (`raw/publong`) | 461 | 845 / 49.7 | 1,046 / 50.7 |

## Large contexts

Start with a large context and a short prompt: generation tokens/s, one run (`raw/maxctx`).

| fast file | 327,680 | 393,216 |
|---|---|---|
| 4-bit, in RAM / places | 124 / 124 (0.39 GiB) | 329 / 329 (1.02 GiB) |
| 4-bit, 0.8 → 0.8.1 | 75.0 → 74.3 | 72.3 → 79.0 |
| 8-bit, in RAM / places | 963 / 963 (2.98 GiB) | 1,308 / 1,308 (4.05 GiB) |
| 8-bit, 0.8 → 0.8.1 | 58.9 → 78.8 | 51.0 → 78.7 |

With a short prompt every expert in RAM has a place, so the model writes as fast as with everything on the card. The
expert cache log of the 8-bit 327,680 run: 0 experts brought from RAM in 64 tokens. One run each, as on 2026-12-12; the
4-bit 327,680 row (124 experts) moved by less than a run-to-run difference.

## Console cost

Precise q8, 929-token prompt, 256 tokens, median of 3 (`raw/console`).

Closed 75.0, open cumulative 73.9 (−1.5%), open token by token 71.5 (−4.7%), closed again 74.8.
0.8: 74.1 / 73.1 (−1.3%) / 70.8 (−4.5%) / 74.3.

## Against llama.cpp

The llama.cpp numbers are those of 2026-12-12.

- Precise file, 32K of source code: Inkwell 1,317 / 59.9, Unsloth b13146 1,407 / 53.7, official b13171 1,146 / 50.9.
  Against Unsloth's build Inkwell reads 6% slower (was 10%) and generates 12% faster; against the official build it reads
  15% faster and generates 18% faster.
- Five public requests: 1,394 / 69.9 against 1,375 / 61.1 (Unsloth) and 1,328 / 56.8 (official): Inkwell now reads 1%
  faster than Unsloth's build and generates 14% faster. Opening of the book: 1,392 / 69.1 against 1,444 / 61.5, 4% slower
  reading, 12% faster generation.
- Fast file at the same bits, against Unsloth's build: prompt 1.19-1.39 times as fast (was 1.10-1.39; the lowest is now
  4-bit at 256K, 931 / 785), generation 1.09-1.57 times. At 256K with 8-bit memory: 891 / 715 = 1.25 times, 37.8 / 29.4 = 1.29.

## Not measured again

Everything with every expert on the card (fast file below 256K, ultra-fast file, quality, needle in a haystack, resume,
`--ctx auto`): same code as 0.8. The book without the bulk copy (`INKWELL_NO_STAGE_EXPERTS=1`, 414 / 50.2 in 0.8).
