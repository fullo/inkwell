# README / CHANGELOG 0.7.4: CUDA sentences to change, with sources

Line numbers: README.md at a03ef48 (see readme-inventory.md for README.it.md). Source abbreviations refer to
docs/measurements/2026-12-12_v0.7.4-release/results.md (section) and its raw/ folder.

| # | README (a03ef48) | now says | becomes | source |
|---|---|---|---|---|
| 1 | 10-13 | measured with Inkwell v0.7.0, llama.cpp 2026-12-10 | Inkwell v0.7.4 (main a03ef48), llama.cpp official b13171 and Unsloth b13146-mix-b2e591c, measured 2026-12-12, link to 2026-12-12_v0.7.4-release | env.json |
| 2 | 19-21 | CUDA engine same code as 0.7.0 | remove: CUDA engine changed (expert cache on the GPU) | PR #48 |
| 3 | 45-47 | KV cost at 49K | unchanged (fast file all on the card, code path unchanged); keep with "measured with 0.7" | not re-measured |
| 4 | 49-51 | 128K conversation restored from disk in 0.8 s | not split out this time: "answers 2.9 s after the restart", 10.1 s from start | Resume |
| 5 | 59-61 | Unsloth reads 1.3-2.1× the official | 1.2-2.1× (1.23 at 32K, 1.70 at 128K, 2.05 at 256K q4) | C |
| 6 | 63-64, 169-171, 832-834 | fast: reads 1.17-1.41×, generates 1.14-1.61× | 1.10-1.39× and 1.09-1.57× (vs Unsloth b13146, now also 256K q8) | C |
| 7 | 65-67 | precise `-ncmoe 2`; reads +4%/+29%, generates −6%/−4% | `-ncmoe 1` (best in the scan); reads −10% than Unsloth and +11% than official, generates +11% and +17% | A, scan |
| 8 | 67-69 | five requests: reads +14%, generates +21% vs Unsloth | reads −3%, generates +13% (vs official +1% / +21%) | B |
| 9 | 69-70 | promessi sposi: +9% / +2% | reads −6%, generates +11% vs Unsloth | B |
| 10 | 71-73, 167-168 | 9.2 s; llama 229 s or 13.0/12.6 s | 10.1 s; llama.cpp b13171 222 s, or 13.4 / 12.9 s with a saved slot | Resume |
| 11 | 74-76 | 393K 4-bit: 58.0 vs 60.2; 327K 8-bit: 36.6 vs 10.1 | 72.3 vs 68.8; 58.9 vs 7.6 | Long contexts |
| 12 | 77-79, 174-175, 1020-1025, table 153 | needle: llama 21/21, Inkwell 19/21 | Inkwell 20/21, llama.cpp b13171 19/21 (both lose answers to the 600-token limit); ×5 at 32K 28/30 unchanged | Quality |
| 13 | 86-111 (case 1) | 9.2 s, 229 s, 13.0 s, save 6.7 s; table rows | 10.1 s; 222 s; 13.4 s; save 6.8 / 3.9 s. Table: read 131,072/1,336 = 98 s and /1,476 = 89 s vs /622 = 211 s; write 24,000/52.5 = 457 s and /60.0 = 400 s vs /43.4 = 553 s and /43.2 = 556 s; 3 resumes 30 s vs 665 s (61 s with save) and 662 s (50 s); totals Inkwell 585 s (9.8 min) / 519 s (8.7 min), llama 1,429 s (23.8 min) or 825 s (13.8 min) / 1,429 s or 817 s (13.6 min). Unsloth: 131,072/1,060 = 124 s and 24,000/45.6 = 526 s | C, Resume |
| 14 | 115-121 (case 2) | 777 / 31.0 (1.93 GiB), mix 935 / 48.7, q4 937 / 50.5; llama q4 800 / 31.3, 379 / 31.2 | 788 / 37.8 (1.93 GiB), mix 929 / 48.8, q4 931 / 50.5; llama q4 785 / 32.2 and 382 / 31.0; new: llama q8 256K only with -ncmoe (715 / 29.4 and 291 / 19.6), with all layers on the card it overflows into shared memory | C |
| 15 | 125-131 (case 3) | 73.1 / 58.0; 36.6 / 31.7; full 758 / 36.9; llama 61.1 / 60.2, 10.1 | 75.0 / 72.3; 58.9 / 51.0; full 767 / 41.4; llama 67.9 / 68.8, 7.6 | Long contexts |
| 16 | 135, tools/plot_longctx.py | figure with 0.7 numbers | regenerate with table C + resume (10.1, 13.4, 222, 12.9, 221) | C, Resume |
| 17 | 137-157 table | all cells | table C (Inkwell one run per cell, llama 3), A row 1,268 / 59.8 · 1,407 / 53.7 (`-ncmoe 1`) · 1,146 / 50.9 (`-ncmoe 1`); B row 1,340 / 68.8 · 1,375 / 61.1 · 1,328 / 56.8; restart 10.1 s · not measured · 13.4 / 12.9 s; needle 20/21 · not measured · 19/21; largest context 393,216 72.3 · not measured · 393,216 68.8; q8 256K llama now measured | A, B, C, Resume, Quality |
| 18 | 162-163 | 0.9-1.8 GB of VRAM held by the desktop | from env.json vram_used_mib_before: 0.35-0.68 GiB before the runs | env.json |
| 19 | 176-177, 217, 853-857 | 97.34% +0.0015 (mixed 97.21% +0.0018) | 97.25% +0.0019 (mixed 97.20% +0.0012); repeated 8-bit: 97.25-97.32%. Fast 95.92% +0.0061 (was 95.94% +0.0058), ultra-fast 92.21% +0.0263 (was 92.16% +0.0259). Note: inside the noise of 0.7 | Quality |
| 20 | 509-510 | "With v0.6 ... 97.34%" (wrong: v0.6 was 97.28%) | "with v0.7.4 97.25%" | Quality |
| 21 | 875-879 | NO_SPLITK identical digits 97.32% +0.00125 | confirmed with the cache, two runs | Quality |
| 22 | 883-884 | about 1.4 GiB of experts at 32K | 1.64 GiB (392 experts), 2.09 GiB with the embedding table | A log |
| 23 | 913-915 | LRU sessions at 64K (pre-release build) | keep, name the build (PR #48 binary = a03ef48 code) | lru results |
| 24 | 929-931 table v0.7 | 1,269 / 45.1; 725 / 28.3; book 420 / 33.6 and 771 / 33.4 | add a v0.7.4 column: 1,268 / 59.8; 724 / 42.6; book 414 / 50.2 without copy, 845 / 49.7 with | A, Precise modes, Public book |
| 25 | 999-1001 Benchmarks | precise 15.5 GiB, 1.97 GiB, 1,310 / 46.6, 97.21% +0.0018; fast 14.6, 1,890 / 70.3, 95.97% +0.0060; ultra 11.1, 1,580 / 72.5, 92.24% +0.0261 | precise 15.4 GiB, 1.97 GiB, 1,310 / 62.2, 97.20% +0.0012; fast 14.5 GiB, 1,891 / 70.3, 95.92% +0.0062; ultra unchanged (not re-measured), quality 92.26% +0.0261 | Precise modes, C, Quality |
| 26 | 649-652 console | 75.9 / 74.8 / 72.5 | precise: 74.1 / 73.1 (−1.3%) / 70.8 (−4.5%) | Console |
| 27 | 761-764 | precise v0.7 1.5-1.8× v0.6 | add: 0.7.4 generates 1.3-1.5× faster than 0.7 when experts are in RAM (32K +33%, 128K +51%, book +49%) | A, Precise modes, Public book |
| 28 | 625-628 console screenshot | 427 experts, 4,327 tokens, no source | retake the screenshot or drop the numbers | — |
| 29 | new | Linux | optional: Linux WSL2 4-6% slower reading, 1-2% generation, 53 s compile at every start | Windows against Linux |

Not re-measured on purpose (cache not active, code path unchanged): KV cost 49K (#3, 19, 49, 57, 66), ultra-fast speed
and VRAM (#45, 47, 53, 55), --ctx auto and chunk size (#61), rust-1 history (#77), KL divergence (#67, 83).

## CHANGELOG 0.7.4 (CUDA part)

- Expert cache managed by the GPU (#48): when experts do not fit in VRAM, the least recently used places are swapped
  inside the CUDA graph. Precise mode, 8-bit memory: generation 45.1 → 59.8 tokens/s at 32K, 28.3 → 42.6 at 128K;
  99,206-token book 33.4 → 49.7; fast mode 256K 8-bit 31.0 → 37.8; 393,216 full 36.9 → 41.4.
  `INKWELL_NO_EXPERT_LRU=1` restores the fixed placement.
- Quality unchanged (ppl within the noise, needle 20/21, split-K off gives the 0.6 digits).
- Measurements: docs/measurements/2026-12-12_v0.7.4-release (llama.cpp b13171 and Unsloth b13146).
- Old numbers of the README move to the history: the 0.7.0 table.
