# The README measurements repeated with Inkwell 0.7 (2026-12-09 and 10)

The measurements of `../../2026-12-05_v0.6` repeated with the 0.7 engine (`perf/stage-experts` at f4d8d76), same protocol and same
folder numbers. RTX 5060 Ti 16 GB, driver 621.47, Ryzen 5 3600, 48 GB RAM, Windows 11. Tokens/s, median (range).
Other programs held 0.9-1.8 GiB of VRAM and no other engine was running.

Two things changed since 0.6: the engine and the UD-IQ3_XXS file (revision 8078d14, same weights in a new layout, `../models.md`).

The measurements ran in two parts. The first stopped on 2026-12-09 at 21:27, when the app that had started it restarted, during the
ultra-fast speed runs: those were discarded and repeated from the start. The second part (4 ultra-fast, 7, 3, 11) started at 00:10.

## 0. Fast mode (UD-IQ3_XXS), 3 runs

| KV | context | prompt | generation | 0.6 prompt | 0.6 generation |
|---|---|---|---|---|---|
| q8 | 32K | 1,888 (1,887-1,890) | 68.1 (68.1-68.1) | 1,861 | 68.5 |
| q8 | 128K | 1,335 (1,335-1,336) | 52.5 (52.5-52.5) | 1,321 | 52.7 |
| mix | 32K | 1,890 (1,890-1,890) | 70.3 (70.3-70.3) | 1,864 | 70.8 |
| mix | 128K | 1,474 (1,458-1,474) | 58.7 (58.7-58.7) | 1,458 | 59.0 |
| q4 | 32K | 1,894 (1,894-1,895) | 71.1 (71.0-71.1) | 1,869 | 71.5 |
| q4 | 128K | 1,477 (1,477-1,477) | 59.9 (59.9-60.0) | 1,461 | 60.3 |

Everything fits in VRAM here, so 0.7 changes little: about +1% in prompt reading, less than 1% slower in generation.

## 4. Precise mode (official NVFP4), 3 runs

| KV | context | prompt | generation | 0.6 prompt | 0.6 generation |
|---|---|---|---|---|---|
| mix | 32K | 1,310 (1,308-1,310) | 46.6 (46.4-51.6) | 813 | 45.7 |
| q8 | 32K | 1,269 (1,268-1,269) | 45.1 (44.5-45.3) | 811 | 44.8 |
| mix | 128K | 915 (914-915) | 35.9 (35.8-36.0) | 610 | 35.4 |
| q8 | 128K | 725 (725-726) | 28.3 (28.2-28.4) | 485 | 28.0 |

Prompt reading is 1.5-1.6 times as fast as with 0.6. Generation on this corpus gains only 1-2%: the larger gains of `../K` are on
other texts. The first mix 32K run generated at 51.6 and the other two at 46.4 and 46.6; the cause is not known.

## 4. Ultra-fast mode (UD-IQ2_XXS), 3 runs

| KV | context | prompt | generation | 0.6 prompt | 0.6 generation |
|---|---|---|---|---|---|
| mix | 32K | 1,580 (1,580-1,582) | 72.5 (72.5-72.5) | 1,554 | 72.4 |
| q8 | 32K | 1,575 (1,574-1,575) | 69.9 (69.9-69.9) | 1,549 | 69.9 |
| mix | 128K | 1,277 (1,276-1,277) | 60.1 (60.0-60.1) | 1,259 | 60.0 |
| q8 | 128K | 1,251 (1,251-1,251) | 53.6 (53.6-53.6) | 1,243 | 54.0 |

Everything fits in VRAM: the same as 0.6 within 2%.

## 3. Fast mode with 256K tokens, 3 runs

| KV | prompt | generation | experts in RAM | 0.6 prompt | 0.6 generation |
|---|---|---|---|---|---|
| q8 | 777 (777-778) | 31.0 (30.9-31.0) | 621, 1.93 GiB | 409 | 29.9 |
| mix | 935 (935-935) | 48.7 (48.7-48.7) | none | 921 | 48.8 |
| q4 | 937 (924-937) | 50.5 (50.3-50.5) | none | 923 | 50.5 |

With q8 some experts are in RAM, and there the prompt is read 1.9 times as fast as with 0.6.

## 11. Fast mode with 393,216 tokens, q4, 3 runs

Prompt 758 (756-760), generation 36.9 (36.7-37.2), 335 experts in RAM (1.04 GiB). In line with the earlier measurement of this release on the
previous UD-IQ3_XXS file (759 and 37.0, `../results.md`). Not measured with 0.6 with the context full.

## 7. Needle in a haystack, UD-IQ3_XXS: 19 of 21 (0.6: 21 of 21)

| KV | 32K | 64K | 128K | 256K |
|---|---|---|---|---|
| q8 | **2/3** (26-31 s) | 3/3 (53-55 s) | 3/3 (116-120 s) | |
| q4 | **2/3** (27-31 s) | 3/3 (54 s) | 3/3 (113-114 s) | 3/3 (283-289 s) |

The two misses are at 32K (q8 at depth 90%, q4 at 10%). In both the visible answer is empty and the reasoning breaks off in the middle of a
sentence about whether the code may be given. The script records neither the reason for stopping nor the whole reasoning, and one run
per test cannot tell a worse engine from run-to-run variation, so the 32K tests were repeated (7b). The score here stays 19 of 21.

## 7b. The 32K needle tests repeated, 5 runs each

Same text, needles, question and limits, with the token count, the reason for stopping and the whole reasoning saved. Found / asked:

| engine and UD-IQ3_XXS file | q8 | q4 | total |
|---|---|---|---|
| 0.6, earlier file | 15/15 | 14/15 | 29/30 |
| 0.7, current file | 15/15 | 13/15 | 28/30 |
| 0.7, earlier file | 14/15 | 13/15 | 27/30 |

- **All 6 misses stopped at the 600-token limit** (`finish_reason: length`). In each one the right code is already in the reasoning, but
  the visible answer had not started. All 6 are at depth 10%. The 84 hits used 170 to 595 tokens.
- 0.6 misses too. 29, 28 and 27 of 30 are too close to show a difference between the engines. They do not prove that there is none.
- The two misses of 7 fit the same cause (31 s, like the misses here), but their stop reason was not recorded.
- This repeat was decided after seeing the result of 7.

## 1. Quality

Same top-1 token and mean ΔNLL (nats/token) against UD-Q8_K_XL with f16 KV, 32,768 tokens, one run per row.

| weights | KV | same top-1 | ΔNLL | 0.6 top-1 | 0.6 ΔNLL |
|---|---|---|---|---|---|
| official NVFP4 | f16 | 97.34% | +0.0015 | 97.28% | +0.0011 |
| official NVFP4 | q8 | 97.38% | +0.0018 | 97.30% | +0.0019 |
| official NVFP4 | mix | 97.21% | +0.0018 | 97.24% | +0.0019 |
| official NVFP4 | q4 | 96.97% | +0.0027 | 97.04% | +0.0024 |
| UD-IQ3_XXS | f16 | 95.94% | +0.0058 | 95.92% | +0.0057 |
| UD-IQ3_XXS | q8 | 95.84% | +0.0063 | 95.93% | +0.0056 |
| UD-IQ3_XXS | mix | 95.97% | +0.0060 | 95.92% | +0.0059 |
| UD-IQ3_XXS | q4 | 95.81% | +0.0062 | 95.87% | +0.0060 |
| UD-IQ2_XXS | f16 | 92.16% | +0.0259 | 92.26% | +0.0262 |
| UD-IQ2_XXS | q8 | 92.20% | +0.0257 | 92.28% | +0.0262 |
| UD-IQ2_XXS | mix | 92.24% | +0.0261 | 92.24% | +0.0267 |
| UD-IQ2_XXS | q4 | 92.14% | +0.0271 | 92.18% | +0.0274 |

The same UD-IQ3_XXS q4 run three times: +0.0056, +0.0067, +0.0066. Every difference from 0.6 (at most 0.0007) is smaller than this
spread of 0.0011, so no change in quality can be seen.

## 2. Cost of the compressed KV, UD-IQ3_XXS against its own f16, 49,152 tokens

| KV | runs | same top-1 as f16 | ΔNLL | 0.6 |
|---|---|---|---|---|
| q8 | 1 | 98.51% | -0.0001 | 98.51%, -0.0003 |
| mix | 1 | 98.35% | -0.0000 | 98.31%, -0.0002 |
| q4 | 3 | 97.88% (97.87-97.93%) | +0.0009 (+0.0008 to +0.0014) | 97.85%, +0.0007 |

## 6. Resume after a restart, 130,676 tokens, one run

| | q8 | q4 | 0.6 q8 / q4 |
|---|---|---|---|
| first request | 123.7 s | 97.9 s | 125.0 / 98.4 s |
| state on disk | 3.04 GB | 2.73 GB | the same |
| server start | 6.3 s | 6.3 s | 5.2 / 5.2 s |
| restore, inside the request | 0.77 s | 0.62 s | 0.71 / 0.55 s |
| answer after the restart | 2.9 s | 2.9 s | 2.7 / 2.7 s |
| **from start to answer** | **9.2 s** | **9.2 s** | 7.9 / 7.9 s |

The restart takes 1.3 s longer than with 0.6, mostly in the server start. Cause not measured.

## 8. Largest contexts, UD-IQ3_XXS, one short request, one run

| KV | context | experts in RAM | generation | 0.6 in RAM | 0.6 generation |
|---|---|---|---|---|---|
| q4 | 327,680 | 124, 0.39 GiB | 73.1 | 0.24 GiB | 73.9 |
| q4 | 393,216 | 329, 1.02 GiB | 58.0 | 0.97 GiB | 58.6 |
| q8 | 327,680 | 963, 2.98 GiB | 36.6 | 2.76 GiB | 38.5 |
| q8 | 393,216 | 1,308, 4.05 GiB | 31.7 | 3.83 GiB | 32.0 |

All four start and answer. With a short prompt 0.7 is 1-5% slower here and keeps slightly more in RAM. This is not the speed with the
context full (measurements 3 and 11).

## 10. Cost of an open console, 929-token prompt, 256 generated, 3 runs

| console | generation | against closed | 0.6 |
|---|---|---|---|
| closed | 75.9 (75.7-76.0) | | 76.8 |
| open, cumulative | 74.8 (74.6-74.8) | -1.5% | -0.9% |
| open, token by token, no pause | 72.5 (72.4-72.6) | -4.4% | -4.2% |
| closed again | 76.1 (76.1-76.1) | +0.3% | 0.0% |

## How to reproduce
Model files: `../models.md`. From a clone of this repository, with nothing else on the GPU:

```powershell
.\bench\bench.ps1 corpus                                                          # downloads the fixed corpus
.\bench\bench.ps1 ref     -ModelRef <UD-Q8_K_XL.gguf> -Inkwell <inkwell.exe>      # reference for the quality rows
.\bench\bench.ps1 speed   -Model <UD-IQ3_XXS.gguf> -Inkwell <inkwell.exe> -Kvs "q8 mix q4" -Ctxs "32768 131072" -Repeat 3 -Out <dir>   # 0
.\bench\bench.ps1 speed   -Model <NVFP4.gguf>      -Inkwell <inkwell.exe> -Kvs "mix q8" -Ctxs "32768 131072" -Repeat 3 -Out <dir>      # 4
.\bench\bench.ps1 quality -Model <model.gguf>      -Inkwell <inkwell.exe> -Kvs "f16 q8 mix q4" -Out <dir>                               # 1
.\bench\bench.ps1 noise   -Model <UD-IQ3_XXS.gguf> -Inkwell <inkwell.exe> -Noise 3 -NoiseKv q4 -Out <dir>                               # 1
```
Ultra-fast: the command of 4 with the UD-IQ2_XXS file. Commands and client scripts of 2, 3, 6, 7, 8 and 10 are the ones in the same folders of `../../2026-12-05_v0.6`, unchanged.
11 is the command of 3 with `q4 393216`.
7b: the servers of 7 (`--ctx 140000` with q8, `270000` with q4), then
`python 7b-niah32k/niah_repeat.py http://127.0.0.1:8095 <label> out.jsonl <32K text> 5`. The text is the one `niah_both.py` builds (`hay_32768.txt`).

`scripts/run.sh` (first part), `run_part2.sh` and `queue.sh` (second part) are the record of what ran, with the paths of the measurement PC. `env.json` is in every folder. The `speed.log` files were
converted from UTF-16 to UTF-8. The cache files of 6 and the reference file of 2 are not committed.
