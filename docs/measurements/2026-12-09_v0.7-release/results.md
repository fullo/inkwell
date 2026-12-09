# Inkwell 0.7 release measurements (measure J), 2026-12-09

Branch `perf/stage-experts` at f4d8d76, default settings: built-in expert profile, prefill weight 4, copy of the
experts in RAM with `INKWELL_STAGE_MB=128`. RTX 5060 Ti 16 GB, driver 621.47. VRAM held by the desktop before each
run: 1,229-1,539 MiB; no other engine running. Speeds in tokens/s. "Experts in RAM" is the startup line and leaves out
the token-embedding table, which `host_weights_gib` in the raw JSON includes.

## 1a. Precise mode (official NVFP4), `inkwell matrix`, context full
Median of 3 runs (range).

| KV | context | prompt | generation | experts in RAM | v0.6.0 |
|---|---|---|---|---|---|
| q8 | 64K | **1,038** (1,037-1,039) | **36.9** (36.9-36.9) | 519, 2.16 GiB | not measured |
| q8 | 128K | **721** (720-722) | **28.3** (28.3-28.4) | 774, 3.23 GiB | 485 / 28.0 |
| q4 | 128K | **937** (937-937) | **37.0** (36.9-37.1) | 532, 2.22 GiB | not measured |

All runs: 2 x 130 MB of staging buffers, prefill chunk of 512 tokens. At q8 128K prompt reading is 49% faster than
v0.6.0 and generation about the same (+1%).

## 1b. Needle in a haystack, precise mode q8, 128K
The texts and needles of v0.6 measurement 7, server context 140,000: **3/3**.

| depth | prompt tokens | found | whole request |
|---|---|---|---|
| 10% | 130,697 | yes | 193.7 s |
| 50% | 130,699 | yes | 192.4 s |
| 90% | 130,698 | yes | 190.8 s |

## 1c. One long real request, precise mode q8, server context 128K
**Cannot be repeated by others: the text is private.** The same test on a public book is in `public/results.md`.

A whole private book (99,432 prompt tokens) and a request for a summary, 512 answer tokens, temperature 0. One run each.

| | prompt | generation | whole request | experts in RAM |
|---|---|---|---|---|
| copy on (default) | **769** | **40.0** | **142.4 s** | 770, 3.21 GiB |
| `INKWELL_NO_STAGE_EXPERTS=1` | 478 | 41.2 | 220.7 s | 712, 2.97 GiB |

The copy reads the prompt 61% faster, generates 3% slower and shortens the whole request by 35%.

## 2. Against llama.cpp at the same bits, real requests
Same NVFP4 file, KV q8, context 33,792, same messages, 500 answer tokens, temperature 0, no prompt cache, same session.
llama-server b12858 with `-ncmoe 2`, its fastest setting in v0.6 measurement 5b. Speeds from each server's `timings`;
both runs shown.

| request | prompt tokens | llama.cpp prompt | Inkwell prompt | llama.cpp generation | Inkwell generation |
|---|---|---|---|---|---|
| rust-1 | 3,640 | 1,037 / 1,151 | **1,226 / 1,218** | 51.1 / 51.1 | **61.8 / 66.0** |
| corso-1 | 2,124 | 1,068 / 1,023 | **1,214 / 1,212** | 51.6 / 51.5 | **63.6 / 62.8** |

On the mean of the two runs Inkwell reads 12-16% faster and generates 23-25% faster. Limits of this comparison:
- The built-in expert profile was made from 48 requests that include these two, which favours Inkwell. Six requests
  outside the profile are in `K/results.md`: generation +21% on average, prompt reading +5%. llama.cpp also read these
  two faster there, so the 12-16% above overstates the difference in prompt reading.
- corso-1 is a private text and cannot be repeated by others; rust-1 can (`../2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl`).
- With a 32K prompt of source code llama.cpp is still ahead: 1,336 / 49.2 (v0.6 measurement 5b) against 1,258 / 46.5
  for Inkwell with 128 MB buffers (measurement I2). Those two come from different sessions.

## 3. Fast mode (UD-IQ3_XXS), `inkwell matrix`, context full
One run each.

| KV | context | prompt | generation | experts in RAM | staging buffers | v0.6.0 |
|---|---|---|---|---|---|---|
| q8 | 256K | **774** | **31.0** | 621, 1.93 GiB | 2 x 140 MB | 409 / 29.9, 1.82 GiB |
| q4 | 393,216 | **759** | **37.0** | 335, 1.04 GiB | 2 x 138 MB | not comparable, 0.97 GiB |

Prefill chunk of 512 tokens. At q8 256K prompt reading is 89% faster than v0.6.0 and generation 4% faster. The v0.6.0
figure for q4 393,216 (58.6) is generation after a 20-token prompt; 37.0 is with the context full.

## Runs discarded
- First try of 1b, 1c and 2: the wait function of `j_rest.sh` returned an error, so no request was sent. Fixed in
  `j_rest2.sh`. Step 3 of `j_rest.sh` was not affected and is the one reported.
- Second try of 1b (3/3, 119-131 s): the v0.6 script names the model `inkling-2-mini-fast`, so the server switched to
  fast mode. Repeated with `inkling-2-mini-precise` (`j_1b.sh`); the log shows only precise mode loaded.

## Files
`env.json`; `raw/` (1a, 1b, 1c, 2, 3: commands with VRAM before the run, startup logs, results); `scripts/`. The book,
its name and the answers are not included.

## How to reproduce
Model files, revisions and SHA-256: `models.md`. Build Inkwell at f4d8d76 (`cargo build --release`), fetch the corpus with
`bench/bench.ps1 corpus` (or `bench/bench.sh corpus`), keep other programs off the GPU, one engine at a time.

```bash
export INKWELL_CORPUS=bench/corpus/llama.cpp
# 1a, three times each
inkwell matrix <NVFP4.gguf> q8 65536 bench
inkwell matrix <NVFP4.gguf> q8 131072 bench
inkwell matrix <NVFP4.gguf> q4 131072 bench
# 1b: in niah_precise.py set ROOT (the corpus folder) and CACHE (any folder)
inkwell serve --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python raw/1b/niah_precise.py http://127.0.0.1:8095 inkwell niah.jsonl 131072
# 2, rust-1 only: start one server, send, stop it, then the other
llama-server -m <NVFP4.gguf> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096
python public/scripts/replay.py http://127.0.0.1:8096 llama.cpp out.jsonl 2 "../2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl#rust-1"
inkwell serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python public/scripts/replay.py http://127.0.0.1:8099 inkwell out.jsonl 2 "../2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl#rust-1"
# 3
inkwell matrix <UD-IQ3_XXS.gguf> q8 262144 bench
inkwell matrix <UD-IQ3_XXS.gguf> q4 393216 bench
```
1c on a public text: `public/results.md`. `replay.py` asks for 512 answer tokens (as in K); section 2 above used 500.

The needle texts are not stored here: `niah_precise.py` rebuilds them from the corpus. Checked on 2026-12-09: each file used
is exactly the beginning of the text that `hay()` builds from the corpus at its fixed commit, with CRLF read as LF, cut at
this length: 94,976 characters (32K), 189,952 (64K), 344,064 (128K), 777,023 (256K).

The scripts in `scripts/` are the record of what ran on the measurement PC and keep its fixed paths. To run them elsewhere
replace: `F:/claude/b-*/release/inkwell.exe` (the binary), `F:/GitHub/Inference/models/...` and `F:/Claude/Unsloth/hub/...`
(the model files), `F:/GitHub/Inference-bench` (a clone of this repository where `bench/bench.ps1 corpus` has been run),
`F:/claude/v07pre/...` (a working folder) and the Python path. The commands below need none of them.
