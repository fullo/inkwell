# llama.cpp and Inkwell on an M5 Pro, 24 GB (2026-12-12)

The same Mac as [../2026-12-12_v0.7.3-mac-m5](../2026-12-12_v0.7.3-mac-m5/results.md): MacBook Pro, Apple M5 Pro
(20-core GPU, 24 GB), macOS 27.2.1. Two public binaries, with links and hashes in [env.json](env.json):
- **Inkwell v0.7.3**, the macOS binary of the release;
- **llama.cpp v1.1.1**, the official macOS arm64 build b12977 (commit 1579b02), the same release measured on the PC in
  [../2026-12-09_v0.7-release/llamacpp](../2026-12-09_v0.7-release/llamacpp/results.md).

Same GGUF files (fast `UD-IQ3_XXS`, ultra-fast `UD-IQ2_XXS`), same requests, same text, through the same OpenAI chat
API (`/v1/chat/completions`), speeds from each server's own timings (`timings` in the reply). One engine at a time:
each was started for one block of requests and stopped after it, and the two engines took turns, in a different
order in each of the three runs. Every command ran under `caffeinate -dims`; the load before each start is in
[load.log](load.log). The commands are in [scripts/run.sh](scripts/run.sh).

## The KV formats compared, and llama.cpp's attention on Metal

Only formats with the same bits are compared:

- **16 bits**: Inkwell `--kv f16`, llama.cpp `-ctk f16 -ctv f16 -fa off`;
- **8 bits**: Inkwell `--kv q8`, llama.cpp `-ctk q8_0 -ctv q8_0 -fa on`.

Inkwell's default, the mixed KV (`mix`), has no counterpart in llama.cpp and is not in these tables.

Why `-fa off` with 16 bits and `-fa on` with 8 bits: on Metal, llama.cpp's flash-attention kernel does not run the
attention of Inkling 2 (its relative position bias), so with `-fa on` the scheduler runs all 48 attention steps of
a token on the CPU. Unsloth's pull request [unslothai/unsloth#22768](https://github.com/unslothai/unsloth/pull/22768)
explains it and launches Inkling 2 with `-fa off` on a Mac for that reason. llama.cpp's own log shows it: with
`-fa on` the graph is split in **98** parts between GPU and CPU, with `-fa off` in **2** (the `sched_reserve` line,
e.g. in [logs/speed-IQ3-llama-q8_0-run1.log](logs/speed-IQ3-llama-q8_0-run1.log) and
[logs/speed-IQ3-llama-f16-run1.log](logs/speed-IQ3-llama-f16-run1.log)). llama.cpp does not accept a quantized V
cache with `-fa off`, so its 8-bit runs keep the attention on the CPU. The 16-bit row is the fair comparison of the
two engines on the GPU; the 8-bit row is what a user of llama.cpp gets today asking for 8 bits on a Mac.

## Requests

Three requests, each writing 128 tokens (`max_tokens` 128, temperature 0; `ignore_eos` for llama.cpp; Inkwell
wrote 128 in every request, `finish` = `length`):

| request | prompt tokens (both engines) |
|---|---|
| short: "Run N. Write a long story about a lighthouse keeper." | 30 |
| about 2,000 tokens of the corpus + "Explain in detail what the code above does." | 2,020 |
| about 32,000 tokens of the corpus + the same question | 32,021 |

The corpus is the llama.cpp source tree at v1.1.0 (`bench/bench.sh corpus`, as on the PC); `scripts/speed.py build`
cuts the texts once with llama-server's tokenizer (`texts.txt`), and both engines read the same files. Every request
starts with "Run N." (N = the run), so no engine reuses the previous prompt; Inkwell's disk cache was off
(`--kv-cache-gb 0`) and llama.cpp got `cache_prompt: false`. The context was 33,792 tokens for both.

## Speed, tokens/s, median of 3 (range)

Prompt reading / writing. The short request has only 30 prompt tokens: its prompt speed says little and is left out.

**Fast model `UD-IQ3_XXS`**

| KV | request | Inkwell v0.7.3 | llama.cpp v1.1.1 |
|---|---|---|---|
| 16 bits | short (writing only) | **52.19** (52.06-52.32) | 37.53 (37.41-37.87) |
| 16 bits | 2,020 tokens | 393.4 (393.3-393.5) / **45.46** (45.44-45.53) | **447.1** (392.0-449.3) / 34.78 (34.54-34.82) |
| 16 bits | 32,021 tokens | 291.9 (291.6-293.2) / **29.37** (29.33-29.37) | 289.2 (289.2-289.9) / 26.22 (26.19-26.22) |
| 8 bits | short (writing only) | **52.07** (51.95-52.28) | 22.15 (21.72-22.31) |
| 8 bits | 2,020 tokens | **392.6** (392.3-393.1) / **43.94** (43.84-44.07) | 146.5 (138.2-166.4) / 13.59 (13.46-14.23) |
| 8 bits | 32,021 tokens | **285.7** (284.6-286.7) / **21.91** (21.89-21.91) | 33.6 (32.6-34.2) / 4.77 (4.73-4.82) |

**Ultra-fast model `UD-IQ2_XXS`**

| KV | request | Inkwell v0.7.3 | llama.cpp v1.1.1 |
|---|---|---|---|
| 16 bits | short (writing only) | **56.32** (56.13-56.34) | 40.18 (40.11-40.83) |
| 16 bits | 2,020 tokens | 396.8 (391.6-396.8) / **48.43** (48.21-48.70) | **456.9** (451.7-462.6) / 36.98 (36.36-37.22) |
| 16 bits | 32,021 tokens | 294.2 (293.5-294.7) / **30.59** (30.58-30.63) | 294.0 (293.5-295.3) / 27.67 (27.63-27.72) |
| 8 bits | short (writing only) | **56.15** (55.52-56.24) | 21.95 (21.88-22.31) |
| 8 bits | 2,020 tokens | **396.0** (394.8-396.5) / **46.79** (46.68-46.85) | 142.3 (140.3-148.1) / 12.65 (12.62-12.93) |
| 8 bits | 32,021 tokens | **286.8** (285.3-288.4) / **22.60** (22.58-22.60) | 33.0 (32.9-33.8) / 4.63 (4.61-4.67) |

What the numbers say, with 16 bits (both engines on the GPU):

- **Writing**: Inkwell is faster at every length. After the short prompt 52.19 against 37.53 tokens/s (1.39 times)
  with the fast model, 56.32 against 40.18 (1.40 times) with the ultra-fast one; after 32,021 tokens 29.37 against
  26.22 (1.12 times) and 30.59 against 27.67 (1.11 times).
- **Prompt reading**: at 2,020 tokens **llama.cpp is faster**, 447.1 against 393.4 (1.14 times) and 456.9 against
  396.8 (1.15 times). At 32,021 tokens the two are the same within 1%: 291.9 against 289.2 and 294.2 against 294.0.

With 8 bits llama.cpp runs its attention on the CPU (above), so it reads 2.7 to 8.7 times slower and writes 2.4 to
4.9 times slower than Inkwell, which keeps everything on the GPU.

Raw data: [speed.jsonl](speed.jsonl) (one line per request), medians with [scripts/summary.py](scripts/summary.py).

## Needle in a haystack, 32K tokens, fast model

[scripts/niah_both.py](scripts/niah_both.py): a code hidden at 10%, 50% and 90% of about 32,000 tokens of the corpus
(31,984-31,986 prompt tokens on both engines), the model asked for it (`reasoning_effort` low, at most 600 tokens,
temperature 0). The same texts for both engines.

| KV | Inkwell v0.7.3 | llama.cpp v1.1.1 |
|---|---|---|
| 16 bits (llama.cpp `-fa off`) | **3 of 3** (122-127 s a request) | **3 of 3** (123-131 s) |
| 8 bits (llama.cpp `-fa on`, attention on the CPU) | **3 of 3** (122-134 s) | **3 of 3** (1,019-1,036 s) |

Answers in [niah.jsonl](niah.jsonl).

## Files

- [speed.jsonl](speed.jsonl), [niah.jsonl](niah.jsonl): one line per request.
- [logs/](logs/): the start command (`.cmd`) and the log of every server start. llama-server ran with `-v`; its
  debug lines (level `D`, about 1 MB a start) were removed, the `I`, `W` and `E` lines are kept whole.
- [texts.txt](texts.txt): the size of the two texts cut from the corpus. The texts are not in the repository
  (they are llama.cpp source files); `scripts/speed.py <llama-server url> build bench/corpus/llama.cpp <dir>` writes
  them again.
- [load.log](load.log): the time and load before every start. The runs stopped once, during run 2, when the session
  that had started them ended; the block in progress was removed and the runs resumed from it (`FROM=2:IQ3:q8`).
- [scripts/](scripts/): `run.sh` (every command), `speed.py`, `niah_both.py` (the needle script of
  [v0.6](../2026-12-05_v0.6/7-niah/niah_both.py) with the corpus as an argument), `summary.py`.
