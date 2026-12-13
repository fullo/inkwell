# Mac numbers of the README, Inkwell 0.8 (main 6546f23), M5 Pro 24 GB

The Mac numbers of the README measured again because the 0.8 Metal engine reads prompts faster (prompt attention
on the Metal 4 matrix units, `INKWELL_METAL_ATTN_T`, on by default). Only Inkwell: the commands of
[2026-12-12_v0.7.3-mac-m5](../../2026-12-12_v0.7.3-mac-m5/commands.sh) and the Inkwell column of
[2026-12-12_llamacpp-mac-m5](../../2026-12-12_llamacpp-mac-m5/results.md). llama.cpp was not measured again.
Machine, build and models: [env.json](env.json). Commands: [run.sh](run.sh) (stages `metal serve niah speed niahboth`),
under `caffeinate -i`, one at a time. The time and load of each step: [load.log](load.log).

Main later moved to e1fd048 (#106), which changes only `gpu-check`/`pcheck` (limits, PASS/FAIL) and adds
`logprobs`; a short check with that build gives the same logits and the same writing speed within 2%:
[main-e1fd048](main-e1fd048/README.md).

## `metal-*` commands

| what | fast `UD-IQ3_XXS` | ultra-fast `UD-IQ2_XXS` | v0.7.3 (IQ3 / IQ2) |
|---|---|---|---|
| `metal-prefill --tokens 2000`, in chunks | 573.9 tok/s | 555.0 tok/s | 395.3 / 398.8 |
| `metal-gen --tokens 128`, median of 3 | 52.25 tok/s | 56.39 tok/s | 52.3 / 56.4 |
| `gpu-check`, same argmax as CPU | 13 of 13, max\|dlogit\| 0.0034 | 13 of 13, 0.0036 | the same |
| `metal-ppl` 4,000 tokens, KV f16, chunks / one at a time | 3.6865 / 3.6841 | 3.8834 / 3.8867 | 3.6823 / 3.6841, 3.8833 / 3.8867 |
| same, KV q8 | 3.6856 / 3.6863 | 3.8835 / 3.8917 | 3.6875 / 3.6863, 3.8927 / 3.8917 |

The perplexity text is `docs/storia.md` at 7eedcb7, the text of the 0.7.3 measurements. One token at a time gives
the same values as 0.7.3: only the reading in chunks changed (the new prompt attention). `metal-test`: both models
pass (`metal-test-*.log`). With 2,000 tokens the chunks and one token at a time give 16 identical greedy tokens.

## Context and needle

- `serve --ctx auto` (fast) and `--ctx-ultra-fast auto`: 262,144 tokens, KV `mix` and `q8` ([serve-start.log](serve-start.log)).
- `niah`, IQ3, 32K, KV `q8` and `mix`: 3 of 3 at 32,543 tokens ([niah-32k-q8.log](niah-32k-q8.log), [niah-32k-mix.log](niah-32k-mix.log)).
- The needle at ~262K was not run (too long); the README keeps the v0.7.3 result. `niah-262k-q8.log` is a start
  that stopped when the Mac went to sleep, not a result.

## Inkwell column of the llama.cpp comparison

`speed.py` and `niah_both.py`, the same requests as 2026-12-12_llamacpp-mac-m5, 128 tokens written, median
(range) of 3 runs ([speed.jsonl](speed.jsonl), [niah.jsonl](niah.jsonl), server logs in [logs](logs)).

| model, KV | short (30), writing | 2,020 tokens, reading / writing | 32,021 tokens, reading / writing |
|---|---|---|---|
| IQ3, f16 | 51.65 (50.60-52.04) | 570.3 (561.8-570.5) / 45.26 (44.84-45.34) | 407.3 (405.2-410.1) / 29.23 (29.00-29.27) |
| IQ3, q8 | 51.91 (51.87-51.94) | 569.9 (569.6-569.9) / 43.77 (43.69-43.85) | 393.6 (391.8-393.9) / 21.86 (21.85-21.86) |
| IQ2, f16 | 56.08 (20.61-56.25) | 580.3 (579.5-580.4) / 48.46 (42.04-48.57) | 412.4 (411.0-412.7) / 30.60 (30.56-30.60) |
| IQ2, q8 | 56.10 (55.17-56.24) | 577.8 (573.9-578.5) / 46.85 (46.74-46.87) | 395.8 (393.0-396.5) / 22.52 (22.14-22.59) |

Needle, 32K, IQ3, 3 depths: 3 of 3 with KV f16 (86-94 s a request) and with KV q8 (91-104 s).

The third IQ2 f16 run of the short and 2,020-token requests was disturbed (wall time 37 s and 165 s instead of 4 s
and 6 s, 18:04-18:09): the median ignores it.

Against llama.cpp v1.1.1 (12 December), 16 bits, IQ3: Inkwell writes 1.38 (short), 1.30 (2,020) and 1.11 (32,021)
times as fast and reads 1.28 (2,020) and 1.41 (32,021) times as fast. IQ2: writing 1.40 / 1.31 / 1.11, reading
1.27 / 1.40.
