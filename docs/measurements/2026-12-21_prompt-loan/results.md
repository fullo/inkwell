# 0.8.2 step 2: prompt buffers lent to the expert cache (2026-12-21, TELETRAN-1)

A = main 2f2a9f0 (0.8.2 step 1), B = branch `claude/prompt-loan` ed41a78. RTX 5060 Ti 16 GB, driver 621.47; binaries,
hashes and models in `env.json`. One heavy GPU process at a time (`guard` in `scripts/common.sh`), every `INKWELL_*`
cleared before each run. Desktop VRAM before each run: 1364-1459 MiB (`raw/run.log`). Precise = NVFP4 file, fast =
UD-IQ3_XXS. Every number below was measured in this run; nothing is estimated.

## Summary

| step | result | regression vs A |
|---|---|---|
| 1. tests and numerics | `cargo test --release` in B: 93 passed, 1 ignored. gpu-check, pcheck, pcheck `INKWELL_NO_SPLITK=1`, precise, KV q8, `INKWELL_CTX=65536`: all 6 PASS; B lends 140 places. gpu-check and pcheck without split-K print the same digits in A and B | no |
| 2. precise speed, matrix 32K q8 | decode A 61.57 / 61.49, B 61.98 / 61.52, B `INKWELL_NO_LOAN=1` 61.52 tok/s; prompt 1315 tok/s in all; experts copied into VRAM A 254 / 259, B 131 / 161 | no |
| 3. resume, precise, B | 9/9 resumed answers identical to the cold one; also identical, case by case, to the answers of main's code in the step-1 measurement | no |
| 4. six short turns, precise q8, ctx 65536 | B refills 140 places, 627 MB, at every turn; decode turns 2-6 A 74.23, B 73.29 tok/s (-1.3%); 6 turns 17.55 s vs 17.76 s (+1.2%). Without split-K the answers are identical in A and B | small, see 4 |
| 5. prompt chunk 1024 / 2048 (B) | prompt +19% / +20%, decode -2.3% / -4.6% vs B at 512 (more experts go to RAM) | not a default |
| 6. fast IQ3 (no experts in RAM, no loan) | matrix 32K mix: decode 70.36 vs 70.34, prompt 1892 vs 1890 tok/s; `serve --ctx auto` 262144 in both, `--ctx-precise auto` 65536 in both | no |

## 1. Tests, gpu-check, pcheck (`raw/cargo-test-B.txt`, `raw/check/`)

`scripts/check.sh`: the 82-token prompt of 2026-12-13, 32 steps, KV q8, precise file, `INKWELL_CTX=65536` (so 515
experts go to RAM and the loan is on). Thresholds: max KL 0.35, mean KL 0.03, agreement 0.85, confident 0.6.

| check | A: max KL / mean KL / agreement | B | A vs B |
|---|---|---|---|
| gpu-check | PASS | PASS | identical files |
| pcheck | 0.01022 / 0.00173 / 32/33 | 0.03083 / 0.00309 / 33/33 | differ |
| pcheck, `INKWELL_NO_SPLITK=1` | PASS | PASS | identical files |

The default prompt path (split-K) is not bit-for-bit repeatable between runs (`docs/testing.md`, and the same in the
step-1 measurement); without split-K the two versions print the same digits. B's log:
`expert places lent by the prompt reading: 140 in its buffers ...`.

## 2. Precise speed (`raw/speed/`)

`inkwell matrix <NV> q8 32768`: 32,768 corpus tokens of prompt, then 128 decode steps. In this context 392 experts
are in RAM (1.64 GiB), 103 elastic places; B lends 140 more. The B-A difference was under 2%, so A and B ran twice.

| run | prompt tok/s | decode tok/s | experts copied to VRAM | MB copied | VRAM GiB |
|---|---|---|---|---|---|
| A | 1315.1 | 61.57 | 254 | 1138 | 15.42 |
| A, repeat | 1315.9 | 61.49 | 259 | 1160 | 15.42 |
| B | 1316.2 | 61.98 | 131 | 587 | 15.45 |
| B, repeat | 1315.7 | 61.52 | 161 | 721 | 15.45 |
| B, `INKWELL_NO_LOAN=1` | 1314.6 | 61.52 | 256 | 1147 | 15.42 |

The loan halves the experts copied over PCIe during this run (131-161 vs 254-259); decode is +0.7% and +0.05%, inside
the run-to-run spread. With the loan off, B behaves as A.

## 3. Resume, precise, B (`raw/resume/B_precise/`)

`scripts/resume.py B precise` (as in the step-1 measurement: code-16k, 15,013 prompt tokens, 128 tokens, greedy,
`INKWELL_NO_SPLITK=1`, precise default context 65536, `INKWELL_ELASTIC_LOG=1`). The loan is on (140 places) and is
refilled after every prompt (9 x "filled 140, 627 MB copied" in the server logs).

| comparison | result |
|---|---|
| a1 cold vs a1r same server (VRAM) | identical |
| a1 vs b after restart (disk) | identical |
| a2 vs c after suspension to disk (s1, s2) | identical |
| dref vs d (checkpoint in RAM) | identical |
| a1 vs a2, a1 vs dref (cold vs cold) | identical |
| each of the 9 answers vs the same case of main's code (`../2026-12-21_ckpt-ring/raw/resume/B_precise`, 618652e: same `src/` as 2f2a9f0) | 9/9 identical |

Times: cold 13.69-13.75 s, resumed 2.36-2.57 s, a1r 4.12 s, dsw 4.01 s.

## 4. Six short turns in one conversation (`raw/turns/`)

`scripts/turns.py`: `serve --mode precise --kv q8 --ctx-precise 65536 --kv-cache-gb 0`, `INKWELL_ELASTIC_LOG=1`,
one conversation, 6 user turns of 96-373 prompt tokens (96 at the first turn, then 34-87 new per turn), `max_tokens` 200, greedy. Ran twice:
default, and with `INKWELL_NO_SPLITK=1` (repeatable, so the answers can be compared).

Per turn, B prints `retired 140 (now 0 in use), 0 MB copied` before the prompt and `filled 140 (now 140 in use),
627 MB copied` after it, at all 6 turns. A prints only the elastic places (retired 32 at the first turn).

| run | turn | 1 | 2 | 3 | 4 | 5 | 6 | sum s |
|---|---|---|---|---|---|---|---|---|
| A | decode tok/s | 72.20 | 74.57 | 74.41 | 74.56 | 73.98 | 73.62 | |
| B | decode tok/s | 72.53 | 73.05 | 73.26 | 73.56 | 73.32 | 73.27 | |
| A | seconds | 2.97 | 2.91 | 2.92 | 2.89 | 2.92 | 2.94 | 17.55 |
| B | seconds | 2.96 | 3.00 | 2.95 | 2.95 | 2.94 | 2.96 | 17.76 |
| A, no split-K | decode tok/s | 72.20 | 74.65 | 73.90 | 74.74 | 73.99 | 73.59 | |
| B, no split-K | decode tok/s | 72.33 | 73.01 | 73.04 | 73.50 | 73.28 | 73.21 | |
| A, no split-K | seconds | 2.99 | 2.93 | 2.96 | 2.91 | 2.94 | 2.96 | 17.69 |
| B, no split-K | seconds | 2.99 | 3.03 | 2.99 | 2.96 | 2.97 | 2.97 | 17.91 |

Mean decode, turns 2-6: A 74.23, B 73.29 (-1.3%); without split-K A 74.17, B 73.21 (-1.3%). Whole conversation
+1.2% time in both pairs. Prompt tok/s of these short prompts varies 142-476 in both versions (in the timings,
prompt and decode only; tables in `turns.jsonl`). Without split-K the 6 answers of A and B are identical; with
split-K they diverge inside the first answer (char 441), as the split-K path does between any two runs.

So on short turns the 627 MB refill at every request costs about 1% of decode speed here; on the long prompt of step 2
it does not show. One run per version: this is a small difference, measured twice (with and without split-K).

## 5. Larger prompt chunk, B (`raw/speed/B_pt*`)

| `INKWELL_PT` | experts in RAM | lent places | prompt tok/s | decode tok/s | experts copied | MB copied |
|---|---|---|---|---|---|---|
| 512 (default; two runs of step 2) | 392 (1.64 GiB) | 140 | 1316.2 / 1315.7 | 61.98 / 61.52 | 131 / 161 | 587 / 721 |
| 1024 | 490 (2.04 GiB) | 223 | 1565.2 | 60.51 | 177 | 793 |
| 2048 | 688 (2.87 GiB) | 389 | 1585.5 | 58.89 | 189 | 847 |

Larger chunks read the prompt 19-20% faster but put more experts in RAM, and the larger loan does not make up for
it: decode is 2.3% and 4.6% slower than at 512.

## 6. Fast IQ3 (`raw/speed/*fast*`, `raw/ctxauto/`)

| run | prompt tok/s | decode tok/s | VRAM GiB | weights in RAM GiB |
|---|---|---|---|---|
| A, matrix 32K mix | 1892.2 | 70.36 | 14.51 | 0.24 |
| B, matrix 32K mix | 1890.2 | 70.34 | 14.51 | 0.24 |

No experts in RAM, so B prints no loan line. `serve --ctx auto` (fast): 262144 tokens in A and B.
`serve --mode precise --kv q8 --ctx-precise auto`: 65536 tokens in A and B, same 515 experts in RAM and 221 elastic
places; B adds the 140 lent places.

## Files

`scripts/`: `common.sh` (paths, `guard`, `clean_env`), `check.sh` (step 1), `all.sh` (steps 2-6: `speed speed2 turns
resume pt fast ctxauto turns_ns`), `resume.py` (copied from the step-1 measurement, paths changed), `turns.py`
(step 4), `check_tokens.txt`, `compare.py`. `raw/`: outputs, server logs, `run.log` with the start/end of every run.
