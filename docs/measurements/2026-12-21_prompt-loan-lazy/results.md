# 0.8.2 step 2b: lent places start empty, filled by the expert cache on its misses (2026-12-21, TELETRAN-1)

A = main 2f2a9f0 (same binary as `../2026-12-21_prompt-loan`, hash checked), B = branch `claude/prompt-loan` 2b07ca9
(code 6e6dda8): the 140 lent places open empty at every answer and the LRU expert cache fills them on its misses
(one-way copy). `INKWELL_LOAN_FILL=1` in B = the version measured before (ed41a78: 627 MB copied at every turn).
RTX 5060 Ti 16 GB, driver 621.47; hashes in `env.json`. One heavy GPU process at a time (`guard`), every `INKWELL_*`
cleared before each run. Desktop VRAM before each run: 1411-1482 MiB. Precise = NVFP4 file. Scripts in `scripts/`
(those of `../2026-12-21_prompt-loan`, paths changed; `all.sh` stages changed; `summary.py` prints the tables).
Every number below was measured in this run.

## Summary

| step | result |
|---|---|
| 1. tests, numerics | `cargo test --release` in B: 93 passed, 1 ignored. gpu-check, pcheck, pcheck `INKWELL_NO_SPLITK=1` (precise, q8, `INKWELL_CTX=65536`): 6/6 PASS. gpu-check and pcheck without split-K: A and B files identical |
| 2. six short turns | conversation time A 17.45 s, B 18.20 s (+4.3%), B `LOAN_FILL=1` 17.70 s (+1.4%); without split-K 17.69 / 18.34 (+3.7%) / 17.88 (+1.1%). B brings 138-200 experts from RAM per turn (turns 2-6, both runs), A 45-109 |
| 3. matrix 32K q8 | decode A 60.79 / 61.18, B 62.62 / 62.89 tok/s (+2.9% on the means); prompt 1315-1317 in all; experts copied A 308 / 281, B 213 / 193 |
| 4. B `INKWELL_PT=1024` | matrix: prompt 1566.6 / 1565.8 (+19% vs B at 512), decode 62.76 / 62.53; six turns 18.59 s (B at 512: 18.20 s) |
| 5. resume, B | 9/9 answers identical to the cold one, and to the same case of the ed41a78 run |

## 1. Tests, gpu-check, pcheck (`raw/cargo-test-B.txt`, `raw/check/`)

| check | A | B | A vs B |
|---|---|---|---|
| gpu-check | PASS | PASS | identical files |
| pcheck (max KL / mean KL / agreement) | PASS, 0.01021 / 0.00246 / 33/33 | PASS, 0.01176 / 0.00240 / 32/33 | differ (split-K is not repeatable) |
| pcheck, `INKWELL_NO_SPLITK=1` | PASS | PASS | identical files |

B's log: `expert places lent by the prompt reading: 140 in its buffers`; 515 experts in RAM, 221 elastic places.

## 2. Six short turns, precise q8, ctx 65536 (`raw/turns/`)

`scripts/turns.py` as before (6 user turns, 96-309 prompt tokens, 200 tokens each, greedy, `INKWELL_ELASTIC_LOG=1`).
In B the log prints per turn `retired 140 ... 0 MB copied` and `filled 140 (now 140 in use), 0 MB copied`; with
`INKWELL_LOAN_FILL=1` `filled 140 ..., 627 MB copied` (as ed41a78).

| run | turn | 1 | 2 | 3 | 4 | 5 | 6 | sum s |
|---|---|---|---|---|---|---|---|---|
| A | decode tok/s | 72.43 | 74.40 | 74.47 | 74.67 | 74.31 | 74.17 | |
| B | decode tok/s | 73.63 | 73.97 | 73.40 | 73.82 | 73.51 | 73.40 | |
| B `LOAN_FILL=1` | decode tok/s | 72.56 | 73.22 | 73.47 | 73.74 | 73.32 | 73.15 | |
| A | seconds | 2.96 | 2.91 | 2.89 | 2.88 | 2.90 | 2.91 | 17.45 |
| B | seconds | 2.92 | 3.05 | 3.07 | 3.05 | 3.04 | 3.07 | 18.20 |
| B `LOAN_FILL=1` | seconds | 2.96 | 2.99 | 2.94 | 2.92 | 2.94 | 2.95 | 17.70 |
| A | experts from RAM | 305 | 102 | 86 | 57 | 63 | 50 | |
| B | experts from RAM | 207 | 164 | 190 | 147 | 157 | 143 | |
| B `LOAN_FILL=1` | experts from RAM | 183 | 95 | 72 | 28 | 32 | 33 | |
| A, no split-K | decode tok/s | 72.19 | 74.45 | 73.95 | 74.73 | 74.01 | 73.59 | |
| B, no split-K | decode tok/s | 73.66 | 74.13 | 73.56 | 73.92 | 73.59 | 73.62 | |
| B `LOAN_FILL=1`, no split-K | decode tok/s | 72.47 | 73.18 | 73.32 | 73.62 | 73.37 | 73.38 | |
| A, no split-K | seconds | 2.99 | 2.94 | 2.96 | 2.91 | 2.93 | 2.96 | 17.69 |
| B, no split-K | seconds | 2.94 | 3.07 | 3.10 | 3.08 | 3.08 | 3.07 | 18.34 |
| B `LOAN_FILL=1`, no split-K | seconds | 2.99 | 3.02 | 2.98 | 2.96 | 2.97 | 2.96 | 17.88 |
| A, no split-K | experts from RAM | 312 | 78 | 109 | 45 | 81 | 90 | |
| B, no split-K | experts from RAM | 208 | 160 | 200 | 150 | 162 | 138 | |
| B `LOAN_FILL=1`, no split-K | experts from RAM | 186 | 97 | 85 | 38 | 36 | 22 | |

"experts from RAM" = the `expert cache: N experts brought from RAM in 200 tokens` line of each turn.
Mean decode, turns 2-6: A 74.40, B 73.62 (-1.0%), B `LOAN_FILL=1` 73.38 (-1.4%); without split-K A 74.15,
B 73.77 (-0.5%), B `LOAN_FILL=1` 73.37 (-1.1%). Prompt tok/s of turns 2-6 (`turns.jsonl`): A 170-250, B 106-143,
B `LOAN_FILL=1` 162-242. Without split-K the 6 answers of A, B and B `LOAN_FILL=1` are identical; with split-K
A and B part at char 163 of the conversation.

So on short turns B's time is higher than A's (+3.7 / +4.3%) and higher than the full refill (+2.6 / +2.8% vs
`LOAN_FILL=1`): B brings 2-4x more experts from RAM per turn than A from turn 2 on, and its short prompts read slower.

## 3. Precise speed, matrix 32K q8 (`raw/speed/`)

`inkwell matrix <NV> q8 32768`: 392 experts in RAM (1.64 GiB), 103 elastic places, B lends 140 more.

| run | prompt tok/s | decode tok/s | experts copied to VRAM | MB copied | VRAM GiB |
|---|---|---|---|---|---|
| A | 1315.3 | 60.79 | 308 | 1380 | 15.42 |
| A, repeat | 1314.6 | 61.18 | 281 | 1259 | 15.42 |
| B | 1316.7 | 62.62 | 213 | 954 | 15.45 |
| B, repeat | 1315.8 | 62.89 | 193 | 864 | 15.45 |

Mean decode A 60.99, B 62.76 (+2.9%); experts copied -31%.

## 4. B with `INKWELL_PT=1024` (`raw/speed/B_pt1024*`, `raw/turns/B_pt1024`)

With chunk 1024, 490 experts go to RAM (2.04 GiB) instead of 392.

| run | prompt tok/s | decode tok/s | experts copied | MB copied |
|---|---|---|---|---|
| B, PT 1024 | 1566.6 | 62.76 | 226 | 1012 |
| B, PT 1024, repeat | 1565.8 | 62.53 | 241 | 1079 |
| A, PT 512 (step 3, mean of 2) | 1315.0 | 60.99 | 295 | 1320 |

Six turns, B PT 1024 (one run): decode 73.37 / 73.27 / 72.92 / 73.35 / 72.82 / 72.80, seconds 2.95 / 3.12 / 3.15 /
3.13 / 3.12 / 3.12, sum 18.59 s (A at 512: 17.45 s, +6.5%); experts from RAM per turn 209-262.

## 5. Resume, precise, B (`raw/resume/B_precise/`)

`scripts/resume.py B precise` (code-16k, 15,013 prompt tokens, 128 tokens, greedy, `INKWELL_NO_SPLITK=1`,
`INKWELL_ELASTIC_LOG=1`). Server logs: 9 x `filled 140 ..., 0 MB copied`.

| comparison | result |
|---|---|
| a1 cold vs a1r same server (VRAM) | identical |
| a1 vs b after restart (disk) | identical |
| a2 vs c after suspension to disk | identical |
| dref vs d (checkpoint in RAM) | identical |
| a1 vs a2 (cold vs cold) | identical |
| each of the 9 answers vs the same case of `../2026-12-21_prompt-loan` (ed41a78) | 9/9 identical |

Times: cold 13.63-13.74 s, resumed 2.29-2.67 s, a1r 4.18 s, dsw 3.95 s.
