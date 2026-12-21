# 0.8.2 step 2c: short chunks keep the lent places (2026-12-21, TELETRAN-1)

A = main 2f2a9f0 (same binary as `../2026-12-21_prompt-loan-lazy`, hash checked), B = branch `claude/prompt-loan`
40b5e5e: prompt chunks up to 256 tokens (`INKWELL_LOAN_SMALL`) use small buffers of their own and do not give back
the places lent in the chunk-buffer block; those in the staging buffers go back only before chunks of 64 tokens or
more. `INKWELL_LOAN_FILL=1` in B = refill in one block instead of on the cache misses.
RTX 5060 Ti 16 GB, driver 621.47; hashes in `env.json`. One heavy GPU process at a time (`guard`), every `INKWELL_*`
cleared before each run. Desktop VRAM before each run: 1403-1418 MiB. Precise = NVFP4 file. Scripts in `scripts/`
(those of `../2026-12-21_prompt-loan-lazy`, paths changed; `summary.py` and `compare.py` print the tables).
Every number below was measured in this run (10:28-11:00 UTC).

## Summary

| step | result |
|---|---|
| 1. tests, numerics | `cargo test --release` in B: 93 passed, 1 ignored. gpu-check, pcheck, pcheck `INKWELL_NO_SPLITK=1` (precise, q8, `INKWELL_CTX=65536`): 6/6 PASS. gpu-check and pcheck without split-K: A and B files identical |
| 2. six short turns | conversation time A 17.49 s, B 17.23 s (-1.5%), B `LOAN_FILL=1` 17.17 s (-1.8%); without split-K 17.71 / 17.38 (-1.9%) / 17.38 (-1.9%). Experts from RAM, turns 2-6: A 35-109, B 22-75, B `LOAN_FILL=1` 23-72 |
| 3. matrix 32K q8 | decode A 61.52 / 61.60, B 62.79 / 62.46 tok/s (+1.7% on the means); prompt A 1316.6 / 1314.3, B 1263.5 / 1262.6 (-4.0%); experts copied A 258 / 250, B 204 / 223 |
| 4. B `INKWELL_PT=1024` | matrix: prompt 1515.7 / 1515.5, decode 62.15 / 62.23; six turns 17.33 s |
| 5. resume, B | 9/9 answers identical to the cold one's references, and to the same case of the 2b run (`../2026-12-21_prompt-loan-lazy`) |

Experts in RAM (the small buffers are set aside before placing): ctx 65536 A 515, B 557 (+42, 2.15 -> 2.32 GiB);
matrix 32K A 392, B 433 (+41, 1.64 -> 1.81 GiB); matrix 32K PT 1024 B 532 (2.22 GiB).

## 1. Tests, gpu-check, pcheck (`raw/cargo-test-B.txt`, `raw/check/`)

| check | A | B | A vs B |
|---|---|---|---|
| gpu-check | PASS | PASS | identical files |
| pcheck (max KL / mean KL / agreement) | PASS, 0.04546 / 0.00369 / 33/33 | PASS, 0.05114 / 0.00367 / 32/33 | differ (split-K is not repeatable) |
| pcheck, `INKWELL_NO_SPLITK=1` | PASS, 0.01469 / 0.00227 / 32/33 | PASS, 0.01469 / 0.00227 / 32/33 | identical files |

B's log: `expert places lent by the prompt reading: 140 in its buffers`; 557 experts in RAM (A 515), 221 elastic places.

## 2. Six short turns, precise q8, ctx 65536 (`raw/turns/`)

`scripts/turns.py` as before (6 user turns, 200 tokens each, greedy, `INKWELL_ELASTIC_LOG=1`).
Tokens read per turn (prompt − cached): 96, 44, 46, 49, 34, 40 in all runs (B with split-K: 53 at turn 6, its
conversation parts from A's at char 163). Loan lines in B, all runs: only at turn 1 (96 tokens, staged chunk):
`retired 58 (now 82 in use), 0 MB copied` then `filled 58 (now 140 in use)`, 0 MB copied (gradual) or 260 MB copied
(`LOAN_FILL=1`). Turns 2-6 (34-49 tokens): no loan line, the 140 places stay in use.

| run | turn | 1 | 2 | 3 | 4 | 5 | 6 | sum s |
|---|---|---|---|---|---|---|---|---|
| A | decode tok/s | 72.28 | 74.70 | 74.52 | 74.93 | 74.52 | 73.72 | |
| B | decode tok/s | 73.41 | 75.06 | 74.70 | 74.97 | 74.58 | 74.52 | |
| B `LOAN_FILL=1` | decode tok/s | 73.10 | 75.11 | 74.88 | 75.09 | 74.69 | 74.44 | |
| A | seconds | 2.97 | 2.91 | 2.91 | 2.88 | 2.89 | 2.93 | 17.49 |
| B | seconds | 2.94 | 2.85 | 2.86 | 2.85 | 2.85 | 2.88 | 17.23 |
| B `LOAN_FILL=1` | seconds | 2.93 | 2.85 | 2.86 | 2.83 | 2.84 | 2.86 | 17.17 |
| A | experts from RAM | 306 | 85 | 89 | 35 | 39 | 82 | |
| B | experts from RAM | 231 | 51 | 58 | 29 | 43 | 22 | |
| B `LOAN_FILL=1` | experts from RAM | 223 | 53 | 53 | 29 | 44 | 34 | |
| A | prompt tok/s | 479 | 194 | 206 | 234 | 170 | 187 | |
| B | prompt tok/s | 450 | 235 | 251 | 271 | 201 | 279 | |
| B `LOAN_FILL=1` | prompt tok/s | 494 | 239 | 250 | 293 | 214 | 236 | |
| A, no split-K | decode tok/s | 72.03 | 74.59 | 74.15 | 74.71 | 73.93 | 73.60 | |
| B, no split-K | decode tok/s | 73.51 | 75.19 | 74.74 | 75.07 | 74.55 | 74.57 | |
| B `LOAN_FILL=1`, no split-K | decode tok/s | 72.83 | 75.07 | 74.68 | 75.07 | 74.55 | 74.66 | |
| A, no split-K | seconds | 3.02 | 2.93 | 2.95 | 2.91 | 2.94 | 2.96 | 17.71 |
| B, no split-K | seconds | 2.94 | 2.88 | 2.90 | 2.88 | 2.89 | 2.89 | 17.38 |
| B `LOAN_FILL=1`, no split-K | seconds | 2.96 | 2.88 | 2.90 | 2.87 | 2.89 | 2.88 | 17.38 |
| A, no split-K | experts from RAM | 312 | 78 | 109 | 45 | 81 | 90 | |
| B, no split-K | experts from RAM | 226 | 52 | 75 | 24 | 40 | 24 | |
| B `LOAN_FILL=1`, no split-K | experts from RAM | 226 | 52 | 72 | 24 | 43 | 23 | |
| A, no split-K | prompt tok/s | 400 | 175 | 184 | 215 | 148 | 165 | |
| B, no split-K | prompt tok/s | 448 | 204 | 211 | 234 | 170 | 199 | |
| B `LOAN_FILL=1`, no split-K | prompt tok/s | 445 | 202 | 214 | 240 | 165 | 203 | |

"experts from RAM" = the `expert cache: N experts brought from RAM in 200 tokens` line of each turn.
Mean decode, turns 2-6: A 74.48, B 74.76 (+0.4%), B `LOAN_FILL=1` 74.84 (+0.5%); without split-K A 74.20,
B 74.82 (+0.8%), B `LOAN_FILL=1` 74.81 (+0.8%). Without split-K the 6 answers of A, B and B `LOAN_FILL=1` are
identical; with split-K A and B part at char 163 of the conversation, A and B `LOAN_FILL=1` at char 271.

## 3. Precise speed, matrix 32K q8 (`raw/speed/`)

`inkwell matrix <NV> q8 32768`: 103 elastic places; A 392 experts in RAM (1.64 GiB), B 433 (1.81 GiB) and lends 223.

| run | prompt tok/s | decode tok/s | experts copied to VRAM | MB copied | VRAM GiB |
|---|---|---|---|---|---|
| A | 1316.6 | 61.52 | 258 | 1156 | 15.40 |
| A, repeat | 1314.3 | 61.60 | 250 | 1120 | 15.40 |
| B | 1263.5 | 62.79 | 204 | 914 | 15.40 |
| B, repeat | 1262.6 | 62.46 | 223 | 999 | 15.40 |

Mean decode A 61.56, B 62.63 (+1.7%); mean prompt A 1315.5, B 1263.1 (-4.0%); experts copied -16%.

## 4. B with `INKWELL_PT=1024` (`raw/speed/B_pt1024*`, `raw/turns/B_pt1024`)

With chunk 1024, 532 experts go to RAM (2.22 GiB), B lends 140.

| run | prompt tok/s | decode tok/s | experts copied | MB copied | VRAM GiB |
|---|---|---|---|---|---|
| B, PT 1024 | 1515.7 | 62.15 | 266 | 1191 | 15.43 |
| B, PT 1024, repeat | 1515.5 | 62.23 | 262 | 1173 | 15.43 |

Six turns, B PT 1024 (one run): decode 72.96 / 74.71 / 74.50 / 74.84 / 74.57 / 74.18, seconds 2.94 / 2.88 / 2.87 /
2.87 / 2.88 / 2.89, sum 17.33 s; experts from RAM per turn 248 / 67 / 56 / 28 / 25 / 33.

## 5. Resume, precise, B (`raw/resume/B_precise/`)

`scripts/resume.py B precise` (code-16k, 15,013 prompt tokens, 128 tokens, greedy, `INKWELL_NO_SPLITK=1`,
`INKWELL_ELASTIC_LOG=1`). Server logs: 5 x `retired 140 (now 0 in use)` and 5 x `filled 140 (now 140 in use)`, all
0 MB copied.

| comparison | result |
|---|---|
| a1 cold vs a1r same server (VRAM) | identical |
| a1 vs b after restart (disk) | identical |
| a2 vs c after suspension to disk | identical |
| dref vs d (checkpoint in RAM) | identical |
| a1 vs a2 (cold vs cold) | identical |
| each of the 9 answers vs the same case of `../2026-12-21_prompt-loan-lazy` (2b) | 9/9 identical |

Times: cold 14.00-14.11 s, resumed 2.29-2.59 s, a1r 4.09 s, dsw 4.02 s, sw 5.26 s.
