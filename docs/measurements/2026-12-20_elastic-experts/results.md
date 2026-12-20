# Elastic expert places, 2026-12-20

TELETRAN-1, RTX 5060 Ti 16 GB (PCIe Gen4 x8), driver 621.47, Windows 11, only the desktop on the GPU (748 MiB in use
before every run, `raw/run.log`). Official NVFP4 precise file (`aab292a2…`). One binary for both columns: commit
`0a17dc0` (the change on top of main `3481971`), built with `cargo build --release`; "off" is the same binary with
`INKWELL_NO_ELASTIC=1`. Every number below comes from the files named next to it.

## What changed

The idea comes from Strata ([the comparison of the same day](../2026-12-20_strata/results.md), section 5, point 3):
when the card is full, Strata lends the memory the KV cache has not reached yet to the experts. Inkwell reserves the KV
for the whole context at start, so with 128K or 262K reserved and a short conversation most of that memory sat empty
while hundreds of experts were read from RAM.

Now, when experts are in RAM, the large KV streams past the conversation hold **elastic places** of the GPU expert
cache (`src/kernels15.cu`, `src/gpu.rs`):

- At load they are carved from the end of the streams (the farthest positions first, at most one per expert in RAM)
  and filled with the most used experts in RAM.
- An expert in an elastic place keeps its place in RAM: filling one is a copy one way, and leaving one moves no bytes,
  the address tables point at RAM again.
- Before the KV grows within 4,096 tokens of a place, the place leaves (8,192 tokens more at a time) and is cleared.
  When a shorter conversation starts, the places past it come back, filled again.
- In generation the expert cache also uses them: a miss can go to an empty or old elastic place (a one-way copy).

The weights, the KV and the kernels that compute are the same: only where an expert is read from changes. Not with an
f16 KV (expert bytes read as f16 past the position could be NaN). `INKWELL_NO_ELASTIC=1` turns it off,
`INKWELL_ELASTIC_LOG=1` prints every change.

| reserved context, KV | experts in RAM | elastic places at start |
|---|---|---|
| 32K, q8 | 388 | 98 |
| 32K, q4 | 328 | 45 |
| 128K, q8 | 770 | 461 |
| 128K, q4 | 530 | 226 |
| 262K, q8 | 1,279 | 935 |
| 262K, q4 | 800 | 466 |

(From the `weights in RAM` and `elastic expert places` lines of `raw/*-on.log`.)

## 1. Quality (`quality/`)

`inkwell ppl` on 32,768 tokens of llama.cpp v1.1.0 sources against the UD-Q8_K_XL reference (`ref_q8xl_32k.bin`), the
fixed corpus of the other measurements. The context is 32K, so the elastic places leave one batch after the other
while the text is read (`quality/ppl-q8-on.log`: 103 at start, 0 at the end).

| KV | runs | top-1 agreement, off | top-1 agreement, on | mean ΔNLL, off | mean ΔNLL, on |
|---|---|---|---|---|---|
| q8 | 5 + 5 | 97.24% – 97.43% | 97.28% – 97.38% | +0.00112 – +0.00148 (mean +0.00130) | +0.00059 – +0.00182 (mean +0.00136) |
| q4 | 1 + 1 | 96.80% | 96.88% | +0.00210 | +0.00170 |

The q8 runs are `ppl-q8-{off,on}.log`, `-r2`, `-r3` and `save-{off,on}-{a,b}.log`. The spread between two runs of the
same build is larger than the difference between off and on. The text at temperature 0 also differs between two runs
with the same setting (already seen in 0.7: `raw/short.jsonl.answers`), so it does not tell the two apart.

## 2. Speed (`raw/*.jsonl`)

`scripts/client.py`, the public requests of the [Strata comparison](../2026-12-20_strata/requests), temperature 0,
the server's own timings in tokens/s, prompt / generation. Off and on alternate, a fresh server for each.

### 32K reserved (`raw/short.jsonl`, 2 runs each, median and range)

| KV | requests | off | on |
|---|---|---|---|
| q8 | 6 short (1,946 – 4,752 tokens) | 1,348 / 69.0 (1,164–1,430 / 68.0–69.7) | 1,429 / 69.7 (1,208–1,476 / 67.5–70.5) |
| q8 | code-32k (30,005 tokens) | 1,390 / 60.5 | 1,407 / 60.9 |
| q4 | 6 short | 1,422 / 70.0 (1,186–1,475 / 62.3–70.8) | 1,448 / 70.4 (1,223–1,491 / 69.2–70.7) |
| q4 | code-32k | 1,409 / 64.1 | 1,427 / 64.4 |

### 262K reserved, one conversation after the other (`raw/max.jsonl`, 1 run)

| KV | request (tokens) | off | on |
|---|---|---|---|
| q8 | e-table-reasoning (2,115) | 483 / 57.8 | 1,389 / 70.2 |
| q8 | a-python-review (4,752) | 381 / 46.7 | 1,418 / 69.2 |
| q8 | code-32k (30,005) | 382 / 46.1 | 1,374 / 60.8 |
| q8 | public-long (99,206) | 318 / 41.0 | 1,031 / 50.7 |
| q8 | e-table-reasoning, after the long one | 303 / 58.0 | 1,293 / 69.6 |
| q8 | a-python-review, after the long one | 384 / 50.1 | 1,385 / 68.9 |
| q4 | e-table-reasoning | 858 / 64.0 | 1,417 / 70.8 |
| q4 | a-python-review | 726 / 63.4 | 1,428 / 70.1 |
| q4 | code-32k | 756 / 54.8 | 1,374 / 64.5 |
| q4 | public-long | 678 / 53.8 | 1,164 / 57.8 |
| q4 | e-table-reasoning, after the long one | 636 / 64.7 | 1,344 / 70.4 |
| q4 | a-python-review, after the long one | 804 / 62.2 | 1,419 / 69.7 |

### 128K reserved (`raw/long.jsonl`, 1 run)

| KV | request (tokens) | off | on |
|---|---|---|---|
| q8 | public-long (99,206) | 847 / 49.3 | 1,046 / 50.8 |
| q8 | code-128k (120,014) | 584 / 43.7 | 999 / 45.4 |
| q8 | e-table-reasoning, after them | 744 / 65.1 | 1,297 / 69.9 |
| q4 | public-long | 1,089 / 58.3 | 1,167 / 58.2 |
| q4 | code-128k | 1,087 / 51.8 | 1,134 / 52.1 |
| q4 | e-table-reasoning, after them | 1,166 / 68.3 | 1,356 / 70.2 |

With a large reserved context a short request now runs about as fast as with 32K reserved. A long prompt also gains,
because the places leave only as its KV grows. The one row that did not gain is the 99K book with q4 at 128K, where
generation went from 58.3 to 58.2 tokens/s; no row lost more than that.

## 3. Checks before 0.8.1 (`checks/`)

Binary of commit `2920dbd` (this branch, rebased on main `4d47fb2` with the LoRA of #113-#115; built from the same
tree as the local commit `54373c1`), 2026-12-20 evening.

- **gpu-check and pcheck** (`checks/check.sh`): the 82-token prompt and 32 steps of the 0.8 measurements, limits
  `--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`, precise and fast files, KV q8 and mix, each
  three ways: the usual 4,096-token context; 65,536 tokens with 3 GB of experts forced to RAM (`INKWELL_HOST_GB=3`)
  and the elastic places on (221 places for precise q8, 109 for precise mix); the same with `INKWELL_NO_ELASTIC=1`.
  24 of 24 PASS (`checks/run.log`). gpu-check, which generates token by token through the expert cache, gives the same
  digits in the three ways for each file: precise max KL 0.04211, mean 0.00305, 110/114 agreement; fast 0.10811,
  0.00741, 113/114. pcheck (prompt chunks) varies from run to run within the limits (worst: fast mix at 4,096 tokens,
  max KL 0.167, 30/33).
- **Default server** (`checks/fast.sh`, `checks/fast.jsonl`): `inkwell serve` with no options (fast file, 204,800
  tokens, mixed KV) keeps every fast weight on the card, so the elastic places take no part: e-table-reasoning
  1,785 / 75.6 off and 1,791 / 75.8 on, code-32k 1,706 / 70.4 and 1,703 / 70.6 (2 runs each). The precise mode it
  loads next to it gets 109 elastic places at 65,536 tokens.
- **Console** (`checks/console/`, the script of the 0.7.2 check with the model as a second argument): console closed,
  open in cumulative mode, open in token-by-token mode, fast and precise. Short prompt, generation in tokens/s: fast
  76.5 / 75.2 (−1.6%) / 72.7 (−5.0%); precise 72.4 / 71.2 (−1.7%) / 69.0 (−4.8%). Telemetry answered every poll, the
  routing had 48 rows and the top-5 alternatives came with every token in token-by-token mode.
- **Inkpen**: `npm test` (45 pass) and the five mock e2e runs pass; `pi -p` with `inkwell/inkling-2-mini-fast` and
  `inkwell/inkling-2-mini-precise` read a file of a project and answered correctly.

## 4. Not measured

- The f16 KV (elastic places off there) and the `mix` KV.
- Speculative decoding (off by default) and the resume of a conversation from the disk cache with elastic places.
- A server that switches between several named sessions.

## Files

- `scripts/run_c.sh` (quality, then 32K, 262K and 128K), `scripts/rep_ppl.sh` (two more q8 quality runs per side),
  `scripts/serve.sh`, `scripts/stop.sh` (stops only the server it started), `scripts/client.py`. The requests are in
  `../2026-12-20_strata/requests`.
- `raw/`: the server logs (`INKWELL_ELASTIC_LOG=1`: every place filled and retired), `run.log`, the records and the
  answers.
- `quality/`: the `inkwell ppl` logs. The four `save-*` runs were run by hand with the same command and `--save`.
