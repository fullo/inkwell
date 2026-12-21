# 0.8.2 release: control measurement (2026-12-21)

Binary built from `origin/claude/release-0.8.2` 2b24459 (engine code = main 243de74, the release commit only changes
the version, CHANGELOG and docs), in a clean worktree `F:\Claude\wt-rel082`, with
`CARGO_TARGET_DIR=F:\claude\b-rel082 cargo build --release` (new build folder). `inkwell --version` = `inkwell 0.8.2`.

- md5 `d4e294fec0d54e38bfefa9a99ff321b3`
- sha256 `7a6ac943b33cee51832789a4f37f9e17cec8ba18de5a40bcf5d65e83f38ae970`

TELETRAN-1 (RTX 5060 Ti 16 GB), one heavy process at a time (guard in `scripts/common.sh`, 1.3-1.4 GB of VRAM held by
the desktop before each run), every `INKWELL_*` variable unset before each run (`clean_env`), split-K on (default).
The settings and commands are those of [2026-12-21_splitk](../2026-12-21_splitk/results.md): `scripts/` holds the
pieces of its scripts used here, with only the binary and folders changed. Raw output in `raw/`
(`raw/summary.txt` = `python scripts/summary.py raw`, `raw/run.log` = times and VRAM before each run).

```
bash scripts/all.sh check speed
```

## Checks, precise file

Official NVFP4, KV q8, `INKWELL_CTX=65536`, 82-token prompt (`scripts/check_tokens.txt`), 32 steps,
`--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`.

| run | gpu-check | pcheck | verdict |
|---|---|---|---|
| r1 | max KL 0.04211, mean 0.00305, 110/114 (96.5%) | max KL 0.02380, mean 0.00315, 33/33 (100%) | PASS, PASS |
| r2 | identical byte for byte to r1 | identical byte for byte to r1 | PASS, PASS |

The outputs are also identical byte for byte to those of B (claude/splitk-deterministic 6ac1e06) in
2026-12-21_splitk.

## Speed (`inkwell matrix`, 32K, KV q8)

| file | run | prompt tok/s | gen tok/s |
|---|---|---|---|
| precise | r1 | 1308.9 | 61.02 |
| precise | r2 | 1310.8 | 61.02 |
| IQ3 | r1 | 1886.3 | 68.16 |

References from 2026-12-21_splitk: precise 1311/61.0 (6ac1e06), 1315/61.5 (main 9ca5195, before the split-K in a
fixed order); IQ3 1886/68.2.

The release matches 6ac1e06: generation in precise mode stays at 61.0 tok/s, it did not go back to ~61.5. That is
expected: the engine code of the release is that of step 3, merged as #122. The only engine difference between
6ac1e06 and 243de74 is in `src/prefill.rs`: the split-K partials now live in the `pacc` buffer of the attention instead
of a separate 6 MB buffer (`skp`). That change does not alter the sums (the check outputs are identical to 6ac1e06) and
does not bring back the -0.8% of precise generation measured in step 3. IQ3 is unchanged.

## Is the precise generation drop a cost or the text?

Question: is the -0.8% of precise generation at 32K (61.5 -> 61.0 tok/s, main 9ca5195 -> 0.8.2) a cost of the
split-K code in a fixed order, or does it come from the generated text? Hint: `expert_cache[0]` in the matrix JSON is
290 for 0.8.2 against 248-266 for 9ca5195.

A = main 9ca5195, built for this in a new worktree `F:\Claude\wt-a9ca` into `F:\claude\b-a9ca`
(`inkwell 0.8.1`, md5 `48b623dff0f328496a9dae79c00add49`). B = the 0.8.2 release binary above. Precise file (official
NVFP4), KV q8, same `matrix` call as `all.sh` (`scripts/gen-origin.sh`), every `INKWELL_*` unset before each run, one
heavy run at a time. Raw output in `raw/gen-origin/` (`*.out`, `*.err`, `run.log`).

`expert_cache` = [experts copied into VRAM, picks, bytes copied], counted over the prompt and the 128 generated
tokens. The 32K rows of A come from 2026-12-21_splitk (`A_precise_q8_32768_r1/r2`), those of B from the table above.

| run | ctx | prompt tok/s | gen tok/s | gen ms/token | experts copied | bytes copied |
|---|---|---|---|---|---|---|
| A | 16384 | 1401.1 | 63.63 | 15.715 | 335 | 1500456960 |
| B | 16384 | 1394.6 | 63.36 | 15.783 | 354 | 1585557504 |
| A | 24576 | 1355.8 | 65.09 | 15.364 | 131 | 586745856 |
| B | 24576 | 1351.0 | 61.22 | 16.333 | 389 | 1742321664 |
| A r1 (splitk) | 32768 | 1314.9 | 61.39 | 16.288 | 266 | 1191407616 |
| A r2 (splitk) | 32768 | 1315.1 | 61.66 | 16.218 | 248 | 1110786048 |
| A, `INKWELL_NO_SPLITK=1` | 32768 | 1233.7 | 61.48 | 16.266 | 261 | 1169012736 |
| B r1 | 32768 | 1308.9 | 61.02 | 16.387 | 290 | 1298903040 |
| B r2 | 32768 | 1310.8 | 61.02 | 16.389 | 290 | 1298903040 |
| A | 49152 | 1227.0 | 57.17 | 17.490 | 400 | 1791590400 |
| B | 49152 | 1222.8 | 57.22 | 17.477 | 396 | 1773674496 |

`dbench` at 32768 (prompt, then 24 blocks of 32 generated tokens; ms/token of the fastest and the median block):

| run | min ms/token | median ms/token | tok/s (min / median) |
|---|---|---|---|
| A | 15.342 | 15.511 | 65.2 / 64.5 |
| B | 15.322 | 15.408 | 65.3 / 64.9 |

What it shows:

- Generation follows the experts copied from RAM, not the binary. Where A and B copy about the same amount (49152:
  400 and 396 experts), they generate at the same speed (57.17 and 57.22). Where B copies more (24576: 389 against
  131), B is slower (61.22 against 65.09). At 16384 and 32768 the gap is small and so is the difference in copies.
- Across the pairs, the extra time per token is close to 0.1 ms for each extra 128 MB copied (24576: +0.97 ms for
  +1156 MB; 32768, B against A r1: +0.10 ms for +107 MB; 16384: +0.07 ms for +85 MB).
- A with `INKWELL_NO_SPLITK=1` (repeatable sums, but not the same sums as B, so another generated text) copies 261
  experts and generates at 61.48 tok/s, like A with split-K on. Its prompt is slower (1233.7 tok/s), as expected
  without split-K.
- On `dbench`, which generates 768 tokens, B is not slower than A: the fastest block is 15.32 ms against 15.34 ms,
  the median 15.41 ms against 15.51 ms.

Answer: the -0.8% at 32K is the text, not a cost of the code. The split-K sums in a fixed order change the generated
tokens. Other tokens pick other experts, and the GPU cache of the experts copies more of them from RAM (290 against
248-266 at 32K). Prompt reading of B stays 0.3-0.5% under A at every context (1394.6 against 1401.1 at 16384,
1222.8 against 1227.0 at 49152). That is a small real cost, within the 1% tolerance used in 2026-12-21_splitk.
