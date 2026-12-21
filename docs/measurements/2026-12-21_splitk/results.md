# 0.8.2 step 3: split-K sums in a fixed order (2026-12-21)

A = main 9ca5195, binary `F:\claude\b-loan2` (built from d579b29: same engine code as 9ca5195, only docs differ;
`cargo build --release` in that worktree was a no-op, 0.17 s). B = claude/splitk-deterministic 6ac1e06, binary
`F:\claude\b-splitk`. TELETRAN-1 (RTX 5060 Ti 16 GB), one heavy process at a time, no `INKWELL_*` set (clean_env),
split-K on (default). Scripts in `scripts/`, raw output in `raw/` (`raw/summary.txt` = `summary.py raw`).

## Tests

`cargo test --release` in B: 95 passed, 0 failed, 1 ignored (`raw/cargo_test.txt`).

## Repeatability and checks

Precise file (official NVFP4), KV q8, `INKWELL_CTX=65536`, 82-token prompt, 32 steps,
`--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`.

| run | gpu-check | pcheck max KL | pcheck mean KL | pcheck top-1 | verdict |
|---|---|---|---|---|---|
| A r1 | max KL 0.04211, mean 0.00305, 110/114 (96.5%) | 0.01392 | 0.00261 | 32/33 (97.0%) | PASS, PASS |
| A r2 | same file as A r1 | 0.01738 | 0.00210 | 32/33 (97.0%) | PASS, PASS |
| B r1 | same file as A r1 | 0.02380 | 0.00315 | 33/33 (100%) | PASS, PASS |
| B r2 | same file as B r1 | same file as B r1 | | | PASS, PASS |

- B: r1 and r2 identical byte for byte for both gpu-check and pcheck.
- A: pcheck r1 and r2 differ (as expected with atomicAdd); gpu-check identical (A r1 = A r2 = B).

Fast file (UD-IQ3_XXS), KV q8, default context of the checks, B only, run without thresholds (no verdict line printed):

| run | gpu-check | pcheck |
|---|---|---|
| B r1 | max KL 0.10811, mean 0.00741, 113/114 (99.1%) | max KL 0.01665, mean 0.00472, 31/33 (93.9%) |
| B r2 | identical byte for byte | identical byte for byte |

## Speed (`inkwell matrix`, 32K, KV q8)

| file | run | A prompt tok/s | B prompt tok/s | A gen tok/s | B gen tok/s |
|---|---|---|---|---|---|
| precise | r1 | 1314.9 | 1311.4 | 61.39 | 61.02 |
| precise | r2 | 1315.1 | 1310.5 | 61.66 | 61.04 |
| IQ3 | r1 | 1887.4 | 1886.1 | 68.19 | 68.16 |
| IQ3 | r2 | 1887.5 | 1885.4 | 68.18 | 68.18 |

Prompt reading of B: -0.3% (precise), -0.1% (IQ3); under 1%, so no repeat. Generation, precise: -0.8%.

## Six short turns (precise, KV q8, ctx 65536, greedy, `scripts/turns.py`)

| run | prompt tok/s per turn | gen tok/s per turn |
|---|---|---|
| A r1 | 477.9 198.2 208.6 245.5 165.5 182.8 | 72.2 74.9 74.2 74.6 74.0 73.9 |
| B r1 | 477.8 190.8 267.2 255.5 174.9 197.2 | 72.1 74.5 74.0 74.6 73.9 73.9 |
| B r2 | 477.3 189.7 267.5 253.9 174.7 196.9 | 72.2 74.7 74.2 74.6 73.7 73.9 |

B r1 and B r2: all 6 answers identical. A and B: all 6 differ (different order of the sums).

## Resumes (`scripts/resume.py B precise`, split-K on)

| case | against | cached tokens | text |
|---|---|---|---|
| a1r (same server) | a1 | 14978 | same |
| b (after restart, from disk) | a1 | 14978 | same |
| a2 (cold, session s1) | a1 | 0 | same |
| c (s1 resumed after s2) | a1 | 14978 | same |
| d (cache_control checkpoint) | dref | 14978 | same |
