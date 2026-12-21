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
