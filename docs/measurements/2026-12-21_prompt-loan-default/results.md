# 0.8.2 step 2: the prompt loan off by default (2026-12-21)

TELETRAN-1, RTX 5060 Ti 16 GB, driver 621.47. One heavy process at a time, every `INKWELL_*` cleared before each run
(`scripts/common.sh`: guard, clean_env). Run 11:37-12:01 UTC.

- A = main 2f2a9f0 (`F:\claude\b-main2\release\inkwell.exe`, sha256 3f06651d1994ce94…)
- B = claude/prompt-loan d579b29 (`F:\claude\b-loan2\release\inkwell.exe`, sha256 673a9a8aab7f62a6…)
- model: `Inkling-2-Mini-official-NVFP4.gguf` (precise), KV q8
- scripts: `scripts/run.sh check speed loan`, tables printed by `scripts/summary.py`; raw output in `raw/`

`cargo test --release` in B: 94 passed, 0 failed, 1 ignored.

## Checks (82-token prompt `scripts/check_tokens.txt`, 32 steps, INKWELL_CTX=65536)

| run | verdict | max KL | mean KL | argmax | chunk | experts in RAM | lent places |
|---|---|---|---|---|---|---|---|
| A gpu-check | PASS | 0.04211 | 0.00305 | 110/114 | 512 | 515 | — |
| B gpu-check | PASS | 0.04211 | 0.00305 | 110/114 | 512 | 515 | — |
| A pcheck | PASS | 0.02202 | 0.00295 | 33/33 | 512 | 515 | — |
| B pcheck | PASS | 0.04844 | 0.00412 | 33/33 | 512 | 515 | — |
| A pcheck NO_SPLITK | PASS | 0.01469 | 0.00227 | 32/33 | 512 | 515 | — |
| B pcheck NO_SPLITK | PASS | 0.01469 | 0.00227 | 32/33 | 512 | 515 | — |
| B LOAN=1 gpu-check | PASS | 0.04211 | 0.00305 | 110/114 | 1024 | 655 | 223 |
| B LOAN=1 pcheck | PASS | 0.00539 | 0.00164 | 32/33 | 1024 | 655 | 223 |
| B LOAN=1 pcheck NO_SPLITK | PASS | 0.01469 | 0.00227 | 32/33 | 1024 | 655 | 223 |

- Without split-K the A and B files are byte-identical (also B default vs B LOAN=1); gpu-check A = B byte-identical too.
  pcheck with split-K differs between runs, as before (both PASS).
- B default: no "expert places lent" line in the log, prefill chunk 512, 515 experts in RAM, as A.
- B LOAN=1: "expert places lent by the prompt reading: 223", prefill chunk 1024, 655 experts in RAM.

## Speed: `matrix` precise, q8, 32K (prompt 32,768 tokens, then 128 generated)

| run | prompt tok/s | gen tok/s | experts in RAM | chunk | lent |
|---|---|---|---|---|---|
| A r1 | 1315.7 | 61.45 | 392 | 512 | — |
| A r2 | 1316.9 | 61.54 | 392 | 512 | — |
| B r1 | 1316.0 | 61.35 | 392 | 512 | — |
| B r2 | 1317.0 | 61.61 | 392 | 512 | — |
| B LOAN=1 | 1515.5 | 61.85 | 532 | 1024 | 223 |

Default B equals A within the noise (prompt 1316-1317 both, gen 61.35-61.61). With INKWELL_LOAN=1 (one run): prompt
+15%, gen 61.85.

Not measured (out of GPU time): step 5, fast IQ3 q8 at `--ctx 204800`, B default vs LOAN=1.
