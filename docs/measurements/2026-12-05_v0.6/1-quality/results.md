# 1. Quality of every set of weights and KV format — Inkwell v0.6.0

Same top-1 token and mean ΔNLL (nats/token) against UD-Q8_K_XL with f16 KV, on the first 32,768 tokens of the fixed
corpus (llama.cpp v1.1.0 sources). One run per row; the noise band below says how far a single run can move.

| weights | mode | KV | same top-1 token | ΔNLL |
|---|---|---|---|---|
| official NVFP4 | precise | f16 | 97.28% | +0.0011 |
| official NVFP4 | precise | q8 | 97.30% | +0.0019 |
| official NVFP4 | precise | mix | 97.24% | +0.0019 |
| official NVFP4 | precise | q4 | 97.04% | +0.0024 |
| UD-IQ3_XXS | fast | f16 | 95.92% | +0.0057 |
| UD-IQ3_XXS | fast | q8 | 95.93% | +0.0056 |
| UD-IQ3_XXS | fast | mix | 95.92% | +0.0059 |
| UD-IQ3_XXS | fast | q4 | 95.87% | +0.0060 |
| UD-IQ2_XXS | ultra-fast | f16 | 92.26% | +0.0262 |
| UD-IQ2_XXS | ultra-fast | q8 | 92.28% | +0.0262 |
| UD-IQ2_XXS | ultra-fast | mix | 92.24% | +0.0267 |
| UD-IQ2_XXS | ultra-fast | q4 | 92.18% | +0.0274 |

## Noise band (UD-IQ3_XXS, q4 KV, the same ppl run 3 times)

| run | same top-1 token | ΔNLL |
|---|---|---|
| 1 | 95.80% | +0.00655 |
| 2 | 95.86% | +0.00632 |
| 3 | 95.76% | +0.00557 |
| **median (range)** | 95.80% (95.76-95.86%) | **+0.0063 (+0.0056 to +0.0066)** |

The GPU does not add numbers in a fixed order, so identical runs differ by up to about 0.001 nats/token. The q4 row
of the quality table (+0.0060) falls inside this band.

## Reading
- For UD-IQ3_XXS the four KV formats are within the noise band of each other (+0.0056 to +0.0060 against a band of
  +0.0056 to +0.0066): on this corpus the cost of the KV format cannot be told apart from run-to-run noise at 32K
  tokens. Measurement 2 (49K tokens, reference from the same model) isolates it.
- Official NVFP4 is the closest to the 8-bit reference: +0.0011 with f16 KV, a fifth of IQ3_XXS; compressed KV adds
  +0.0008 (q8, mix) to +0.0012 (q4).
- UD-IQ2_XXS costs +0.026, 4.6 times IQ3_XXS; about one prediction in 13 differs from the reference.

## Against the numbers in the docs before this measurement
The table in docs/benchmark.md ("Quality, every configuration": IQ3_XXS 96.5% / +0.0046, IQ2_XXS 93.3% / +0.0211,
NVFP4 97.6% / +0.0008 with f16) was measured on the previous corpus (the llama.cpp sources of the Unsloth checkout,
before bench/ fixed the corpus). The new numbers are not comparable one to one: the fixed corpus is harder for every
set of weights. Those older values belong in the changelog/history.

## Commands
Run from `F:\GitHub\Inference-bench` (bench/bench.ps1 identical to the one at v0.6.0), binary built from the tag:

```powershell
.\bench\bench.ps1 quality -Model <model.gguf> -Inkwell F:\claude\v06doc\target\release\inkwell.exe -Kvs "f16 q8 mix q4" -Out <dir>
.\bench\bench.ps1 noise -Model <UD-IQ3_XXS.gguf> -Inkwell F:\claude\v06doc\target\release\inkwell.exe -Noise 3 -NoiseKv q4 -Out <dir>
```

Each row is `inkwell ppl --model <model> --corpus bench/corpus/llama.cpp --n 32768 --kv <kv> --ref bench/corpus/ref_q8xl_32k.bin`.

## Files
- `env.json`: commit, binary, driver, VRAM held by other programs (909 MiB, the desktop) for the whole measurement.
- `<weights>/quality.jsonl`, `<weights>/summary.md`, `<weights>/run.log`: output of bench.ps1 per set of weights
  (iq3 = UD-IQ3_XXS, iq2 = UD-IQ2_XXS, nvfp4 = official NVFP4).
- `noise_iq3/noise_runs.jsonl`, `noise_iq3/noise.jsonl`: the noise band.
- `<dir>/env.bench.json`: the environment file bench.ps1 writes. Its `inkwell_commit` is the commit of the bench
  folder (9a82cca), not of the binary: the binary is the v0.6.0 tag, see `env.json`.

## Anomalies
- bench.ps1 parses the `ppl` output and does not keep it, so there is no raw ppl log per row (only the parsed
  top-1 and ΔNLL). Measurement 2 keeps the raw logs.
- Models: UD-IQ3_XXS = `F:\Claude\Unsloth\hub\blobs\64\642af3bb...` (the Unsloth cache blob), the other two in
  `F:\GitHub\Inference\models`.
