# 4. Speed of the precise (official NVFP4) and ultra-fast (UD-IQ2_XXS) modes — Inkwell v0.6.0

`bench.ps1 speed` (= `inkwell matrix <model> <kv> <ctx>`: read <ctx> tokens of the fixed corpus, generate 128),
3 runs each, median and range. Tokens/s.

| weights | KV | context | prompt | generation | VRAM used | experts in RAM |
|---|---|---|---|---|---|---|
| official NVFP4 | mix | 32K | **813** (809-814) | **45.7** (45.7-45.7) | 15.1 GiB | 1.42 GiB |
| official NVFP4 | q8 | 32K | **811** (811-812) | **44.8** (44.8-44.8) | 15.2 GiB | 1.42 GiB |
| official NVFP4 | mix | 128K | **610** (610-610) | **35.4** (35.4-35.4) | 15.2 GiB | ~2.1 GiB |
| official NVFP4 | q8 | 128K | **485** (485-485) | **28.0** (28.0-28.0) | 15.0 GiB | ~3.2 GiB |
| UD-IQ2_XXS | mix | 32K | **1,554** (1,554-1,556) | **72.4** (72.3-72.5) | 11.1 GiB | none |
| UD-IQ2_XXS | q8 | 32K | **1,549** (1,549-1,550) | **69.9** (69.9-69.9) | 11.3 GiB | none |
| UD-IQ2_XXS | mix | 128K | **1,259** (1,259-1,263) | **60.0** (60.0-60.1) | 12.0 GiB | none |
| UD-IQ2_XXS | q8 | 128K | **1,243** (1,239-1,243) | **54.0** (51.7-54.0) | 13.3-13.7 GiB | none |

VRAM held by other programs before the runs: 1,264 MiB (NVFP4) and 1,254 MiB (IQ2_XXS); no other engine.

## Reading
- **Precise mode** does not fit in 16 GB: part of the experts is read from RAM over PCIe, more as the context grows
  and the KV takes their place. With 32K tokens it generates at 45 tokens/s; at 128K mixed memory (35.4) is 26%
  faster than 8-bit memory (28.0), because it leaves about 1 GiB more of experts on the card.
- **Ultra-fast mode** stays entirely on the card, about 11 GiB of VRAM at 32K and 12-13.7 GiB at 128K. At 32K it is
  the fastest mode (72 tokens/s generation, 1,554 prompt).
- "Experts in RAM": the JSON field `host_weights_gib` minus the token-embedding table, which is always in RAM
  (0.46 GiB for the NVFP4 file, 0.23 GiB for IQ2_XXS). For NVFP4 at 32K the engine's own startup line said
  "4 expert tensors, 1.42 GiB"; the 128K values are derived the same way (2.59 − 0.46, 3.66 − 0.46 GiB).

## Against the numbers in the README before this measurement
Precise mode at 32K: README 43.1 tokens/s with mixed memory (v0.5); now 45.7. The ultra-fast numbers of the modes
table in docs/benchmark.md come from older builds; move them to the history.

## Commands
Run from `F:\GitHub\Inference-bench`:

```powershell
.\bench\bench.ps1 speed -Model <Inkling-2-Mini-official-NVFP4.gguf> -Inkwell <inkwell.exe> -Kvs "mix q8" -Ctxs "32768 131072" -Repeat 3 -Out <dir>
.\bench\bench.ps1 speed -Model <Inkling-2-Mini-UD-IQ2_XXS.gguf>      -Inkwell <inkwell.exe> -Kvs "mix q8" -Ctxs "32768 131072" -Repeat 3 -Out <dir>
```

## Files
`<weights>/speed_runs.jsonl` (each run), `<weights>/speed.jsonl` (median and range), `summary.md`, `run.log`,
`env.json` (the v0.6.0 binary) and `env.bench.json` (written by bench.ps1; its commit is that of the bench folder).

## Anomalies
- UD-IQ2_XXS, q8, 128K: the first run generated at 51.7 tokens/s, the other two at 54.0 (and the first used 0.4 GiB
  more VRAM). The median is 54.0.
- The engine's stderr log of these runs (speed.log, with the startup lines for every run) was lost while converting
  it from UTF-16; the per-run JSON with speed, VRAM and RAM is complete. Only the 32K NVFP4 startup line was read
  before.
