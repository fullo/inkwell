# 3. Speed at 256K tokens — Inkwell v0.6.0, UD-IQ3_XXS

`inkwell matrix <model> <kv> 262144`: read 262,144 tokens of the fixed corpus, then generate 128 tokens. Three runs
per KV format, median and range. Prompt and generation in tokens/s.

| KV | prompt | generation | VRAM used by Inkwell | experts in RAM |
|---|---|---|---|---|
| q8 | **409** (406-409) | **29.9** (29.9-29.9) | 15.1-15.3 GiB | **1.82 GiB** (8 expert tensors) |
| mix | **921** (921-922) | **48.8** (48.8-48.8) | 15.0 GiB | none |
| q4 | **923** (919-923) | **50.5** (50.5-50.5) | 14.9 GiB | none |

VRAM held by other programs before each run: 1,265-1,448 MiB (the desktop; no other inkwell, llama-server or
Ollama).

## Reading
- With 4-bit and mixed memory the whole model and 256K tokens of KV fit on the card: no expert in RAM.
- With 8-bit memory 1.82 GiB of experts go to RAM and are read over PCIe: generation drops to 29.9 tokens/s and
  prompt reading to 409.
- `host_weights_gib` in the raw JSON is 0.24 GiB for mix and q4 and 2.06 GiB for q8: it includes the token-embedding
  table (0.24 GiB), which Inkwell always keeps in RAM. The experts in RAM are the difference (1.82 GiB), the same
  figure the startup line prints ("weights in RAM (PCIe): 8 expert tensors, 1.82 GiB").
- Runs are very stable (generation within 0.1 tokens/s across runs).

## Against the numbers in the README before this measurement
README v0.6 table: q8 412 / 30.1 (2 GB of experts in RAM), q4 929 / 50.7, mix 928 / 49.0 — within 1% of these.
README "case 2" (older): q4 42.7, q8 26.4 / 202, mix 38.8 / 785 — v0.5 numbers, to move to the history.

## Commands
Run from `F:\GitHub\Inference-bench` with `INKWELL_CORPUS=F:\GitHub\Inference-bench\bench\corpus\llama.cpp`:

```powershell
inkwell matrix <UD-IQ3_XXS.gguf> q8 262144 iq3_q8     # 3 times, then mix, then q4
```

## Files
`env.json`, `runs.jsonl` (one JSON line per run), `matrix.err` (the engine's startup lines: experts in RAM, chunk
size, free VRAM).

## Anomalies
- None. The prompt was read in 512-token chunks (the free VRAM left no room for larger ones at 256K).
