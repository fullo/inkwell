# 5b. Appendix to measurement 5: llama.cpp with fewer expert layers in RAM (`-ncmoe 3, 2, 0`)

Measurement 5 asked for `-ncmoe 4, 6, 8`. The fastest was 4, the smallest value tried, so smaller values were
tried as well, with the same protocol: official NVFP4, KV q8_0, 32,768-token prompt, 128 generated tokens,
3 requests, timings from llama-server's own log. VRAM held by other programs: 1,088-1,343 MiB; no other engine.

| engine | settings | prompt (tok/s) | generation (tok/s) |
|---|---|---|---|
| **Inkwell v0.6.0** | `--kv q8` (measurement 4) | **811** (811-812) | **44.8** (44.8-44.8) |
| llama.cpp b12858 | `-ncmoe 3` | 1,202 (1,171-1,205) | 46.4 (46.2-46.4) |
| llama.cpp b12858 | **`-ncmoe 2`** | **1,336** (1,313-1,342) | **49.2** (49.0-49.3) |
| llama.cpp b12858 | `-ncmoe 0` | 112 (112-112) | 6.6 (6.6-6.6) |
| llama.cpp b12858 | `-ncmoe 4` (measurement 5) | 1,076 (1,051-1,089) | 43.6 (43.3-44.1) |

## Reading
- **llama.cpp's best setting on this card is `-ncmoe 2`**: 1,336 tokens/s reading and 49.2 generating. That is
  **65% faster reading and 10% faster generation than Inkwell** on the precise file at the same bits.
- With `-ncmoe 0` (all experts on the GPU) the model does not fit. llama-server prints "failed to fit params to free
  device memory ... abort" and runs from system memory at 6.6 tokens/s.
- With `-ncmoe 2` llama-server prints the same warning, but its speed shows that it effectively fits.
- The README's precise-mode claims ("43.1 against 31.7", "Inkwell is the faster one on the precise weights", "43
  against 32") compared Inkwell with a llama.cpp setting that left too many experts in RAM. On this file and card, a
  tuned llama.cpp is faster than Inkwell v0.6.0 in precise mode. The README must say so.

## Commands
As in measurement 5, with `-ncmoe 3`, `-ncmoe 2` and `-ncmoe 0`.

## Files
`env.json`, `llama-version.txt`, `ll_ncmoe{3,2,0}.log`, `llama.jsonl`, `ll_run.log`.
