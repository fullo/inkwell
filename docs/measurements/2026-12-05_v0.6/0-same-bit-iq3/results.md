# Inkwell v0.6 (main 20d3f0e) vs llama.cpp (llama-server, build 35002c6ef), same bits — 2026-12-05

RTX 5060 Ti 16 GB, Inkling-2-Mini UD-IQ3_XXS. VRAM held by other programs during the runs: 1.1-1.2 GB.
- Inkwell: bench.ps1 speed, 3 runs, median (llama.cpp v1.1.0 corpus; 128 generated tokens).
- llama.cpp: llama-server (-fa on, -ngl 999, -np 1), 3 runs, median of the server's own timings. The prompt was the same tree's sources as token ids, cache_prompt off, 128 generated tokens.

| KV | ctx | Inkwell prompt | llama.cpp prompt | ratio | Inkwell gen | llama.cpp gen | ratio |
|---|---|---|---|---|---|---|---|
| q8 / q8_0 | 32K | 1861 | 1389 | 1.34× | 68.5 | 57.6 | 1.19× |
| q8 / q8_0 | 128K | 1321 | 1068 | 1.24× | 52.7 | 42.6 | 1.24× |
| q4 / q4_0 | 32K | 1869 | 1428 | 1.31× | 71.5 | 58.4 | 1.22× |
| q4 / q4_0 | 128K | 1461 | 1075 | 1.36× | 60.3 | 43.0 | 1.40× |
| mix (Inkwell only) | 32K | 1864 | — | — | 70.8 | — | — |
| mix (Inkwell only) | 128K | 1458 | — | — | 59.0 | — | — |
