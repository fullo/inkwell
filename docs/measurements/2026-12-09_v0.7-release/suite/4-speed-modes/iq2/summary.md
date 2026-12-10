# Inkwell benchmark iq2

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-UD-IQ2_XXS.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P0, 35.47","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-09T23:10:30Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| mix | 32768 | 1580.4 (1579.6-1582.1) | 72.5 (72.5-72.5) |
| mix | 131072 | 1277 (1276.2-1277.2) | 60.1 (60-60.1) |
| q8 | 32768 | 1574.6 (1574.4-1575) | 69.9 (69.9-69.9) |
| q8 | 131072 | 1250.7 (1250.6-1250.8) | 53.6 (53.6-53.6) |

