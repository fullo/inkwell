# Inkwell benchmark iq2

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-UD-IQ2_XXS.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P3, 37.64","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-05T16:37:24Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| mix | 32768 | 1554.3 (1553.7-1556.2) | 72.4 (72.3-72.5) |
| mix | 131072 | 1259.3 (1258.8-1262.8) | 60 (60-60.1) |
| q8 | 32768 | 1549.3 (1549.2-1549.7) | 69.9 (69.9-69.9) |
| q8 | 131072 | 1242.6 (1239-1242.7) | 54 (51.7-54) |

