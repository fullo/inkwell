# Inkwell benchmark nvfp4

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-official-NVFP4.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P3, 45.28","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-05T16:05:38Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| mix | 32768 | 812.7 (808.9-813.6) | 45.7 (45.7-45.7) |
| mix | 131072 | 609.8 (609.7-609.8) | 35.4 (35.4-35.4) |
| q8 | 32768 | 811.4 (810.6-811.9) | 44.8 (44.8-44.8) |
| q8 | 131072 | 485.1 (485.1-485.3) | 28 (28-28) |

