# Inkwell benchmark nvfp4

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-official-NVFP4.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P8, 39.51","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-09T19:54:24Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| mix | 32768 | 1309.5 (1307.6-1309.7) | 46.6 (46.4-51.6) |
| mix | 131072 | 915 (914.2-915) | 35.9 (35.8-36) |
| q8 | 32768 | 1268.6 (1267.9-1268.8) | 45.1 (44.5-45.3) |
| q8 | 131072 | 725.2 (724.7-726.2) | 28.3 (28.2-28.4) |

