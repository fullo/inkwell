# Inkwell benchmark 0-same-bit-iq3

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-UD-IQ3_XXS.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P8, 33.91","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-09T19:10:57Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| q8 | 32768 | 1887.8 (1887.2-1889.5) | 68.1 (68.1-68.1) |
| q8 | 131072 | 1335.3 (1335.2-1335.6) | 52.5 (52.5-52.5) |
| mix | 32768 | 1890.3 (1889.7-1890.4) | 70.3 (70.3-70.3) |
| mix | 131072 | 1473.5 (1458.3-1473.7) | 58.7 (58.7-58.7) |
| q4 | 32768 | 1894.3 (1894-1894.7) | 71.1 (71-71.1) |
| q4 | 131072 | 1477 (1476.9-1477.1) | 59.9 (59.9-60) |

