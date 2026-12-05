# Inkwell benchmark inkwell

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\Claude\\Unsloth\\hub\\blobs\\64\\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P8, 36.79","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-05T09:12:08Z","repeat":3}
```

## Speed (tokens/s, median of 3 runs, min-max)

| KV | context | prompt | generation |
|---|---|---|---|
| q8 | 32768 | 1861.2 (1861.1-1864.4) | 68.5 (68.4-68.5) |
| q8 | 131072 | 1321 (1320.8-1321.2) | 52.7 (52.7-52.7) |
| mix | 32768 | 1863.6 (1863.6-1863.6) | 70.8 (70.8-70.8) |
| mix | 131072 | 1457.7 (1457.5-1457.8) | 59 (59-59) |
| q4 | 32768 | 1868.8 (1868.4-1869.1) | 71.5 (71.5-71.5) |
| q4 | 131072 | 1461.4 (1461.2-1461.7) | 60.3 (60.3-60.3) |

