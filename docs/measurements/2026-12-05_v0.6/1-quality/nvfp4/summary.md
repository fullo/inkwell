# Inkwell benchmark nvfp4

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-official-NVFP4.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P3, 43.30","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-05T13:06:47Z","repeat":3}
```

## Quality (32,768 tokens, against UD-Q8_K_XL with f16 KV)

| KV | same top-1 token | dNLL |
|---|---|---|
| f16 | 0.9728 | 0.00113 |
| q8 | 0.973 | 0.0019 |
| mix | 0.9724 | 0.00193 |
| q4 | 0.9704 | 0.00235 |

