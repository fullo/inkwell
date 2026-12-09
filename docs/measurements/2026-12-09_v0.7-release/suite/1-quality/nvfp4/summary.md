# Inkwell benchmark nvfp4

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\GitHub\\Inference\\models\\Inkling-2-Mini-official-NVFP4.gguf","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P3, 43.55","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-09T19:35:54Z","repeat":3}
```

## Quality (32,768 tokens, against UD-Q8_K_XL with f16 KV)

| KV | same top-1 token | dNLL |
|---|---|---|
| f16 | 0.9734 | 0.00148 |
| q8 | 0.9738 | 0.00175 |
| mix | 0.9721 | 0.00176 |
| q4 | 0.9697 | 0.00265 |

