# Inkwell benchmark iq3

```json
{"inkwell_commit":"9a82cca0acf8e1517be367ca65b705f10efd7a01","inkwell_dirty":false,"model":"F:\\Claude\\Unsloth\\hub\\blobs\\64\\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","gpu":"NVIDIA GeForce RTX 5060 Ti, 621.47, 16311 MiB, 3090 MHz, 14001 MHz, P8, 36.60","other_gpu_processes":"","os":"Microsoft Windows NT 10.0.26320.0","date":"2026-12-05T13:02:31Z","repeat":3}
```

## Quality (32,768 tokens, against UD-Q8_K_XL with f16 KV)

| KV | same top-1 token | dNLL |
|---|---|---|
| f16 | 0.9592 | 0.00573 |
| q8 | 0.9593 | 0.00557 |
| mix | 0.9592 | 0.00592 |
| q4 | 0.9587 | 0.00597 |

