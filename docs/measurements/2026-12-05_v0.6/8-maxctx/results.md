# 8. Largest context with every layer on the GPU — Inkwell v0.6.0, UD-IQ3_XXS

`inkwell serve --mode fast --kv <q4|q8> --ctx <N> --kv-cache-gb 0`, then one short request ("Write one sentence
about the sea.", 20 prompt tokens, 64 generated, temperature 0, reasoning none). Same protocol as on 2026-12-04.
One run each.

| KV | context | starts | experts in RAM (startup line) | generation, short prompt |
|---|---|---|---|---|
| q4 | 327,680 | yes, in 4.8 s | 1 expert tensor, 0.24 GiB | **73.9** tokens/s |
| q4 | 393,216 | yes, in 4.8 s | 4 expert tensors, 0.97 GiB | **58.6** tokens/s |
| q8 | 327,680 | yes, in 5.3 s | 13 expert tensors, 2.76 GiB | **38.5** tokens/s |
| q8 | 393,216 | yes, in 5.4 s | 19 expert tensors, 3.83 GiB | **32.0** tokens/s |

VRAM held by other programs: 1,289-1,343 MiB; no other engine. "Experts in RAM" is the engine's own startup line
(`weights in RAM (PCIe): N expert tensors, X GiB`); it does not include the token-embedding table, which is always
in RAM.

## Reading
- Every configuration starts, with all layers on the GPU and the experts that do not fit read from RAM over PCIe.
- The experts in RAM are the same as with v0.5 (same memory plan); generation with a short prompt is 9-12% faster.

## Against the numbers in the README before this measurement (v0.5, 2026-12-04)
q4 327,680: 0.24 GB, 65.7 tokens/s; q4 393,216: 0.97 GB, 53.2; q8 327,680: 2.76 GB, 35.9; q8 393,216: 3.83 GB, 30.2.
The llama.cpp rows were not measured again.

## Commands
```bash
inkwell serve --model <UD-IQ3_XXS.gguf> --mode fast --kv q4 --ctx 327680 --port 8095 --kv-cache-gb 0
curl -s http://127.0.0.1:8095/v1/chat/completions -H 'content-type: application/json' -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
```

## Files
`env.json`, `maxctx.jsonl` (the full reply of each request with the server's timings), `ink_<kv>_<ctx>.log`
(startup lines).

## Anomalies
- The speed is the generation of 64 tokens after a 20-token prompt: it shows the cost of the experts in RAM and of
  the larger buffers, not the speed with the context full.
