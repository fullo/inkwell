# 5. Precise mode against llama.cpp at the same bits — official NVFP4, KV 8 bits, 32K

Same file (`Inkling-2-Mini-official-NVFP4.gguf`), same card, 32,768-token prompt from the fixed corpus, 128 generated
tokens, 3 requests each. Tokens/s, median (range).

| engine | settings | prompt | generation |
|---|---|---|---|
| **Inkwell v0.6.0** | `--kv q8` (measurement 4) | **811** (811-812) | **44.8** (44.8-44.8) |
| llama.cpp b12858 | `-ncmoe 4` | **1,076** (1,051-1,089) | **43.6** (43.3-44.1) |
| llama.cpp b12858 | `-ncmoe 6` | 926 (894-926) | 39.8 (39.7-39.8) |
| llama.cpp b12858 | `-ncmoe 8` | 628 (622-636) | 30.9 (30.8-31.1) |

llama-server: `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe N`, build 12858 (commit 35002c6ef, the
Unsloth Studio build, CUDA via the Studio's torch/lib), the same build as on 2026-12-04. Timings from the server's
own log (`prompt eval time`, `eval time`), collected by `ll_speed.py` (`/completion`, `cache_prompt: false`,
`temperature: 0`, `ignore_eos`). VRAM held by other programs: 1,343 MiB; no other engine running.

## Reading
- The fastest llama.cpp setting of the three asked for is `-ncmoe 4` (the fewest expert layers in RAM).
- **At the same bits on the precise file, generation is a tie** (Inkwell 44.8 against 43.6, +3%), and **llama.cpp
  reads the prompt 33% faster** (1,076 against 811).
- The README's claim "Inkwell 43.1 against llama.cpp's 31.7 (8-bit memory, measured on 2026-12-02)" compared
  against a llama.cpp run with more expert layers in RAM (31 tokens/s is what `-ncmoe 8` gives today). With the best
  of the tried settings llama.cpp is level in generation and ahead in prompt reading. The claim must change.

## Anomalies and limits
- `-ncmoe 4` was the smallest value asked for and the fastest: a smaller N (3, 2) might be faster still, or not fit.
  Not tried here; worth a follow-up before writing "level in generation" as final.
- llama-server printed "tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for
  better performance": the default load mode was kept.
- On the 2nd and 3rd request llama-server reported "selected slot by LCP similarity" but, with `cache_prompt: false`,
  still processed all 32,768 tokens (`prompt_n` = 32768 in every request).

## Commands
```bash
export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
llama-server -m Inkling-2-Mini-official-NVFP4.gguf -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 4 --port 8096
python ll_speed.py http://127.0.0.1:8096 <corpus> 32768 3 llama.jsonl nvfp4_q8_0_ncmoe4
```

## Files
`env.json`, `llama-version.txt`, `ll_ncmoe{4,6,8}.log` (server logs), `llama.jsonl` (one line per request),
`ll_run.log`.
