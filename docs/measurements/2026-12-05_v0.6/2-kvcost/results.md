# 2. Cost of the compressed KV at long context — Inkwell v0.6.0, UD-IQ3_XXS

Each KV format against **the same model with f16 KV** (`--save` then `--ref`), on 49,152 tokens of the fixed corpus
(49,151 predictions). Comparing with the same weights isolates the cost of the KV from the cost of the weights.
49,152 is the length asked for; the corpus and the VRAM allow it (the f16 run had 1.28 GiB of VRAM left).

| KV | runs | same top-1 token as f16 | ΔNLL against f16 (nats/token) |
|---|---|---|---|
| q8 | 1 | 98.51% | −0.0003 |
| mix | 1 | 98.31% | −0.0002 |
| q4 | 3 | 97.85% (97.83-97.86%) | **+0.0007** (+0.0001 to +0.0015) |

The three q4 runs: 97.86% / +0.00068, 97.83% / +0.00007, 97.85% / +0.00150.

## Reading
- **q8 and mix cost nothing measurable**: their ΔNLL is slightly negative, i.e. inside the run-to-run noise around 0
  (a negative value means "no difference", not "better").
- **q4 has a small, real cost**: in all three runs about 2.2% of the predictions differ from f16 (against 1.5-1.7% for
  q8 and mix), and ΔNLL is +0.0001 to +0.0015 (median +0.0007). The spread of three identical runs is as large as
  the value itself, so a single run of q4 can show anything from "free" to +0.0015.
- The previous README numbers at about 48K tokens (q8 +0.0004, mix +0.0005, q4 +0.0017) came from older builds and
  single runs; with v0.6 and three q4 runs the cost of q4 is about half of that, and q8/mix are within noise of f16.
  The old values belong in the changelog/history.

## Commands
Run from `F:\GitHub\Inference-bench` (the fixed corpus is `bench/corpus/llama.cpp`):

```powershell
inkwell ppl --model <UD-IQ3_XXS.gguf> --corpus bench/corpus/llama.cpp --n 49152 --kv f16 --save ref_iq3_f16_49152.bin
inkwell ppl --model <UD-IQ3_XXS.gguf> --corpus bench/corpus/llama.cpp --n 49152 --kv q8  --ref ref_iq3_f16_49152.bin
inkwell ppl --model <UD-IQ3_XXS.gguf> --corpus bench/corpus/llama.cpp --n 49152 --kv mix --ref ref_iq3_f16_49152.bin
inkwell ppl --model <UD-IQ3_XXS.gguf> --corpus bench/corpus/llama.cpp --n 49152 --kv q4  --ref ref_iq3_f16_49152.bin   # 3 times
```

## Files
`env.json` (VRAM held by other programs: 1,330 MiB, the desktop after a game was closed), `f16.log`, `q8.1.log`,
`mix.1.log`, `q4.1-3.log` (raw output, with the perplexity per segment and the agreement per segment). The 393 KB
reference file `ref_iq3_f16_49152.bin` is not committed; it is rebuilt by the first command.

## Anomalies
- The f16 run read the prompt in 1,024-token chunks, the others in 2,048-token chunks: Inkwell picks the largest
  chunk that fits in the free VRAM, and f16 KV takes more. Different chunk sizes add numbers in a different order;
  this is part of the noise above, not a separate effect.
