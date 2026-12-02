# Inkwell benchmarks

*[Leggi in italiano](benchmark.it.md) · [back to the README](../README.md)*

Every number on this page was measured on one machine: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB**
(Blackwell, driver 621.24), Windows 11. Another card, or the same card with other programs holding VRAM, gives other
numbers; the [profile endpoint](../README.md#for-harness-authors) lets a harness read the ones of its own machine.

## How to read this page

- **tokens/s** is words per second, roughly: a token is about three quarters of an English word.
- **Prompt** (prefill) is how fast Inkwell reads what you send: the conversation, a document, a book.
- **Generation** (decode) is how fast it writes the answer.
- **Context** is how much text is already in the model's memory when the measure is taken. Reading and writing slow
  down as the context grows, because every new token looks back at all of it.
- **KV** is how that memory is stored: `f16` (16 bits, the reference), `q8` (8 bits), `q4` (4 bits) or `mix`
  (the latest 8,192 tokens at 8 bits, older ones at 4 bits, the default).
- **VRAM** is the graphics memory used; **weights in RAM** is the part of the model that did not fit and is read
  from the PC's memory over PCIe (slower). It always includes the token-embedding table (0.2-0.5 GiB), which stays
  in RAM by design.
- **Same top-1 token** is how often the model, given the same text, would choose the same next token as the 8-bit
  reference (UD-Q8_K_XL, practically the original model). Higher is better.
- **ΔNLL** is how much more "surprised" the model is by the real text than the reference, in nats per token. Lower
  is better; +0.001 means about 0.1% more perplexity, +0.02 about 2%.

## The modes

| mode | file | size | for |
|---|---|---|---|
| precise | `Inkling-2-Mini-official-NVFP4.gguf` (built from the official weights) | 15.6 GB | the best answers; normal conversations |
| precise (fallback) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | used when the file above is missing |
| fast | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | very long conversations on a 16 GB card |
| ultra-fast | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | 12 GB cards, or when nothing else fits |

## Method

- **Speed**: `inkwell matrix <model> <kv> <context>` fills the context with a code corpus (the llama.cpp sources), measures the prompt speed over the whole context, then generates 128 tokens
  greedily and measures the generation speed with that context in memory. One run per configuration unless noted.
- **Quality**: `inkwell ppl --n 32768 --ref q8xl_32k.bin`: the first 32,768 tokens of the same corpus are fed to the
  model (teacher forcing), and at every position its prediction is compared with the one UD-Q8_K_XL made with f16
  KV, saved earlier. The corpus repeats after about 12K tokens, so part of it is easy to predict: the absolute
  numbers are low, the differences between configurations are what matters.
- **Comparison with llama.cpp**: `llama-bench` from the llama.cpp build shipped with Unsloth Studio (b12858, CUDA
  13), on the same GGUF files, flash attention on, KV q8_0, 512 prompt tokens and 128 generated tokens, with an
  empty context and with 32K tokens already in the KV (`-d 32768`), 2 repetitions.

## Summary (mixed KV, 32K tokens of context)

| mode | weights | VRAM | prompt | generation | same top-1 token | ΔNLL |
|---|---|---|---|---|---|---|
| precise | official NVFP4 | 15.5 GiB | 256 tokens/s | 39.5 tokens/s | 97.7% | +0.0015 |
| fast | IQ3_XXS | 13.9 GiB | 465 tokens/s | 55.3 tokens/s | 96.6% | +0.0048 |
| ultra-fast | IQ2_XXS | 9.8 GiB | 470 tokens/s | 57.0 tokens/s | 93.4% | +0.0212 |

- The **precise** mode gives the most accurate answers at about 40 tokens/s, with 2 GB of the model read from RAM.
- The **fast** mode is 40% faster and fits entirely in the card, at the cost of 3-4 times the extra error.
- The **ultra-fast** mode is as fast as the fast mode but uses 4 GB less VRAM, so it runs on 12 GB cards; its
  extra error is about 4 times that of the fast mode. Use it when the others do not fit.

## Inkwell and llama.cpp

![Inkwell and llama.cpp on the same files](speed_vs_llamacpp.png)

Same files, same card, tokens/s. Both with KV q8 (Inkwell's default mixed KV is slightly faster). For the files that do not fit in 16 GB, llama.cpp keeps the experts of some layers on the CPU (`-ncmoe N`, the best of the values tried is shown) and Inkwell reads part of the experts from RAM over PCIe.

| weights | prompt (512 tokens): llama.cpp | Inkwell | generation, empty context: llama.cpp | Inkwell | generation, 32K in memory: llama.cpp | Inkwell |
|---|---|---|---|---|---|---|
| IQ2_XXS | 1740 | 531 | 76.3 | 71.1 | 66.9 | 56.3 |
| IQ3_XXS | 1927 | 506 | 67.2 | 66.9 | 59.7 | 54.5 |
| Q4_K_XL (`-ncmoe 8`) | 641 | 247 | 15.6 | 21.7 | 20.9 | 19.4 |
| official NVFP4 (`-ncmoe 6`) | 575 | 273 | 33.4 | 48.9 | 31.7 | 39.3 |

- **Precise mode: Inkwell is faster.** On the official NVFP4 file Inkwell generates at 49 tokens/s with an empty context and 39 with 32K tokens in memory, llama.cpp at 33 and 32: Inkwell reads the NVFP4 experts natively and keeps only about 2 GB of them in RAM. On Q4_K_XL the two are close (22 against 16 with an empty context, 19 against 21 at 32K).
- **Fast and ultra-fast modes: about the same, llama.cpp slightly ahead.** With an empty context the two generate at the same speed on IQ3_XXS (67 tokens/s) and within 7% on IQ2_XXS; with 32K tokens in memory llama.cpp is 10-20% faster.
- **Reading prompts: llama.cpp is 2-4 times faster** (1,900 against 500 tokens/s on IQ3_XXS, 575 against 273 on NVFP4). Its prompt kernels use the tensor cores on the quantized weights directly; Inkwell's still expand them to 32-bit floats first. This is the main thing left to improve; in practice the disk cache hides it for prompts that are read more than once (a book, a codebase, a long system prompt).

An earlier version of this page said that Inkwell read prompts 6 times faster than llama.cpp: that comparison (78 tokens/s for llama.cpp) was not measured with `llama-bench` on the GPU and was wrong.

## Speed and memory, every configuration

| weights | mode | KV | context | prompt (tokens/s) | generation (tokens/s) | VRAM (GiB) | weights in RAM (GiB) |
|---|---|---|---|---|---|---|---|
| official NVFP4 | precise | f16 | 32K | 200 | 33.2 | 15.8 | 2.6 |
| official NVFP4 | precise | q8 | 32K | 256 | 39.3 | 15.6 | 1.9 |
| official NVFP4 | precise | mix | 32K | 256 | 39.5 | 15.5 | 1.9 |
| official NVFP4 | precise | q4 | 32K | 257 | 39.8 | 15.4 | 1.9 |
| official NVFP4 | precise | mix | 128K | 192 | 26.8 | 15.7 | 2.6 |
| Q4_K_XL | precise (fallback) | f16 | 32K | 180 | 17.8 | 15.2 | 4.6 |
| Q4_K_XL | precise (fallback) | q8 | 32K | 214 | 19.4 | 15.4 | 3.9 |
| Q4_K_XL | precise (fallback) | mix | 32K | 216 | 19.6 | 15.5 | 3.9 |
| Q4_K_XL | precise (fallback) | q4 | 32K | 242 | 20.4 | 15.5 | 3.5 |
| Q4_K_XL | precise (fallback) | mix | 128K | 170 | 15.9 | 15.5 | 4.6 |
| Q4_K_XL | precise (fallback) | q4 | 128K | 170 | 16.1 | 15.3 | 4.6 |
| IQ3_XXS | fast | f16 | 32K | 466 | 49.7 | 14.6 | 0.2 |
| IQ3_XXS | fast | q8 | 32K | 462 | 54.5 | 14.6 | 0.2 |
| IQ3_XXS | fast | mix | 32K | 465 | 55.3 | 13.9 | 0.2 |
| IQ3_XXS | fast | q4 | 32K | 471 | 56.2 | 13.4 | 0.2 |
| IQ3_XXS | fast | q8 | 128K | 381 | 36.5 | 15.1 | 0.2 |
| IQ3_XXS | fast | mix | 128K | 387 | 37.8 | 14.2 | 0.2 |
| IQ3_XXS | fast | q4 | 128K | 388 | 38.5 | 14.1 | 0.2 |
| IQ3_XXS | fast | mix | 256K | 314 | 26.7 | 15.3 | 0.2 |
| IQ3_XXS | fast | q4 | 256K | 310 | 26.9 | 15.2 | 0.2 |
| IQ2_XXS | ultra-fast | f16 | 32K | 478 | 54.0 | 10.4 | 0.2 |
| IQ2_XXS | ultra-fast | q8 | 32K | 467 | 56.3 | 9.9 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 32K | 470 | 57.0 | 9.8 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 32K | 473 | 57.5 | 9.7 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 128K | 385 | 37.9 | 10.7 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 128K | 387 | 39.5 | 10.5 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 256K | 312 | 26.5 | 12.8 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 256K | 311 | 27.4 | 12.9 | 0.2 |

The official NVFP4 rows are medians of 3 runs with the PC idle (GPU under 5% busy and desktop VRAM steady at
1.4-1.6 GB for 10 minutes before each series). Ranges: generation 39.2-39.3, 39.5-39.5, 39.8-39.8 and 26.6-26.8
tokens/s, prompt 256, 256-257, 257 and 192 tokens/s; f16 KV 32.0-33.4 and 199-201, measured in a separate session
with UD-Q4_K_XL alternated (17.5, range 16.2-17.6).

### Speed and context length

![Speed against context length](context_scaling.png)

Generation slows down as the context grows because every new token reads the memory of the 8 global-attention
visits: at 256K tokens that is almost as much data (2.3 GB with the mixed KV) as the weights read per token (2.8 GB).
Compressing the KV makes long contexts slightly faster, not slower, because there is less to read. The ultra-fast
weights (dashed line) follow the fast ones closely: past 128K the KV, not the weights, sets the speed.

### Speed and memory per mode

![Speed and memory of every mode at 32K](modes_32k.png)

- **Precise, Q4_K_XL**: the file does not fit in 16 GB, so 3.5-4.6 GB of experts stay in RAM and are read over
  PCIe for every token: about two thirds of the generation speed is lost (18-20 tokens/s).
- **Precise, official NVFP4**: the same experts, with the last four layers converted to NVFP4 too, leave only about
  2 GB in RAM: twice as fast (33-40 tokens/s).
- **Fast and ultra-fast**: everything fits in VRAM, so generation runs at 50-57 tokens/s. The ultra-fast file
  leaves 4 GB of VRAM free on a 16 GB card.
- In precise mode the compressed KV is both faster and as accurate as f16: it leaves more VRAM for the experts.

## Quality, every configuration

| weights | mode | KV | same top-1 token | mean ΔNLL (nats/token) |
|---|---|---|---|---|
| official NVFP4 | precise | f16 | 97.6% | +0.0011 |
| official NVFP4 | precise | q8 | 97.6% | +0.0006 |
| official NVFP4 | precise | mix | 97.7% | +0.0015 |
| official NVFP4 | precise | q4 | 97.2% | +0.0022 |
| Q4_K_XL | precise (fallback) | f16 | 98.7% | +0.0006 |
| Q4_K_XL | precise (fallback) | q8 | 98.6% | +0.0001 |
| Q4_K_XL | precise (fallback) | mix | 98.6% | +0.0009 |
| Q4_K_XL | precise (fallback) | q4 | 98.1% | +0.0015 |
| IQ3_XXS | fast | f16 | 96.6% | +0.0046 |
| IQ3_XXS | fast | q8 | 96.6% | +0.0047 |
| IQ3_XXS | fast | mix | 96.6% | +0.0048 |
| IQ3_XXS | fast | q4 | 96.5% | +0.0063 |
| IQ2_XXS | ultra-fast | f16 | 93.4% | +0.0208 |
| IQ2_XXS | ultra-fast | q8 | 93.3% | +0.0208 |
| IQ2_XXS | ultra-fast | mix | 93.4% | +0.0212 |
| IQ2_XXS | ultra-fast | q4 | 93.2% | +0.0221 |

![Quality of every configuration](quality.png)

- **Q4_K_XL** is practically the 8-bit model: its experts are the original NVFP4 weights, plus layers 20-23 in Q8_0.
- **Official NVFP4**, which also stores layers 20-23 in NVFP4, costs about 0.0006 nats per token more: a quarter of
  what IQ3_XXS costs.
- **IQ3_XXS** costs about 0.005 nats per token, and 4-bit KV adds 0.0015 on top.
- **IQ2_XXS** costs about 0.021 nats per token: 4.5 times IQ3_XXS. One prediction in 15 differs from the 8-bit
  model's (one in 30 for IQ3_XXS, one in 40 for NVFP4). Fine for chatting and drafts; for long reasoning, code and
  facts prefer the other modes.
- 8-bit and mixed KV are within measurement noise of f16 for every set of weights; 4-bit KV costs a little more.

## Long-context recall

Needle in a haystack: a number hidden at 10%, 50% and 90% of a long text made of code and documentation (the
llama.cpp sources), then asked for at the end. With the fast weights and the mixed KV: 3/3 at 32K, 64K and 128K
tokens and 1/1 at 256K (837 s to read 262K tokens).

## Long prompts and the disk cache

Reading a 27,600-token prompt from scratch took 68 s; reloading it from the disk cache took 0.27 s, and the whole
request 4.9 s instead of 68 s.

## Reproducing

```powershell
inkwell matrix <model.gguf> mix 32768 <label>          # one JSON line: prompt and generation speed, VRAM, RAM
inkwell ppl --model <ref.gguf> --n 32768 --kv f16 --save ref.bin
inkwell ppl --model <model.gguf> --n 32768 --kv mix --ref ref.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

The corpus is set with `--corpus`, `INKWELL_CORPUS` or `corpus` in `inkwell.json`.
