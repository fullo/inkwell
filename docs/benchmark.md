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

## What these numbers mean in a working day

The tables on this page measure speed. In a real session what also counts is how often a text already read has to
be read again, and what quality can be kept when the conversation is long. This calculation uses only numbers
measured below, on the IQ3_XXS file and the same card; the assumptions are stated. The chart is regenerated with
`python -I tools/plot_session.py docs/session.png`.

![A day on a large codebase and the memory at 256K tokens](session.png)

**Assumptions.** A day with Claude Code on a large codebase: the conversation grows to 131,072 tokens (128K), the
model writes 24,000 tokens in all (for example 30 answers of about 800 tokens, reasoning included), and the session
is resumed 3 times after a restart (after lunch, after a PC reboot, the next morning). For simplicity the speeds
measured at 128K tokens are used for the whole day: the conversation is shorter earlier in the day, so the real times
are a little lower for both engines.

| | Inkwell (mixed memory) | llama.cpp (8-bit memory) | llama.cpp, slot saved by hand |
|---|---|---|---|
| reading 128K tokens once | 131,072 / 607 = 216 s | 131,072 / 1,040 = 126 s | 126 s |
| writing 24,000 tokens | 24,000 / 36.7 = 654 s | 24,000 / 41.9 = 573 s | 573 s |
| 3 resumes | 3 × 3.4 = 10 s | 3 × 126 = 379 s | 3 × 4.5 = 14 s |
| **total** | **880 s (14.7 min)** | **1,078 s (18.0 min)** | **713 s (11.9 min)** |

- Without resumes llama.cpp finishes about 3 minutes earlier (171 s). Each resume saves Inkwell 123 s, so from the
  second resume on Inkwell is ahead.
- With a manual slot save before every shutdown, llama.cpp stays the quickest. That is an HTTP call specific to
  llama-server: Claude Code and pi do not make it, and a crash skips it.
- With 4-bit memory llama.cpp writes slightly faster (43.2 tokens/s at 128K) but the memory costs more quality
  (ΔNLL +0.0017 against +0.0005).

**Memory quality, in practice.** ΔNLL measures how much less sure the model becomes of the right word; +0.0017 is
about 0.17% more perplexity, invisible in a single answer. For scale, compare it with the other costs measured here:
going from 4-bit to 3-bit weights costs +0.0046, 4-bit memory about a third of that, mixed memory about a tenth,
8-bit memory slightly less. At 256K tokens llama.cpp can have 8-bit memory only off the card (3.8 tokens/s writing,
60 tokens/s reading: 73 minutes to read 256K tokens again, computed); Inkwell keeps that quality at 26.7 tokens/s
(16% slower than llama.cpp's 4-bit memory, 31.7 tokens/s).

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
| precise | official NVFP4 | 15.3 GiB | 522 tokens/s | 39.5 tokens/s | 97.5% | +0.0011 |
| fast | IQ3_XXS | 13.3 GiB | 897 tokens/s | 55.6 tokens/s | 96.6% | +0.0047 |
| ultra-fast | IQ2_XXS | 9.8 GiB | 844 tokens/s | 58.3 tokens/s | 93.3% | +0.0207 |

- The **precise** mode gives the most accurate answers at about 40 tokens/s, with 2 GB of the model read from RAM.
- The **fast** mode is 40% faster and fits entirely in the card, at the cost of 3-4 times the extra error.
- The **ultra-fast** mode is as fast as the fast mode but uses 3.5 GB less VRAM, so it runs on 12 GB cards; its
  extra error is about 4 times that of the fast mode. Use it when the others do not fit.

## Inkwell and llama.cpp

![Inkwell and llama.cpp on the same files](speed_vs_llamacpp.png)

Same files, same card, tokens/s. Both with KV q8 (Inkwell's default mixed KV is slightly faster). For the files that do not fit in 16 GB, llama.cpp keeps the experts of some layers on the CPU (`-ncmoe N`, the best of the values tried is shown) and Inkwell reads part of the experts from RAM over PCIe.

| weights | prompt (512 tokens): llama.cpp | Inkwell | generation, empty context: llama.cpp | Inkwell | generation, 32K in memory: llama.cpp | Inkwell |
|---|---|---|---|---|---|---|
| IQ2_XXS | 1740 | 1014 | 76.3 | 70.9 | 66.9 | 57.6 |
| IQ3_XXS | 1927 | 1068 | 67.2 | 67.1 | 59.7 | 55.0 |
| Q4_K_XL (`-ncmoe 8`) | 641 | 410 | 15.6 | 21.9 | 20.9 | 19.7 |
| official NVFP4 (`-ncmoe 6`) | 575 | 633 | 33.4 | 48.9 | 31.7 | 39.2 |

- **Precise mode: Inkwell is faster.** On the official NVFP4 file Inkwell generates at 49 tokens/s with an empty context and 39 with 32K tokens in memory, llama.cpp at 33 and 32, and it reads prompts slightly faster too (633 against 575): Inkwell reads the NVFP4 experts natively and keeps only about 2 GB of them in RAM. On Q4_K_XL the two generate at about the same speed (22 against 16 with an empty context, 20 against 21 at 32K).
- **Fast and ultra-fast modes: about the same, llama.cpp slightly ahead.** With an empty context the two generate at the same speed on IQ3_XXS (67 tokens/s) and within 7% on IQ2_XXS; with 32K tokens in memory llama.cpp is 8-16% faster.
- **Reading prompts on the small files: llama.cpp is about 1.7 times faster** (1,927 against 1,068 tokens/s on IQ3_XXS). Since v0.4 Inkwell also multiplies 8-bit numbers on the tensor cores, which doubled its prompt speed; llama.cpp's kernels are more refined (asynchronous loading of the weights into the chip, tile shapes tuned per type). The disk cache hides the difference for prompts read more than once (a book, a codebase, a long system prompt).

Versions before 0.4 read prompts at about half the speed shown here. An earlier version of this page said that Inkwell read prompts 6 times faster than llama.cpp: that comparison (78 tokens/s for llama.cpp) was not measured with `llama-bench` on the GPU and was wrong.

## Long context: Inkwell and llama.cpp

![Inkwell and llama.cpp with a long context](longctx.png)

Same file (UD-IQ3_XXS), same card, flash attention on for llama.cpp (Unsloth build b12858, CUDA 13).

| one RTX 5060 Ti 16 GB, same IQ3_XXS file | Inkwell | llama.cpp |
|---|---|---|
| memory of the conversation | mixed: latest 8K tokens at 8 bits, older at 4 bits; the quality of 8 bits (ΔNLL +0.0005) in the space of 4 bits | one format for the whole text: 8 bits (+0.0004) or 4 bits (+0.0017) |
| 256K tokens of context | fits, 27 tokens/s | 4-bit memory: fits, 32 tokens/s; 8-bit: does not fit, 3.8 tokens/s |
| largest context | about 300K tokens all in VRAM; beyond, experts move to RAM and it keeps working (393K tested) | at least 327K tokens with 4-bit memory; 393K does not start with every layer on the GPU |
| needle in a haystack, 32K to 256K | 7 of 7 | 6 of 7 (one answer ran out of tokens while reasoning) |
| a 128K-token book after a restart | 3.4 s, automatic (disk cache) | 4.5 s with a manual slot save and restore, 126 s otherwise |
| precise weights (official NVFP4), 32K | 39 tokens/s | 32 tokens/s |
| raw speed on IQ3_XXS | slower: prompts about 1.7x, generation 10-20% | faster |

- **Speed** (`llama-bench -p N` for the prompt, `-d N -n 128` for generation; Inkwell `matrix`, mixed memory):

  | context | llama.cpp 8-bit memory | llama.cpp 4-bit memory | Inkwell mixed memory |
  |---|---|---|---|
  | 32K | 1,442 / 56.2 | 1,515 / 59.4 | 897 / 55.6 |
  | 128K | 1,040 / 41.9 | 1,127 / 43.2 | 607 / 36.7 |
  | 256K | 60 / 3.8 | 836 / 31.7 | 460 / 26.7 |

  prompt / generation in tokens/s. At 256K the 8-bit memory of llama.cpp no longer fits in the card and spills into
  system memory: prompt and generation slow down more than ten times.
- **Quality of the memory**: the cost of each format, measured by Inkwell over 48K tokens against 16-bit memory:
  8-bit +0.0004, mixed +0.0005, 4-bit +0.0017 nats per token. llama.cpp's q4_0 is the same 4-bit format (groups of
  32 values with a 16-bit scale). With the memory of 256K tokens in about 2.4 GB, Inkwell keeps the quality of
  8 bits; llama.cpp has to choose between 8 bits that do not fit and 4 bits that cost three times as much.
- **Needle in a haystack**: a number hidden at 10%, 50% and 90% of a text made of code and documentation, asked for
  at the end, the same texts for both engines (`reasoning_effort: low`, 600 tokens to answer). Inkwell found 7 of 7;
  llama.cpp 6 of 7: at 128K, depth 50%, it spent its 600 tokens wondering whether the question was allowed.
- **Resuming**: a 128K-token prompt, then a second question after restarting the server. Inkwell saves the state
  to disk by itself (2.4 GB) and reloaded it in 0.56 s (3.4 s for the whole answer). llama.cpp can do the same with
  explicit calls (`/slots/0?action=save` and `restore`, 1.4 GB, 3.5 s to save, 1.6 s to restore, 4.5 s in all);
  without them it reads the prompt again (126 s).
- **Largest context**: llama.cpp with 4-bit memory starts with 327,680 tokens and refuses 393,216 with every layer
  on the GPU. Inkwell keeps everything in VRAM up to about 300K tokens, then moves some experts to RAM (0.5 GB at
  327K, 1 GB at 393K) and keeps working, slower.

## What we tried from llama.cpp

To close the gap in reading prompts, these llama.cpp techniques were tried one at a time on the same machine, with
the IQ3_XXS file unless noted (prompt speed in tokens/s; a 512-token chunk timed kernel by kernel with
`inkwell pprof`).

| technique | in Inkwell | result |
|---|---|---|
| matrix products on the int8 tensor cores, weights decompressed inside the kernel (llama.cpp's MMQ) | **adopted in v0.4** | 512-token prompt 506 → 1,068; quality unchanged within noise |
| split the columns of the small matrices (router, loop controller) across all the SMs | **adopted in v0.4** | those products 78 → 25 ms per 512-token chunk |
| MoE grouped by expert, each expert's weights read once per group of tokens (`mul_mat_id`) | already there since v0.1 | launching only the tiles of the active experts: no change |
| fused FlashAttention on the tensor cores | already there since v0.1 | attention is about 3% of the prompt time; llama.cpp itself gains 52% with it at 4K tokens (1,114 → 1,698) |
| CUDA graphs for the prompt | not needed | launching the ~1,800 kernels of a chunk costs a few ms out of ~470 |
| wider tiles (64 or 128 activation rows per tile instead of 32) | tried, not adopted | no gain; the dense products up to 30% slower |
| double-buffered shared memory, 64-column steps, 8 warps | partly adopted | double buffer alone: no change; 64-column steps and 8 warps: -18% time |
| one k32 product per scale for the 32-value scale types, products issued together before scaling | tried, not adopted | within ±3% |
| prompt chunks of 1,024 tokens instead of 512 | **to adopt as an option** | 897 → 991 at 32K on IQ3_XXS, 522 → 602 on NVFP4, same quality, 0.4 GB more VRAM (about 45K tokens less context); llama.cpp gains 14% the same way (`-ub 512` → `1024`: 1,698 → 1,940) |

What is left: on IQ3_XXS and IQ2_XXS llama.cpp still reads prompts about 1.7 times faster. Its kernels load the
compressed weights into the chip asynchronously and use tile shapes tuned for every quantization type; finding which
of these matters here needs a kernel profiler (Nsight Compute), which was not available on the test machine.

## Speed and memory, every configuration

| weights | mode | KV | context | prompt (tokens/s) | generation (tokens/s) | VRAM (GiB) | weights in RAM (GiB) |
|---|---|---|---|---|---|---|---|
| official NVFP4 | precise | f16 | 32K | 442 | 33.6 | 15.2 | 2.6 |
| official NVFP4 | precise | q8 | 32K | 520 | 39.2 | 15.5 | 1.9 |
| official NVFP4 | precise | mix | 32K | 522 | 39.5 | 15.3 | 1.9 |
| official NVFP4 | precise | q4 | 32K | 525 | 39.8 | 15.2 | 1.9 |
| official NVFP4 | precise | mix | 128K | 364 | 26.8 | 15.5 | 2.6 |
| Q4_K_XL | precise (fallback) | f16 | 32K | 320 | 18.2 | 15.2 | 4.6 |
| Q4_K_XL | precise (fallback) | q8 | 32K | 360 | 19.7 | 15.4 | 3.9 |
| Q4_K_XL | precise (fallback) | mix | 32K | 360 | 19.7 | 15.2 | 3.9 |
| Q4_K_XL | precise (fallback) | q4 | 32K | 389 | 20.4 | 15.5 | 3.5 |
| Q4_K_XL | precise (fallback) | mix | 128K | 277 | 16.0 | 15.7 | 4.6 |
| Q4_K_XL | precise (fallback) | q4 | 128K | 278 | 16.1 | 15.3 | 4.6 |
| IQ3_XXS | fast | f16 | 32K | 927 | 52.9 | 13.9 | 0.2 |
| IQ3_XXS | fast | q8 | 32K | 890 | 55.0 | 13.4 | 0.2 |
| IQ3_XXS | fast | mix | 32K | 897 | 55.6 | 13.3 | 0.2 |
| IQ3_XXS | fast | q4 | 32K | 906 | 56.1 | 13.2 | 0.2 |
| IQ3_XXS | fast | q8 | 128K | 625 | 36.6 | 15.0 | 0.2 |
| IQ3_XXS | fast | mix | 128K | 607 | 36.7 | 14.2 | 0.2 |
| IQ3_XXS | fast | q4 | 128K | 639 | 38.6 | 14.0 | 0.2 |
| IQ3_XXS | fast | mix | 256K | 460 | 26.7 | 15.3 | 0.2 |
| IQ3_XXS | fast | q4 | 256K | 462 | 27.1 | 15.2 | 0.2 |
| IQ2_XXS | ultra-fast | f16 | 32K | 873 | 55.3 | 10.4 | 0.2 |
| IQ2_XXS | ultra-fast | q8 | 32K | 840 | 57.6 | 9.9 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 32K | 844 | 58.3 | 9.8 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 32K | 854 | 58.9 | 9.7 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 128K | 612 | 39.1 | 10.7 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 128K | 614 | 39.9 | 10.5 | 0.2 |
| IQ2_XXS | ultra-fast | mix | 256K | 446 | 27.3 | 11.8 | 0.2 |
| IQ2_XXS | ultra-fast | q4 | 256K | 448 | 27.8 | 11.7 | 0.2 |

One run per configuration, with the PC idle.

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
| official NVFP4 | precise | f16 | 97.6% | +0.0008 |
| official NVFP4 | precise | q8 | 97.6% | +0.0018 |
| official NVFP4 | precise | mix | 97.5% | +0.0011 |
| official NVFP4 | precise | q4 | 97.2% | +0.0015 |
| Q4_K_XL | precise (fallback) | f16 | 98.4% | +0.0009 |
| Q4_K_XL | precise (fallback) | q8 | 98.4% | +0.0005 |
| Q4_K_XL | precise (fallback) | mix | 98.4% | +0.0009 |
| Q4_K_XL | precise (fallback) | q4 | 98.1% | +0.0013 |
| IQ3_XXS | fast | f16 | 96.5% | +0.0046 |
| IQ3_XXS | fast | q8 | 96.6% | +0.0044 |
| IQ3_XXS | fast | mix | 96.6% | +0.0047 |
| IQ3_XXS | fast | q4 | 96.5% | +0.0050 |
| IQ2_XXS | ultra-fast | f16 | 93.3% | +0.0211 |
| IQ2_XXS | ultra-fast | q8 | 93.4% | +0.0208 |
| IQ2_XXS | ultra-fast | mix | 93.3% | +0.0207 |
| IQ2_XXS | ultra-fast | q4 | 93.3% | +0.0224 |

![Quality of every configuration](quality.png)

- **Q4_K_XL** is practically the 8-bit model: its experts are the original NVFP4 weights, plus layers 20-23 in Q8_0.
- **Official NVFP4**, which also stores layers 20-23 in NVFP4, stays close: 97.2-97.6% same top-1 token against
  98.1-98.4% for Q4_K_XL, and an extra loss of 0.0008-0.0018 nats per token, a third or less of what IQ3_XXS costs.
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
