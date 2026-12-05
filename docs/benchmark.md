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
measured below on 2026-12-04, on the IQ3_XXS file and the same card, and compares the two engines with the memory at
the same number of bits; the assumptions are stated. The chart is regenerated with
`python -I tools/plot_session.py docs/session.png`.

![A day on a large codebase and the memory at 256K tokens](session.png)

**Assumptions.** A day with Claude Code on a large codebase: the conversation grows to 131,072 tokens (128K), the
model writes 24,000 tokens in all (for example 30 answers of about 800 tokens, reasoning included), and the session
is resumed 3 times after a restart (after lunch, after a PC reboot, the next morning). For simplicity the speeds
measured at 128K tokens are used for the whole day: the conversation is shorter earlier in the day, so the real times
are a little lower for both engines. A resume is the time from the server start to the answer, measured with a
128K-token conversation.

| | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit |
|---|---|---|---|---|
| reading 128K tokens once | 131,072 / 907 = 145 s | 131,072 / 1,051 = 125 s | 131,072 / 941 = 139 s | 131,072 / 1,028 = 128 s |
| writing 24,000 tokens | 24,000 / 45.2 = 531 s | 24,000 / 41.8 = 574 s | 24,000 / 52.1 = 461 s | 24,000 / 40.8 = 588 s |
| 3 resumes | 3 × 9.3 = 28 s | 3 × 139.9 = 420 s; 3 × (6.4 + 16.1) = 68 s with the slot saved by hand | 3 × 8.2 = 25 s | 3 × 139.6 = 419 s; 3 × (3.6 + 16.5) = 60 s with the slot by hand |
| **total** | **704 s (11.7 min)** | **1,119 s (18.6 min)**; 767 s (12.8 min) with the slot by hand | **625 s (10.4 min)** | **1,135 s (18.9 min)**; 776 s (12.9 min) with the slot by hand |

- llama.cpp reads the conversation once 11-20 s faster; Inkwell writes the day's answers 43-127 s faster, because at
  128K tokens it generates 8-28% faster.
- Each resume costs Inkwell 8-9 s and llama.cpp 140 s. With a manual slot save before every shutdown llama.cpp gets
  down to 20-23 s per resume (save, start, restore, answer), still behind. That save is an HTTP call specific to
  llama-server: Claude Code and pi do not make it, and a crash skips it.

**Memory quality, in practice.** ΔNLL measures how much less sure the model becomes of the right word; +0.0017
(4-bit memory) is about 0.17% more perplexity, invisible in a single answer. For scale, compare it with the other
costs measured here: going from 4-bit to 3-bit weights costs +0.0046, 4-bit memory about a third of that, 8-bit memory
(+0.0004) about a tenth. (These costs were measured on the previous corpus; the scripts in [Reproducing](#reproducing)
measure them again on the fixed one.) At 256K tokens, bit for bit: with 4-bit memory Inkwell writes at 42.7 tokens/s
and llama.cpp at 30.7; with 8-bit memory llama.cpp no longer fits on the card (3.8 tokens/s writing, 60 reading: 73
minutes to read 256K tokens again, computed), while Inkwell moves 2 GB of experts to RAM and writes at 26.4 tokens/s.
Inkwell also has the mixed memory (+0.0005, about 0.1 GB more than 4 bits), which writes at 38.8 tokens/s at 256K;
llama.cpp does not have this format.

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

Measured with Inkwell v0.4 on 2026-12-02; v0.5 and v0.6 read prompts faster: the numbers at the same bit depth are in [Inkwell 0.6 and llama.cpp](#inkwell-06-and-llamacpp-same-bits) and [Long context](#long-context-inkwell-and-llamacpp). Same files, same card, tokens/s. Both with KV q8 (Inkwell's default mixed KV is slightly faster). For the files that do not fit in 16 GB, llama.cpp keeps the experts of some layers on the CPU (`-ncmoe N`, the best of the values tried is shown) and Inkwell reads part of the experts from RAM over PCIe.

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

## Inkwell 0.6 and llama.cpp, same bits

Same file (UD-IQ3_XXS), same card, measured on 2026-12-05 with nothing else on the GPU (1.1-1.2 GB of VRAM used by
Windows during the runs), one engine at a time.
- **Inkwell 0.6** (commit 20d3f0e): `bench/bench.ps1 speed`, median of 3 runs, prompt from the llama.cpp v1.1.0
  source corpus, 128 generated tokens.
- **llama.cpp**: llama-server b12858 (CUDA, flash attention on, `-ngl 999`, `-np 1`). Median of 3 requests, timings
  from the server itself. The prompt is the same source tree as token ids, with prompt caching off and 128 generated
  tokens.

Memory at the same number of bits: Inkwell's `q8` against `q8_0`, `q4` against `q4_0` (the same format: groups of 32
values with a 16-bit scale). Tokens/s.

| memory | context | prompt: Inkwell 0.6 | prompt: llama.cpp | generation: Inkwell 0.6 | generation: llama.cpp |
|---|---|---|---|---|---|
| 8 bits | 32K | **1,861** (+34%) | 1,389 | **68.5** (+19%) | 57.6 |
| 8 bits | 128K | **1,321** (+24%) | 1,068 | **52.7** (+24%) | 42.6 |
| 4 bits | 32K | **1,869** (+31%) | 1,428 | **71.5** (+22%) | 58.4 |
| 4 bits | 128K | **1,461** (+36%) | 1,075 | **60.3** (+40%) | 43.0 |
| mixed (Inkwell only) | 32K | 1,864 | — | 70.8 | — |
| mixed (Inkwell only) | 128K | 1,458 | — | 59.0 | — |

Quality of this build:
- ppl ΔNLL against UD-Q8_K_XL with 8-bit / mixed / 4-bit memory: +0.0058 / +0.0056 / +0.0056. The noise band of
  repeated runs is +0.0057 to +0.0067.
- Needle in a haystack at 128K: 3 of 3.

What changed in v0.6, and what was tried and dropped, is in
[the history, chapter 7](history.md#7-v06-every-part-of-the-token-and-what-did-not-work). The longer contexts below
(256K, 393K) and the restart times were measured with v0.5.

## Long context: Inkwell and llama.cpp

![Inkwell and llama.cpp with a long context](longctx.png)

Same file (UD-IQ3_XXS), same card, measured on 2026-12-04: Inkwell 0.5 and llama.cpp from Unsloth's build b12858
(CUDA 13, flash attention on, `-ngl 999`). Every comparison uses the memory at the same number of bits for both
engines: Inkwell's `q8` and llama.cpp's `q8_0`, `q4` and `q4_0`, are the same format (groups of 32 values with a
16-bit scale), so the same quality. Both engines read the same text, the llama.cpp sources at a fixed commit (the
corpus of [Reproducing](#reproducing)). No other program was using the GPU.

- **Speed**, prompt / generation in tokens/s. Inkwell: `inkwell matrix`, median of 2 runs. llama.cpp: the timings
  llama-server prints for each request during the needle tests (median of 3 requests).

  | context | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit | Inkwell, mixed (Inkwell only) |
  |---|---|---|---|---|---|
  | 32K | 1,097 / 60.4 | 1,386 / 57.3 | 1,094 / 63.0 | 1,389 / 57.5 | 1,099 / 56.3 |
  | 64K | not measured | 1,256 / 51.5 | not measured | 1,259 / 51.2 | not measured |
  | 128K | 907 / 45.2 | 1,051 / 41.8 | 941 / 52.1 | 1,028 / 40.8 | 867 / 50.6 |
  | 256K | 202 / 26.4 (2.1 GB of experts in RAM) | 60 / 3.8 (\*) | 789 / 42.7 | 693 / 30.7 (\*\*) | 785 / 38.8 |

  Bit for bit, llama.cpp reads new prompts 26% faster at 32K and 9-16% faster at 128K; Inkwell writes 5-10% faster
  at 32K, 8-28% at 128K and 39% at 256K, and reads faster at 256K. The mixed column was measured once, with the same
  code, on 2026-12-04.

  **Why llama-server and not llama-bench.** `llama-bench` measures prompts in a separate program; at 128K tokens with
  8-bit memory it gave 807 tokens/s, while llama-server read the same length at 1,051 in three requests out of three.
  The other points agree within a few percent (llama-bench, prompt / generation: 1,451 / 58.9 and 1,430 / 57.1 at
  32K, 1,084 / 41.7 at 128K with 4-bit memory, 797 / 30.4 at 256K). llama-server is the program people run, so its
  numbers are the ones compared.

  (\*) 8-bit memory at 256K does not fit on the card with every layer on the GPU and spills into system memory:
  measured with `llama-bench` on 2026-12-02, not again, because reading 256K tokens at 60 tokens/s takes over an
  hour per run.

  (\*\*) **llama-server slows down at 256K.** On the same server, the three needle questions at 256K tokens (each a
  new 261K-token prompt, `cache_prompt: false`) were read at 693, then 365, then 201 tokens/s, and took 384, 734 and
  1,311 s; generation stayed at about 30.5 tokens/s. The cause was not investigated; the server's prompt cache in
  system memory (`--cache-ram`, on by default) is a likely suspect. The table shows the first request. Inkwell read
  the same three prompts in 337-345 s each.
- **Memory quality**: the cost of each format, measured by Inkwell over 48K tokens against 16-bit memory on the
  previous corpus: 8-bit +0.0004, mixed +0.0005, 4-bit +0.0017 nats per token. For the 8-bit and 4-bit formats the
  same number holds for llama.cpp, because the format is the same. The mixed memory (the latest 8,192 tokens at 8
  bits, older ones at 4 bits) exists only in Inkwell: it costs almost as little as 8 bits and takes about 0.1 GB more
  than 4 bits (VRAM at 256K: 15.3 against 15.2 GiB).
- **Needle in a haystack**: a number hidden at 10%, 50% and 90% of a text made of code and documentation, asked for
  at the end, the same texts for both engines (`reasoning_effort: low`, 600 tokens to answer):

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell, 8-bit | 3/3 | 3/3 | 3/3 (162-187 s each) | - |
  | llama.cpp, 8-bit | 3/3 | 3/3 | 3/3 (129-132 s) | - |
  | Inkwell, 4-bit | 3/3 | 3/3 | 3/3 (141-144 s) | 3/3 (337-345 s) |
  | llama.cpp, 4-bit | 3/3 | 3/3 | 3/3 (134-138 s) | 3/3 (384, 734, 1,311 s) |

  21 of 21 for both. 8-bit memory at 256K was left out: llama.cpp does not fit, and Inkwell would read with 2 GB of
  experts in RAM.
- **Resume after a restart**: a 128K-token prompt and a question, then the server is stopped and started again and
  the same prompt comes with a second question.

  | | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit |
  |---|---|---|---|---|
  | first request | 151.5 s | 131.5 s | 144.6 s | 130.6 s |
  | state saved to disk | automatic, 3.04 GB | by hand (`/slots/0?action=save`): 6.4 s, 2.66 GB | automatic, 1.97 GB | by hand: 3.6 s, 1.42 GB |
  | server start | 6.3 s | 11.0 s | 5.8 s | 11.0 s |
  | restore | automatic, 0.8 s inside the request | by hand (`action=restore`): 2.1 s | automatic | by hand: 1.7 s |
  | answer | 3.0 s | 3.0 s | 2.5 s | 3.8 s |
  | **from start to answer** | **9.3 s** | **16.1 s** | **8.2 s** | **16.5 s** |
  | without the manual save and restore | the same | 139.9 s (reads everything again) | the same | 139.6 s |
- **Largest context with every layer on the GPU** (a short request after the start):

  | | context | starts | experts in RAM | generation, short prompt |
  |---|---|---|---|---|
  | Inkwell, 4-bit | 327,680 | yes | 0.24 GB | 65.7 tokens/s |
  | Inkwell, 4-bit | 393,216 | yes | 0.97 GB | 53.2 tokens/s |
  | Inkwell, 8-bit | 327,680 | yes | 2.76 GB | 35.9 tokens/s |
  | Inkwell, 8-bit | 393,216 | yes | 3.83 GB | 30.2 tokens/s |
  | llama.cpp, 4-bit (2026-12-03) | 327,680 | yes | - | - |
  | llama.cpp, 4-bit (2026-12-03) | 393,216 | refused | - | - |
  | llama.cpp, 8-bit | 262,144 and 327,680 | yes, with "failed to fit params to free device memory": it runs from system memory | - | 5.9 tokens/s |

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

What v0.5 did with a kernel profiler (Nsight Compute): the attention kernels used 3-25% of the card's memory
bandwidth (byte-by-byte loads of the compressed memory, shared-memory bank conflicts, a decode grid sized for the
maximum context instead of the current one) and the expert multiplications waited on memory at every step. After the
rewrite (vector loads, `ldmatrix`, two blocks per SM, key splits in whole waves, loads issued two steps ahead) a
128K-token prompt reads about 1.5 times faster and generation at 128K is about 1.35 times faster. What is left: up to
128K tokens llama.cpp still reads new prompts 9-26% faster on IQ3_XXS.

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

`bench/bench.sh` (Linux, macOS, Git Bash) and `bench\bench.ps1` (Windows PowerShell) run the same measurements the same
way on any machine and write the results to `bench/results/<date>_<commit>/`:

```powershell
cargo build --release
.\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # prompt and generation speed
.\bench\bench.ps1 ref -ModelRef models\Inkling-2-Mini-UD-Q8_K_XL.gguf               # once: the quality reference
.\bench\bench.ps1 quality -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf              # same top-1 token and ΔNLL
.\bench\bench.ps1 noise -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # how much ppl moves between runs
.\bench\bench.ps1 niah -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                 # needle in a haystack at 128K
.\bench\bench.ps1 all -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                  # everything above but ref
```

```bash
cargo build --release
MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf bench/bench.sh all
MODEL_REF=models/Inkling-2-Mini-UD-Q8_K_XL.gguf bench/bench.sh ref
```

What makes the numbers comparable between machines and runs:

- **Fixed corpus.** The text is the llama.cpp source tree at tag `v1.1.0` (commit `1715275226`), cloned into
  `bench/corpus/` without line-ending conversion; the scripts check the commit and that no file changed. Files are
  named relative to the corpus folder with `/`, so the text is the same on Windows and Linux.
- **Several runs.** Every speed is measured `-Repeat` / `REPEAT` times (default 3); the summary gives the median and
  the range (min-max). One run can be off by 10% (a background program, the GPU clock): look at the range before
  trusting a difference.
- **A noise band for quality.** `noise` repeats the same ppl run (default 3 times, q4 KV). The GPU does not add
  numbers in a fixed order, so ΔNLL moves by about ±0.0005 between identical runs; two builds whose ΔNLL differ by
  less than the band are equal.
- **The reference is rebuilt, not shipped.** `ref` runs UD-Q8_K_XL with f16 KV over the first 32,768 corpus tokens
  and saves its predictions in `bench/corpus/ref_q8xl_32k.bin` (256 KB). It needs that 23 GB file once.
- **The environment is recorded.** `env.json` holds the Inkwell commit (and whether the tree had changes), the model,
  the corpus, the GPU name, driver, maximum clocks, temperature and any other program using the GPU (the scripts warn
  when there is one).

Settings: `-Kvs` / `KVS` (default `q8 mix q4`), `-Ctxs` / `CTXS` (default `32768 131072`), `-NiahCtx` / `NIAH_CTX`,
`-Inkwell` / `INKWELL` (default `target/release/inkwell`), `-Out` / `OUT`. Paths not given come from `inkwell.json`.

The single commands still work on their own:

```powershell
inkwell matrix <model.gguf> mix 32768 <label>          # one JSON line: prompt and generation speed, VRAM, RAM
inkwell ppl --model <ref.gguf> --n 32768 --kv f16 --save ref.bin
inkwell ppl --model <model.gguf> --n 32768 --kv mix --ref ref.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

The corpus is set with `--corpus`, `INKWELL_CORPUS` or `corpus` in `inkwell.json`. Numbers measured on the old
corpus (the Unsloth copy of llama.cpp, with absolute file paths in the text) are not comparable with the ones from
the scripts.
