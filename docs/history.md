# How Inkwell got here: the history of the strategies

*[Leggi in italiano](storia.md) · [back to the README](../README.md) · [the history in pictures](https://fullo.github.io/inkwell/)*

This page tells, version by version, which problem each change solved, why the idea works and what was measured. It
is written to be studied, like the [teaching console](../README.md#teaching-console): every chapter ends with a few
questions, and the answers are hidden in blocks you can open.

**By the end you will know:**

- why writing a token is limited by memory and not by arithmetic, and how to compute the ceiling for your card;
- why reading a prompt is the opposite: limited by arithmetic, and how the tensor cores help;
- what the KV cache is, why it grows, and what it costs to compress it to 8 or 4 bits;
- how a long conversation can be resumed in seconds after a restart;
- why "the same kernel, written better" gave Inkwell 0.5 about 1.5 times faster prompts and 1.35 times faster
  generation at 128K tokens;
- how v0.6 overtook llama.cpp in prompt reading too, which changes did not work, and why two targets were missed;
- how v0.7.4 moves experts between RAM and the card while the model writes, and why since then writing speed no
  longer depends on the topic;
- how to check that a faster engine did not get worse.

**What you need to know first:** what a neural network layer is (weights multiplied by numbers), that a graphics
card (GPU) has its own memory (VRAM), and how to run a command in a terminal. Terms are explained the first time
they appear and collected in the [glossary](#glossary).

**Suggested reading path:**

1. [The model in one picture](#the-model-in-one-picture) and [chapter 1](#1-writing-a-token-is-a-memory-problem):
   the two ideas everything else rests on.
2. Chapters [2](#2-reading-a-prompt-is-an-arithmetic-problem) to [5](#5-resuming-without-reading-again): the
   strategies, in the order they were adopted.
3. [Chapter 6](#6-v05-the-same-kernels-written-for-the-hardware): what a kernel profiler found, and how the
   kernels were rewritten.
4. [Chapter 7](#7-v06-every-part-of-the-token-and-what-did-not-work): the v0.6 changes, the ones that failed and
   the targets that were missed.
5. [Chapter 8](#8-v07-the-experts-that-work-most-stay-on-the-card): v0.7, which weights to keep on the card when they
   do not all fit, and what changes for someone who uses Inkwell from an agent.
6. [Chapter 9](#9-how-we-check-that-faster-did-not-become-worse) and [Try it yourself](#try-it-yourself): how to
   measure, on your own PC.
7. [Chapter 10](#10-v071v073-inkwell-on-a-mac): the second engine, for Macs with Apple chips.
8. [Chapter 11](#11-v074-the-experts-move-while-the-model-writes): v0.7.4, the expert cache that follows the
   conversation.
9. [Chapter 12](#12-a-stopped-experiment-writing-several-tokens-in-one-step): an idea tried and stopped, speculative
   decoding, and why it gains little with a model made of experts.

All numbers, except those of chapter 10 (measured on a Mac, as it says), come from measurements on one machine:
AMD Ryzen 5 3600, 48 GB RAM, NVIDIA RTX 5060 Ti 16 GB, Windows 11, with the model file UD-IQ3_XXS unless stated
otherwise. When a number is computed from measurements rather than
measured, the page says so.

## Timeline

```mermaid
timeline
    title Inkwell, versions
    v0.1.0 (2026-12-01) : CPU reference, CUDA decode with one graph per token
                        : batched prefill, compressed KV (8, 4, mixed bits)
                        : disk KV cache, OpenAI and Ollama server
    v0.2.0 (2026-12-02) : precise mode on the official NVFP4 weights
                        : Anthropic API for Claude Code, teaching console
    v0.3.0 (2026-12-02) : ultra-fast mode for 12 GB cards
    v0.4.0 (2026-12-02) : prompt reading on the int8 tensor cores
                        : checkpoints on request (cache_control)
    v0.5.0 (2026-12-04) : attention and matrix kernels rewritten after profiling
                        : reproducible benchmarks
    v0.6.0 (2026-12-05) : faster than llama.cpp at the same bits, prompt and generation
                        : integer attention, new expert kernel, loop guard
    v0.7.0 (2026-12-10) : only the least used experts in RAM, one by one
                        : block copy to the card while reading the prompt
    v0.7.1 (2026-12-11) : a second engine for Macs with Apple chips (Metal)
    v0.7.3 (2026-12-12) : faster Mac, compressed KV on Metal too
    v0.7.4 (2026-12-12) : expert cache managed by the card (CUDA)
                        : comparison with llama.cpp on the Mac
```

![Inkwell's speed by version, and llama.cpp](history_speed.png)

The chart is drawn by `tools/plot_history.py` from the measurements listed in it. The first long-context
measurements were made before v0.4 (2026-12-02, with the v0.2-v0.3 engine); the first version only has short-context
numbers, in the commit messages.

## The model in one picture

Inkling-2-Mini has 24 layers of weights, but the middle 12 (layers 6 to 17) are applied three times. So each token
goes through **48 layer passes**. Each pass has two parts:

- **attention**: the token looks back at the earlier tokens. In 40 of the 48 passes it looks only at the last 1,024
  tokens (a *sliding window*); in 8 passes (layers 5 and 23, and layers 11 and 17 in each of the three loops) it
  looks at **all** of them (*global* layers);
- **experts** (*mixture of experts*, MoE): a small router picks 8 of 128 expert networks, and only those 8 run.

```mermaid
flowchart LR
    E[token<br/>embedding] --> L0[layers 0-5<br/>once]
    L0 --> LOOP[layers 6-17<br/>three times]
    LOOP --> L18[layers 18-23<br/>once]
    L18 --> O[next-token<br/>probabilities]
    subgraph pass [each of the 48 passes]
      A[attention:<br/>window of 1,024 tokens<br/>or all tokens in 8 passes] --> X[router picks<br/>8 of 128 experts]
    end
```

## 1. Writing a token is a memory problem

**The problem in one sentence:** to write each new token the card must read the model's weights again, and reading
is slower than computing.

**The idea.** Count bytes, not operations. For each generated token the engine reads about 2.8 GB of weights (only
the 8 chosen experts, but in all 48 passes). The card reads its memory at about 420 GB/s (measured). So:

> **ceiling = bandwidth / bytes read per token = 420 GB/s / 2.8 GB ≈ 150 tokens/s**

No arithmetic trick can beat this number; only reading fewer bytes can.

**An analogy.** Think of memory bandwidth as the width of a motorway between a warehouse (the VRAM) and a factory (the
arithmetic units). The factory can assemble far more than the motorway can deliver, so the trucks set the pace. A
wider motorway, or smaller boxes, means more finished products per hour. The analogy stops working in one place:
on a real motorway trucks can wait in a car park near the factory, while on a GPU data that is not used straight away
has to be fetched again. That is why v0.1 put its effort into:

- **reading less**: weights stay compressed (2-4 bits per value) and are expanded only inside the chip, where they
  are used;
- **reading once**: several steps are merged into one kernel (*kernel fusion*), so intermediate results do not go
  back to memory;
- **never waiting**: the whole token is recorded once as a *CUDA graph* (CUDA is NVIDIA's way of programming its
  cards; a graph is a recording of many GPU programs) and replayed, and the next token is picked
  on the card, so the PC's processor is never in the loop.

```mermaid
flowchart LR
    W[(weights in VRAM<br/>~2.8 GB read per token)] -->|420 GB/s| K[kernels<br/>expand and multiply]
    KV[(KV cache<br/>grows with the text)] -->|read every token| K
    K --> T[one token]
    T -->|stays on the GPU| K
```

**What we measured (v0.1, short context, in the commit history):** the first CUDA engine wrote 40 tokens/s; fused
kernels brought it to 58.8; computing the experts with 8-bit integer dot products (the GPU's *dp4a* instruction,
which multiplies four pairs of 8-bit numbers at once) brought it to 64.5.

**And the KV cache.** The memory of the conversation is read at every token too. With 4-bit KV each token costs 9 KB
in the 8 global passes, so at 128K tokens about 1.2 GB more is read per token (computed: 131,072 × 9,216 bytes). The
ceiling at 128K becomes about 420 / (2.8 + 1.2) ≈ 105 tokens/s (computed); v0.5 measures 52.

**What can go wrong for quality:** nothing in the idea itself. Fused kernels must compute the same thing as the
separate steps; that is checked against a plain CPU implementation of the model (chapter 9).

<details><summary><b>Question 1.1</b> Your card has 448 GB/s and the model reads 2.8 GB per token. What is the
highest possible speed, and why will you never reach it?</summary>

448 / 2.8 = 160 tokens/s. You will not reach it because the card never reads memory at its full peak (about 420 GB/s
measured here), the KV cache adds bytes as the text grows, and small kernels leave gaps between them.
</details>

<details><summary><b>Question 1.2</b> Generation slows down as the conversation grows. Using the idea of bytes per
token, why is the slowdown a straight line in 1/speed?</summary>

Time per token = (weight bytes + KV bytes per token × tokens in memory) / bandwidth. That is a + b·n: a constant
plus a term that grows linearly with n. Inkpen uses exactly this line to predict the speed at any context length.
</details>

<details><summary><b>Question 1.3</b> Why does compressing the weights from 4 to 3 bits make generation faster, even
though the card then has to expand them?</summary>

Because expanding happens inside the chip, which has arithmetic to spare, while reading from memory is the
bottleneck. Fewer bytes read means more tokens per second.
</details>

## 2. Reading a prompt is an arithmetic problem

**The problem in one sentence:** when you send a long document, all its tokens can be processed together, and then
the limit is no longer memory but arithmetic.

**The idea.** In *prefill* (reading the prompt) the engine takes 512 tokens at a time. Each weight read from memory
now serves 512 tokens instead of one, so memory stops being the limit and the multiplications become the work. Graphics
cards have special units for this, the **tensor cores**, which multiply small matrices in one instruction. In v0.4
Inkwell started to expand the compressed weights into 8-bit integers and multiply them on the int8 tensor cores.

```mermaid
flowchart TB
    subgraph decode [generation: one token at a time]
      d1[read 2.8 GB of weights] --> d2[use each weight once]
    end
    subgraph prefill [prompt: 512 tokens at a time]
      p1[read the weights once] --> p2[use each weight 512 times<br/>on the tensor cores]
    end
```

**The simple calculation.** Reading 512 tokens costs the same weight reads as writing one token, but 512 times the
multiplications: that is why the prompt is limited by how fast the card multiplies, not by how fast it reads.

**An analogy.** The tensor cores work like an assembly line: once the parts are on the belt, the line produces a
whole batch with each movement, instead of one item at a time by hand. Prefill fills the belt with 512 tokens, so
each delivery of weights feeds many products. The analogy has a limit: a real line can run with a single part on the
belt, while a tensor core works on a block of numbers of fixed size and gains nothing from a single token, which is
why it does not help generation.

**What we measured:** v0.1 read 345, then 467 tokens/s on a 1,000-token prompt (commit history). v0.4, with the int8
tensor cores, read a 512-token prompt at 1,068 tokens/s; at 32K tokens prompt reading went from 471 to 906 tokens/s
(4-bit KV), about twice as fast.

**What can go wrong for quality:** the activations (the numbers flowing between layers) are rounded to 8 bits with
one scale every 32 values before the multiplication. The check: perplexity (how surprised the model is by a real
text; lower is better) against the 8-bit reference model stayed
the same within noise (chapter 9).

<details><summary><b>Question 2.1</b> Why does prefill take 512 tokens at a time and not the whole prompt at
once?</summary>

Memory. The intermediate results of a chunk must fit in VRAM next to the weights and the KV cache. 1,024-token chunks
were tried: 10-15% faster, but 0.4 GB more VRAM, which means about 45K fewer tokens of context.
</details>

<details><summary><b>Question 2.2</b> In generation a faster tensor core would not help. Why?</summary>

Because in generation each weight is used for one token only: the card spends its time waiting for memory, not
multiplying.
</details>

## 3. The KV cache: compress the memory before the weights

**The problem in one sentence:** the memory of the conversation grows with every token, and at 256K tokens it no
longer fits next to the weights.

**The idea.** For every token the model keeps two vectors per layer, the *keys* and *values* (KV), so that later
tokens can look back at it.

**An analogy.** The KV cache is like the notes you take while reading a long book: to answer a question about chapter
3 you look at your notes instead of reading chapter 3 again. Writing the notes in shorthand (8 or 4 bits) takes less
paper but loses some detail; the mixed format writes the last pages in full and the older ones in shorthand. The
analogy stops working because the model does not choose what to note down: it keeps notes on every token, and in
the global layers it rereads all of them for every new word. Inkwell stores them compressed, in groups of 32 values with one 16-bit scale per group:

- with **8 bits** per value (called `q8`), each token takes 17 KB in the 8 global passes;
- with **4 bits** per value (`q4`), each token takes 9 KB;
- the **mixed** format keeps the latest 8,192 tokens at 8 bits, because those are the ones the model looks at the
  most, and stores the older ones at 4 bits.

Only the 8 global passes need this: the 40 sliding-window passes keep at most 1,024 tokens, a fixed 250 MB.
A sliding window is like remembering only the last few pages you read: it costs a fixed amount of memory however long
the book is. It works for most passes because the global passes keep the whole text for the model to consult.

```mermaid
flowchart LR
    subgraph mixed [mixed KV, one global layer]
      OLD[older tokens<br/>4 bits] --- NEW[latest 8,192 tokens<br/>8 bits, in a ring]
    end
    NEW -->|when a token gets old<br/>it stays only in 4 bits| OLD
```

**The simple calculation.** 256K tokens × 9 KB = about 2.3 GB at 4 bits, against 8.6 GB at 16 bits (computed). On a
16 GB card with 11.7 GB of weights, only the compressed versions fit.

**What we measured:** the cost in quality against 16-bit memory, over 48K tokens, as ΔNLL (how much more
"surprised" the model is by the real text, in nats per token, a unit of information like bits: +0.001 is about 0.1% more perplexity): 8-bit +0.0004,
mixed +0.0005, 4-bit +0.0017. For scale, moving the weights from 4 to 3 bits costs +0.0046. So the memory is compressed first,
the weights last.

**What can go wrong for quality:** 4 bits are coarse for values that differ a lot within a group; the error grows
with long answers. That is why the mixed format keeps the recent past at 8 bits.

**Rounding, in everyday terms.** Quantization is like rounding prices to the nearest 5 cents: every single price
changes very little, but over a long receipt the small differences add up. A scale per group of 32 values is like
choosing, for each shelf, whether to round to cents or to euros, depending on the prices on that shelf. Where the
analogy stops working: a receipt only adds the errors, while the model multiplies them through 48 passes, which is
why small differences in ΔNLL are measured with care.

<details><summary><b>Question 3.1</b> Why does the mixed KV keep the <i>latest</i> tokens at 8 bits, and not the
first ones?</summary>

Because most of the attention goes to recent text: the answer usually depends more on the last few paragraphs than on
the start. Spending bits there costs little memory (a *ring*: a fixed-size buffer that overwrites its oldest entry) and protects what matters most.
</details>

<details><summary><b>Question 3.2</b> llama.cpp's q8_0 and Inkwell's q8 are said to give "the same quality". What
makes that true?</summary>

The format is the same: groups of 32 values with a 16-bit scale. The same numbers are stored, so the model sees the
same memory.
</details>

## 4. Two weight formats: precise (NVFP4) and ultra-fast

**The problem in one sentence:** a smaller weight file is faster but less accurate, and the right trade-off depends
on how long the conversation is.

**The idea.** The model was released with its experts in **NVFP4**, a 4-bit format with one scale every 16 values.
Inkwell runs NVFP4 natively (v0.2), so the *precise* mode uses the released experts bit for bit, with no second
rounding. When a conversation no longer fits next to these weights, the server moves to the smaller *fast* file
(IQ3_XXS, about 3 bits); on 12 GB cards it uses the *ultra-fast* file (IQ2_XXS, about 2 bits, v0.3).

**What we measured** (32K tokens, against the 8-bit model): precise 97.5% same top-1 token and ΔNLL +0.0011; fast
96.6% and +0.0047; ultra-fast 93.3% and +0.0207, in 9.8 GiB of VRAM.

**An analogy.** The three files are like the same map printed at three scales: the large one shows every street, the
small one fits in a pocket but merges some side streets. You take the large map while it fits in the bag and switch
to the small one only when it does not. The analogy has a limit: a map loses detail evenly, while a compressed model
can be fine on most words and wrong on a rare one, which is why the comparison is made on tens of thousands of
tokens.

**What can go wrong for quality:** the ultra-fast file picks a different next token about once every 15, against once
every 30 for the fast one. It is used only when asked for or when nothing else fits.

<details><summary><b>Question 4.1</b> Why is "running the released format natively" better than converting it to
another 4-bit format?</summary>

Every conversion rounds the numbers again. Using the format the model was trained and released in keeps exactly the
values its authors published.
</details>

## 5. Resuming without reading again

**The problem in one sentence:** after a restart, a coding agent sends the whole conversation again, and reading
128K tokens takes minutes.

**The idea.** After a long prompt, the state of the model is saved to disk: the KV rows of the global layers and
*checkpoints* at message boundaries (the sliding-window memory and a few small states). A later prompt that starts the
same way reloads the longest saved part and reads only what is new (v0.1). In v0.4 a client can also ask for a
checkpoint at a point of its choice (`cache_control`).

```mermaid
sequenceDiagram
    participant C as client (Claude Code, pi)
    participant I as Inkwell
    participant D as disk (kvcache/)
    C->>I: conversation, 128K tokens
    I->>I: reads it (about 2.5 minutes)
    I->>D: saves the state, by itself
    Note over I: restart, crash, next morning
    C->>I: the same conversation + a new question
    I->>D: finds the longest saved prefix
    D-->>I: state reloaded (0.8 s)
    I->>C: answer (3 s)
```

**What we measured** (v0.5, 128K tokens, server start included): back to an answer in 9.3 s with 8-bit KV and 8.2 s
with 4-bit KV, by itself.

**An analogy.** A checkpoint is a saved bookmark that also remembers your notes: when you come back to the book you
open it at the right page with your notes in hand, instead of reading it again from the first page. The analogy
stops working at one point: a bookmark fits any edition of the book, while a checkpoint is valid only if the text
before it is exactly the same, down to the last character. llama.cpp needs 16.1 s and 16.5 s, but only if someone saved and restored its slot by hand;
otherwise it reads everything again, 140 s.

**What can go wrong for quality:** nothing, if the state is exact: the model gets back the same memory it had. The
risk is a stale file; Inkwell names each file after a *hash* of the prompt it belongs to, a short fingerprint
computed from the text that changes if a single character changes.

<details><summary><b>Question 5.1</b> A checkpoint is saved only at message boundaries. Why not after every
token?</summary>

Each checkpoint costs disk space and time to write, and a client always resends whole messages: a state in the middle
of a message would never be reused.
</details>

## 6. v0.5: the same kernels, written for the hardware

**The problem in one sentence:** at long contexts the attention kernels used only 3-25% of the card's memory
bandwidth, so the GPU waited instead of working.

**The idea.** A kernel profiler (*Nsight Compute*) measures, for one kernel, how much bandwidth it uses, how busy the
arithmetic units are and why its threads stall. It showed four kinds of waste, each with a known fix:

- **byte-by-byte loads.** A kernel runs as thousands of small workers at once, called *threads*. The compressed
  memory was read one byte at a time, so only 5-8 of every 32 bytes the
  memory delivered were used. Fix: each thread reads 16 contiguous bytes at once (*vector loads*).
- **bank conflicts.** Shared memory (a small fast memory inside each processor) is split into 32 banks; when many
  threads write to the same bank they queue. Transposing V with single writes caused 14.7-way conflicts. Fix: keep V
  as it is and let the tensor cores read it transposed with `ldmatrix`, a GPU instruction that loads a small matrix
  straight into the shape the tensor cores need.
- **half-empty waves.** The card has 36 processors (*SMs*); a job of 128 blocks runs in waves of 72 (two per SM), and
  the last wave was almost empty. Fix: split the keys of the global layers into up to 9 slices, so the job is 576
  blocks, whole waves; a small kernel then merges the slices.
- **splits sized for the maximum.** The generation kernel divided the *allocated* context (for example 140K) among
  its blocks even when the text was 4K long. Fix: divide the keys visible now.

**An analogy.** Imagine 36 cashiers (the processors) and 128 customers (the blocks of work), with two customers per
cashier at a time. The first round serves 72 customers, the second only 56, and 16 cashiers wait with nothing to do.
Cutting every customer's shopping into 9 smaller baskets makes 576 baskets, which divide evenly into rounds of 72, and
a last cashier adds up each customer's receipts at the end. The analogy stops working because real shoppers would
not accept the extra step, while on the GPU merging the partial results costs only a fraction of a millisecond.

```mermaid
flowchart LR
    Q[queries of 64 tokens] --> S1[slice 1 of the keys]
    Q --> S2[slice 2]
    Q --> S9[... slice 9]
    S1 --> M[merge: weights by each slice's<br/>maximum, plus the sink]
    S2 --> M
    S9 --> M
    M --> OUT[attention output]
```

**The simple calculation.** Splitting the keys is exact: each slice computes its own maximum m, sum l and weighted
values O; the merge rescales each slice by e^(m_slice − M), where M is the largest maximum, and divides by the
total sum. The *sink* in the diagram is an extra place this model can put attention on when no token deserves it;
it is added once, in the merge. The result is the same as one pass over all keys, up to rounding.

**What we measured:**

| kernel (one global layer, about 130K keys) | v0.4 | v0.5 |
|---|---|---|
| prompt attention, 512 tokens | ~90 ms | 28 ms |
| generation attention, 4-bit KV | 1.49 ms | 0.62 ms |
| generation attention, 8-bit KV | 1.67 ms | 0.94 ms |

In the whole engine, with 4-bit KV: prompt reading 906 → 1,094 tokens/s at 32K and 639 → 941 at 128K; generation
56.1 → 63.0 at 32K and 38.6 → 52.1 at 128K. The expert multiplications also got their loads issued two steps ahead,
and the NVFP4 and Q8_0 ones became 2.2 times faster.

![Inkwell 0.5 and llama.cpp at the same KV bit depth](history_vs_llamacpp.png)

**What can go wrong for quality:** a split or a reordered sum changes the rounding. The engine is not bit-for-bit
deterministic anyway (chapter 9), so the check is statistical: perplexity over many runs and the needle test.

<details><summary><b>Question 6.1</b> Why does reading 16 bytes per thread help, if the total number of bytes is the
same?</summary>

Memory is delivered in 32-byte pieces. If 32 threads each read one byte from different places, the card fetches many
pieces and uses a few bytes of each. If consecutive threads read consecutive 16-byte chunks, every byte fetched is
used.
</details>

<details><summary><b>Question 6.2</b> Splitting the keys into 9 slices adds work (writing partial results and
merging them). Why is it still faster?</summary>

Because without it most of the card sat idle in the last wave. Some extra work spread over all 36 processors costs
less than leaving half of them waiting.
</details>

<details><summary><b>Question 6.3</b> After v0.5, llama.cpp still reads new prompts faster up to 128K tokens, while
Inkwell writes faster. Using chapters 1 and 2, which part of each engine is better tuned?</summary>

Writing is limited by memory: Inkwell reads fewer bytes per token and wastes less bandwidth at long contexts.
Reading a prompt is limited by arithmetic: llama.cpp's matrix kernels keep the tensor cores busier.
</details>

## 7. v0.6: every part of the token, and what did not work

**The problem in one sentence:** after v0.5 llama.cpp still read new prompts about 26% faster, and no single
kernel was left that took most of the time. The rest was spread over many small pieces.

**The plan.** Profile first, then fix the largest piece, measure, keep it only if the quality checks pass, and repeat.
The plan had three targets, written down before starting:
- prompt reading at 32K tokens: at least 1,800 tokens/s;
- generation at 32K tokens: at least 75 tokens/s;
- generation at 128K tokens with 8-bit memory: at least 55 tokens/s.

Two ideas came from studying two other open-source engines for the same model:
- [InklingEngine](https://github.com/ManyGlue0/InklingEngine) (MIT): the shape of the expert multiplication and the
  idea of one large kernel for the whole MoE step. The first one stayed; the second one did not survive the
  measurements (below).
- [octoling](https://github.com/mikan-919/octoling) (MIT).

### Reading the prompt: four fixes, 1,307 → 1,844 tokens/s

A profile of one 2,048-token chunk at about 30K tokens of context showed where the 1.5 seconds went:
- the experts took a third of the time;
- the attention took a fifth;
- one tiny operation took 142 ms, almost a tenth.

| change | why it helps | prompt at 32K, 4-bit memory |
|---|---|---|
| chunks of 2,048 tokens instead of 512 (chosen at startup from the free memory) | each weight read from memory serves four times as many tokens | 1,307 |
| a new expert kernel: 64 weight rows × 64 tokens per block, each thread decodes a whole group of 32 weights | the decoding work (block header, scale, signs) is done once per 32 values instead of four times | 1,533 |
| the short convolution parallel over time | it walked the 2,048 tokens one after the other with 8-18 blocks of threads on a 36-processor card: 142 → 20 ms | 1,681 |
| the dense 8-bit projections on the same new kernel | same results to the last bit, 143 → 105 ms | 1,740 |
| fewer registers per thread for the expert kernel, and a new kernel for the small f32 matrices | 4 blocks per processor instead of 3; the 64-row matrices no longer filled half of a 128-row tile | **1,844** |

**An analogy for the convolution.** A short convolution adds each value to the three before it, with fixed weights.
The old kernel had one worker per column of a spreadsheet, and each worker went down its column from row 1 to row
2,048. But row 1,000 only needs rows 997-999, which are already written in the input, so 128 workers can each take
16 rows of the same column at the same time. The answer is the same, and the sums are computed in the same order.
The analogy stops where a real convolution *feeds back* its own outputs: then the rows really do depend on each
other. This one does not.

**Fewer registers, more workers.** Each processor has a fixed number of *registers*, the fastest memory, shared by
all the threads running on it. A kernel that asks for 168 registers per thread leaves room for only 3 blocks per
processor, so when a block waits for memory there are few others to switch to. Capping the kernel at 128 registers
lets 4 blocks run. The compiler then keeps fewer values at hand, which is a loss, but the extra block hides more of
the waiting.

### Generating tokens: many small pieces

Writing one token at 32K tokens of context took 15.8 ms and read **4.1 GB** of memory (measured with Nsight
Compute). At 448 GB/s that is at least 9.2 ms, so the floor was about 109 tokens/s (computed from the two measured
numbers). The time was spread like this:

```mermaid
pie showData
    title One token at 32K, before v0.6 (ms, measured by removing one kind of kernel at a time)
    "experts (8 of 128)" : 4.6
    "attention projections" : 2.6
    "attention" : 2.1
    "~15 small kernels per layer" : 4.0
    "output head and the rest" : 2.5
```

The numbers come from an **ablation**: the same build is run with one kind of kernel switched off
(`INKWELL_SKIP=name`), and the time it saves is that kernel's cost inside the real token, with its waiting included. The
answers are wrong during such a run, so it measures time only.

What was changed, in order (generation at 32K tokens, 4-bit memory, fastest of 24 blocks of 32 tokens):

| change | why it helps | tokens/s |
|---|---|---|
| (start) | | 63.4 |
| the loop controller's small matrix: one block per output row | it ran as 192 workers for 3.5 MB of weights, at a quarter of the memory speed | ~66 |
| two kernels merged into their neighbours (the router also quantizes the experts' input; the depth mix also runs the short convolution) | every kernel boundary costs about 5 µs while the GPU empties and refills | ~66 |
| the window layers' attention split into 16 slices instead of 8 | 64 blocks left half of the 36 processors idle | ~67 |
| the experts: 4 rows per block instead of 16 | more, smaller blocks keep more reads in flight | ~69 |
| the depth mix on 9 blocks with a barrier instead of one block | one block of 1,024 threads cannot use 36 processors | ~70 |
| **the attention on 4- and 8-bit memory with integer dot products** (below) | | **71.9** |

**The attention: the real limit was the registers.** At 128K tokens with 8-bit memory, the attention of the global
layers is the largest piece of a token. The old kernel turned every stored byte into a floating-point number and
multiplied it by the query in floating point. Nsight Compute showed why it was slow, and it was not the arithmetic
itself:
- it used 168 registers per thread;
- so only 4-6 groups of threads (*warps*) fit on each processor;
- with so few of them, there were not enough memory reads in flight, and the memory ran at about 40% of its speed.

The fix does the dot products **in integers**, with `dp4a`, an instruction that multiplies four pairs of 8-bit
integers and adds them in one step:
- the query is rounded to 8 bits, with one scale for every 16 numbers;
- a 4-bit key is used as it is stored: two numbers per byte, separated with a mask, with no conversion at all;
- an 8-bit key is used as its bytes.

Four `dp4a` per head replace sixteen conversions and sixteen multiplications. With fewer values to keep, the kernel
fits in 128 registers, so twice as many warps run. Results:
- 32K tokens, 4-bit memory: 68.6 → 71.9 tokens/s;
- 128K tokens, 8-bit memory: 48.1 → 53.2 tokens/s.

**The simple calculation.** Take a stored 4-bit key value q (0 to 15, meaning q − 8), a group scale s for the key,
and a query x rounded to x ≈ d·x̂ with x̂ an integer from −127 to 127:

```
key · query ≈ s·d · ( Σ q·x̂  −  8·Σ x̂ )
```

The first sum is what `dp4a` computes from the raw nibbles. The second does not depend on the key, so it is computed
once per query. Only one multiplication by s·d is done in floating point.

**What can go wrong for quality:** rounding the query to 8 bits adds an error of up to half a step out of 127, much
smaller than the 4-bit rounding already in the stored key. It was checked like every other change (chapter 9):
- ppl ΔNLL with 8-bit / mixed / 4-bit memory: +0.0058 / +0.0056 / +0.0056, inside the noise band of +0.0057 to
  +0.0067;
- needle test at 128K tokens: 3 of 3;
- GPU against CPU: the same average gap as before.

### What did not work

These attempts were measured, did not pay off, and were removed. They are kept here because they teach as much as
the ones that worked. The code of each one is saved as a patch.

| attempt | the idea | what happened | why |
|---|---|---|---|
| **one kernel for the whole MoE step** (router, experts' gate/up, activation, down, sum) | five kernel boundaries per layer become one; the GPU never empties | 15.1 ms per token against 14.7 | inside one kernel the steps meet at a barrier, and a barrier only works if every block is on the card at once: at most 144 blocks. The separate kernels launch about 4,600 small ones and keep more reads in flight. The saved boundaries did not make up for it |
| **tensor-core attention for generation** (keys and values turned into 16-bit floats in shared memory, then the matrix units) | the tensor cores do 16×8×16 multiplications in one instruction | on the window layers +0.3% in the real token. On the 4-bit global layers it ran 2× slower | converting the 4-bit memory to 16-bit floats and storing it costs more than the multiplications it saves, and the step runs one block at a time |
| **loading the next weights into the cache early** (while the previous kernel finishes) | the memory idles during the small kernels | no change | |
| **more or fewer rows per block** in the projections | | no change | they already ran at ~88% of the memory speed |

**An analogy for the fused MoE.** A kitchen with five stations (cut, cook, season, plate, serve). With one order slip
per station, every station starts as soon as it has work, and hundreds of small orders keep everyone busy. With a
single slip for the whole meal, every cook must wait at the pass until all the cooks have finished the step, and only
as many cooks as the kitchen can hold at once may work. On this card that limit cost more than the passing of slips
it saved. The analogy stops where on a bigger GPU, or with heavier experts, the balance could tip the other way.

### Against llama.cpp, at the same number of bits

Same file (UD-IQ3_XXS), same card, measured on 2026-12-05 with nothing else on the GPU (1.1-1.2 GB of video memory
used by Windows). Inkwell 0.6: `bench.ps1`, median of 3. llama.cpp: llama-server b12858 (flash attention on), the
server's own timings, median of 3. Tokens/s, prompt / generation:

| memory | context | Inkwell 0.6 | llama.cpp | Inkwell is faster by |
|---|---|---|---|---|
| 8-bit | 32K | 1,861 / 68.5 | 1,389 / 57.6 | 34% / 19% |
| 8-bit | 128K | 1,321 / 52.7 | 1,068 / 42.6 | 24% / 24% |
| 4-bit | 32K | 1,869 / 71.5 | 1,428 / 58.4 | 31% / 22% |
| 4-bit | 128K | 1,461 / 60.3 | 1,075 / 43.0 | 36% / 40% |

Inkwell 0.5 read prompts 21-26% slower than llama.cpp at 32K. Inkwell 0.6 reads them 31-34% faster.

### The targets, honestly

| target | result | |
|---|---|---|
| prompt at 32K ≥ 1,800 tokens/s | 1,861-1,869 | met |
| generation at 32K ≥ 75 tokens/s | 68.5 (8-bit), 71.5 (4-bit) | missed |
| generation at 128K, 8-bit memory, ≥ 55 tokens/s | 52.7 | missed (4-bit: 60.3) |

The generation targets were missed because the remaining time has no single owner:
- the experts already run at about 75% of the memory speed;
- the projections at about 88%;
- what is left is many kernels of a few microseconds each, and the two ideas that would have merged them were slower
  on this card.

The floor computed from the bytes read is about 9-10 ms per token (100-109 tokens/s). Getting closer needs fewer
kernel boundaries without the barrier problem, for example with CUDA's *programmatic dependent launch* used more
aggressively.

<details><summary><b>Question 7.1</b> The convolution was made parallel over time and gave the same result to the
last bit. Under which condition would that not be possible?</summary>

When each output depends on the previous *outputs* (a recurrence), not only on the previous inputs. Then step t
cannot start before step t−1 is finished, and the work has to be organized differently (for example with a parallel
scan).
</details>

<details><summary><b>Question 7.2</b> The integer attention does more work per key in one sense (it rounds the query
first) and is faster. Where does the time go away?</summary>

Into the registers. The old kernel kept 48 floating-point query values per thread and converted every key value. The
new one keeps 24 packed integer words and converts nothing. Fewer registers means more warps per processor, so more
memory reads are in flight while others wait.
</details>

<details><summary><b>Question 7.3</b> Why can a kernel that does strictly less work (the fused MoE step) be
slower?</summary>

Because it can use fewer blocks at once: a barrier needs every block to be on the card together. Memory speed depends
on how many reads are in flight, and fewer blocks means fewer reads waiting at the same time.
</details>

## 8. v0.7: the experts that work most stay on the card

This chapter tells the story of version 0.7. It is mostly about the precise mode, the only one in which part of the
model does not fit on the card. The measurements are in
[measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md); the measurements that
led to the choices are in [2026-12-08_v0.7-hot-experts](measurements/2026-12-08_v0.7-hot-experts/results.md) (H, H2)
and [2026-12-09_v0.7-stage-experts](measurements/2026-12-09_v0.7-stage-experts/results.md) (I, I2).

### The problem

The precise file (the official weights in NVFP4) is 15.6 GB and the card has 16 GB, shared with the memory of the
conversation (the KV cache) and the working buffers. With 32K tokens of context about 1.4 GiB of experts do not fit.
Those weights stay in the PC's memory (RAM), and the card reads them over the PCIe bus. The bus is much slower than
the card's own memory: 13-14 GB/s on this PC (measurement I), against 423-429 GB/s. With v0.6 every GiB in RAM cost
about 5 ms more for every generated token ([measurement A](measurements/2026-12-08_v0.6-v07pre/A-host-gb/results.md)).

Up to v0.6 Inkwell chose *which* weights go to RAM in a simple way: all the experts of a few whole layers (0, 1, 2, 18
and 19), layers that the model goes through once per token.

### The idea: not every expert works the same amount

In every layer Inkling-2-Mini has 128 experts and picks 8 of them for each token. The picks are not even. In 48
requests of 8 kinds (Rust, CUDA and TypeScript code, writing a course, document analysis, data tables, technical
English, tool use), the 11% of experts used least received about 1% of the picks during generation
([measurement F](measurements/2026-12-08_v0.6-v07pre/F-tasks/analysis.md)).

A comparison: in a small library the books asked for every day stay on the counter and the rare ones go to the store
room. If the librarian sent whole shelves to the store room, chosen by where they stand, they would walk there far
more often than if they sent, one by one, only the books nobody asks for.

v0.7 does this:

- a **profile** says how often each expert of each layer was picked. It was built once from the 48 requests and is
  part of the program (`profiles/inkling-2-mini-experts.json`). 36 of the 48 requests are public
  ([prompts.jsonl](measurements/2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl)); the 12 of the "course" and "data
  tables" tasks are not published;
- at startup Inkwell sends to RAM, one by one, the experts that cost least, until the rest fits on the card;
- the kernels no longer find the experts of a layer one after the other: they read the address of each one from a
  small table, on the card or in RAM (`expert_w` in `src/kernels.cu`).

The weights do not change, only where they are kept. That is why quality is the same as v0.6, digit for digit, when
the sums are done in a fixed order (`INKWELL_NO_SPLITK=1`).

### The surprise: the loop makes some experts three times as expensive

The first version chose by frequency of use alone. Generation went up, but prompt reading went down by up to 12%
against v0.6 (measurement H). The reason is Inkling's loop: layers 6 to 17 are run **three times** for every token.
When the model reads a prompt, a block of 512 tokens uses almost all 128 experts of every layer. An expert in RAM in
one of the looped layers therefore crosses the bus three times per block, even if generation rarely picks it.

Back to the comparison: a rare book needed in three lessons on the same day is better kept on the counter.

Now the cost of an expert, per byte, is the sum of two terms:

- how often it is picked for each generated token (from the profile, which already counts the three loop visits);
- how often it is read for each prompt token, that is the visits of its layer divided by the block size, times a
  weight (`INKWELL_EXPERT_PREFILL_WEIGHT`).

We measured the weights 0, 1 and 4. 4 is the best of the three and is the default: with weight 4, 35 experts of the
looped layers stay in RAM instead of 101 (measurement H2).

### The second step: a block copy while reading the prompt

With the choice by frequency alone, the kernels still read the experts straight from RAM over PCIe, every time they
needed them, while reading a prompt. The expert kernel works on tiles of 64 tokens, so an expert picked by more than
64 tokens of the same block was read from RAM more than once.

llama.cpp does it differently. When it has to process a batch of at least 32 tokens, it copies the weights kept in RAM
to the card once, and then computes on the card (you can read it in its code, `ggml-cuda.cu`, function
[`offload_op`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)). While generating,
instead, it computes those experts on the processor.

v0.7 adopts the first half of this idea. For every prompt block of at least 64 tokens, the experts in RAM of a layer
are copied to the card with one bulk transfer (DMA), on a second work queue of the card, while the previous layer
computes. Two buffers of 128 MB take turns: one is read while the other fills. Generation still reads from RAM,
because one token needs only a few experts per layer.

A comparison: instead of walking to the store room every time a reader asks for a book, the librarian brings to the
counter, before the lesson, every book from the store room that the lesson will need.

Two measurements show where the gain comes from (measurement I, `inkwell profile`):

- a kernel reading straight from RAM reaches 13.0 GB/s;
- a bulk copy reaches 14.1 GB/s.

The link is almost the same: the gain comes from reading each byte once per block, not from a faster link.

There is a price. The buffers take memory on the card, so a few more experts go to RAM and generation can be a little
slower. With buffers of unlimited size (2 × 269 MB) generation of chat requests dropped by 6-12%; with the 128 MB cap
per buffer, chosen after measurement I2, it drops by 2-4% and prompt reading stays almost the same.

### What we measured

Precise mode, 8-bit KV; prompt reading / generation in tokens per second
([suite, measurement 4](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs),
[public text](measurements/2026-12-09_v0.7-release/public/results.md)):

| test | 0.6 | 0.7 |
|---|---|---|
| 32K tokens of source code | 811 / 44.8 | 1,269 / 45.1 |
| 128K tokens of source code | 485 / 28.0 | 725 / 28.3 |
| *I promessi sposi*, 99,206 tokens, one request | 420 / 33.6 (0.7 without the copy) | 771 / 33.4 |

- **Quality:** with `INKWELL_NO_SPLITK=1` the ppl output is the same as v0.6 digit for digit (97.32% of tokens equal
  to the reference, ΔNLL +0.00125, with 16-bit memory).
- **The control test:** with the profile reversed, that is with the *most* used experts in RAM, generation drops to
  23.7 tokens/s. So which experts are in RAM really matters, not only how many GiB.
- **Generation gains little on long source code and more on chat requests.** On `rust-1` (find a bug in a Rust file of
  this repository, 3,640 tokens) it went from 48.1 tokens/s with v0.6's placement to 64.7 with v0.7's placement and the
  copy's buffers. The reason: those requests rarely pick the experts left in RAM (1-2% of the picks, against 3.5-6.5%
  for raw source code).
- **The limit:** with more weights in RAM the choice by frequency helps less. With 3.2 GiB forced into RAM
  (`INKWELL_HOST_GB`) and no copy, prompt reading is 8% slower than v0.6 (482 against 522).

### What changes for a harness, or for another model that delegates to Inkwell

A *harness* is the program that makes the model work as an agent: pi, Claude Code, an editor. The harness sends the
conversation, the model answers with tool requests (read a file, run a command), the harness runs them and sends the
results back. Every round adds text to the prompt: command output, files, web pages. Inkwell reuses the part already
read (from the card or from disk), so each round reads only the new tokens; but those new tokens are often thousands,
and when the harness compacts the conversation the summary is read again from the start.

For this kind of use prompt reading matters as much as generation. In precise mode v0.7 reads 1.5-1.8 times as fast:
a 10,000-token tool result, for example, is read in about 8 s instead of 12 (10,000 ÷ 1,269 against 10,000 ÷ 811,
speeds measured at 32K; with more context both versions get slower).

The same holds when Inkwell works as a *sub-model*: a larger model (for example Claude) splits the work, hands pieces
to a local agent (pi with Inkwell) and checks the result. Every piece starts with a long prompt (instructions, files,
pasted lines of documentation), and the reading speed decides how long the coordinator waits.

On 9 December we tried this setup on a real task: a change to a keyboard configurator that generates C code for QMK
firmware, checked by automated tests and a build on GitHub. It is a single case, not a benchmark: the repository is
private and others cannot repeat it. The full account, with the numbers, is in
[measurements/2026-12-09_pi-master](measurements/2026-12-09_pi-master/results.md). The lessons:

- **The task given whole did not finish** in 2 hours and 21 minutes (precise mode, 64K tokens): 14 compactions of the
  conversation and a search of the whole disk with no time limit.
- **The same task split into 5 pieces of 1-3 files**, with the needed lines of documentation pasted in by the
  coordinating model, was delivered with every test green at the first try: 26 minutes in precise mode, about 15 in
  fast and ultra-fast mode, no compaction, no intervention.
- Those runs used Inkwell 403d031, just before v0.7. The fast-mode run was repeated with the v0.7 engine on 10 December:
  4 of 4 pieces delivered without intervention, all local tests green (32 unit, 7 in the browser), no compaction, and
  the build in CI was not run. Generation went at 68 tokens/s against 66. The work itself took longer (10 min 46 s
  against 8 min 28 s), almost all in one piece where the model repeated a command that does nothing 26 times. With one
  run per version, these times cannot tell whether the engine made the task faster or slower.
  ([details](measurements/2026-12-09_pi-master/results.md#fast-mode-repeated-with-inkwell-07-10-december))

### What we did not do, and why

- **One profile per task.** Measurement F showed that a single profile, built on at least 16 requests of code and
  text, works almost as well as the profile of the same task (1.01% against 0.55% of the picks on experts in RAM). It
  is not needed. From 0.7.4 the profile only decides the starting placement: while writing, the experts move by
  themselves ([chapter 11](#11-v074-the-experts-move-while-the-model-writes)).
- **The hybrid file** (some layers at 3 bits, so that everything fits on the card): faster (1,447 tokens/s reading,
  66.8 generating), but it changes the weights and loses more quality than the limit set before measuring (ΔNLL +0.0039
  against +0.0035, measurement G).
- **Computing the experts in RAM on the processor while generating**, as llama.cpp does: not tried.
- **Reusing an expert copied from RAM across the three loop passes:** the second pass of a layer comes after the first
  has gone through all the other 11 looped layers, so the expert would have to be kept aside on the card, which is
  exactly the memory that is missing. Not measured.

### Questions

<details><summary><b>Question 8.1</b> Why does moving the least used experts to RAM not change the quality of the
answers?</summary>

Because the weights are the same bytes, only in another memory: the arithmetic is identical. Indeed the ppl, measured
with the sums in a fixed order, matches v0.6 digit for digit.
</details>

<details><summary><b>Question 8.2</b> An expert is rarely picked in generation, but it sits in a looped layer. Why can
it be worth keeping it on the card?</summary>

Because while reading a prompt almost every block uses it, and uses it three times (once per pass). In RAM it would
cost three transfers per block.
</details>

<details><summary><b>Question 8.3</b> The block copy uses the same link as the direct read, and the link runs at almost
the same speed (14.1 against 13.0 GB/s). Where does the gain come from, then?</summary>

From the number of reads. Read directly, the same expert crosses the bus once for every 64-token tile that uses it;
copied, it crosses once per block and is then read from the card's memory, which is thirty times faster.
</details>

<details><summary><b>Question 8.4</b> One test shows +1% in generation and another +35%. Which number describes your
use, and how do you check?</summary>

The one from the test closest to your work. You check it in the console, by looking at what share of the picks falls
on the experts in RAM with your requests: in the measurements it was 1-2% for chat requests and 3.5-6.5% for raw
source code. This holds for 0.7: from 0.7.4 writing depends much less on the text (question 11.4).
</details>

## 9. How we check that faster did not become worse

**The problem in one sentence:** every speed-up can introduce an error, and a small error is invisible in one answer.

**The checks, from the most precise to the most practical:**

- **GPU against the CPU**: `gpu-check` and `pcheck` run the same tokens through a plain CPU implementation of the
  model and through the GPU, and compare the probabilities with the KL divergence, a number that is zero when two
  sets of probabilities are identical (about 0.0015 per token in generation, 0.0001 in prefill).
- **Perplexity against the 8-bit model**: `ppl` feeds 32,768 tokens of a fixed text and compares every prediction
  with those of UD-Q8_K_XL. The numbers: same top-1 token and ΔNLL.
- **Needle in a haystack**: a number is hidden at 10%, 50% and 90% of a long text and asked for at the end. In v0.5
  both Inkwell and llama.cpp found it 21 times out of 21, from 32K to 256K tokens.
- **Noise first.** The engine is not bit-for-bit deterministic (the GPU does not add numbers in a fixed order), so
  the same build moves by about ±0.0005 ΔNLL between runs. A change counts as worse only if it moves outside that band
  over several runs.

**What we learned the hard way (v0.5):** a q4 perplexity of +0.0057 looked like a regression; alternating runs of the
old and new builds gave +0.0051 to +0.0056 for the old one and +0.0049 to +0.0059 for the new one. The ranges
overlap: it was noise.

<details><summary><b>Question 9.1</b> One run says the new build is 0.0006 worse. What do you do before believing
it?</summary>

Run both builds several times, alternating them, on a GPU with nothing else running. Compare the ranges, not single
values.
</details>

<details><summary><b>Question 9.2</b> Why is the needle test not enough on its own?</summary>

It checks that a fact can be found, not how sure the model is of every word. A small loss in perplexity can leave the
needle test perfect.
</details>

## 10. v0.7.1–v0.7.3: Inkwell on a Mac

This chapter tells how Inkwell came to Macs with Apple chips. The measurements are in
[measurements/2026-12-11_v0.7.1-mac](measurements/2026-12-11_v0.7.1-mac/results.md) (the first version, on an M1 Pro
with 16 GB) and in [measurements/2026-12-12_v0.7.3-mac-m5](measurements/2026-12-12_v0.7.3-mac-m5/results.md) (v0.7.3,
on an M5 Pro with 24 GB, with v0.7.2 measured the same morning on the same Mac). The path, commit by commit, is in the
history of the `mac/metal` branch (`git log origin/mac/metal`).

### Why a second engine

Inkwell's engine is written in CUDA for an NVIDIA card. A Mac has no CUDA: its GPU is programmed with **Metal**, and
the kernels are written in **MSL** (Metal Shading Language), a C++-like language as CUDA is, but with other rules.

There were two ways: translate the CUDA kernels automatically, or write a second engine. We chose the second, with
one rule: **the second engine offers the same interface as the first** (`src/gpu.rs`). The server, the chat, the
console and the measuring tools do not know which engine is underneath. The engine is chosen at compile time: a
Windows or Linux binary contains only CUDA, a macOS one only Metal. So the CUDA engine did not change by one line, and
its numbers still hold.

A comparison: two kitchens with the same door to the dining room. The waiters (the server, the chat) take the orders
and bring the dishes in the same way; inside, each kitchen has its own stoves.

### The memory: only one, shared with the system

On a PC the card has its own memory (16 GB) and the PC its RAM. On a Mac there is **one memory**, unified, used by
the processor and the GPU together. macOS lets the GPU use only part of it, the value it calls
`recommendedMaxWorkingSetSize`: about 12.7 GB on an M1 Pro with 16 GB, 17.76 GiB on an M5 Pro with 24 GB.

This changes two things:

- **there is no RAM to move the least used experts to**, as v0.7 does on a PC (chapter 8): the whole model and the
  whole conversation must fit in the part macOS leaves to the GPU. With 16 GB only the ultra-fast model fits (8.5 GB);
  with 24 GB the fast one fits too (11.7 GB);
- **the weights need no copy**: the model file is mapped into memory and the GPU reads it from there.

### The choices

**Kernels compiled at startup.** On a PC Inkwell compiles its CUDA kernels at startup with NVRTC, so nobody has to
install the CUDA Toolkit. On a Mac we do the same: the MSL source is inside the binary and macOS compiles it when
Inkwell starts. Neither Xcode nor any other tool is needed. On the M5 Pro this takes a few milliseconds (2.33 ms in
the `kernels compiled` line of [serve-start.log](measurements/2026-12-12_v0.7.3-mac-m5/serve-start.log)).

**Addresses as pointers.** In the CUDA engine every kernel receives the addresses of its data as 64-bit pointers.
Metal usually works another way: buffers are "bound" to the kernel one by one. Metal 3, however, has `gpuAddress`,
the 64-bit address of a buffer on the GPU. The Metal engine passes these addresses to the kernels, in the same
argument block as the CUDA engine, and tells Metal which buffers will be used (`useResource`). So the logic of the
engine (where each tensor is, which kernel reads what) is almost the same on both platforms.

**The mapped file, in overlapping views.** A Metal buffer cannot be larger than a limit (`maxBufferLength`: 14.30 GB
on the M5 Pro, in [env.json](measurements/2026-12-12_v0.7.3-mac-m5/env.json)); on Macs with less memory it is smaller
than the model files. So the file is wrapped, without a copy, in several buffers that overlap by the largest tensor:
every tensor lies wholly inside one view. On the M5 Pro the fast file fits in one view, and mapping it takes less
than a millisecond (346 µs in [serve-start.log](measurements/2026-12-12_v0.7.3-mac-m5/serve-start.log)).

**Checks first, then speed.** Every Metal kernel was born together with its check against the CPU: `inkwell
metal-test` tries every kernel, every weight format and (since v0.7.3) the compressed KV cache; `gpu-check` compares
one token at a time with the CPU reference; `metal-prefill` compares the prompt read in chunks with the same prompt
read one token at a time; `metal-ppl` measures the perplexity of both paths. The optimizations came only after.

### Four lessons

**1. A buffer made after the work started.** The GPU receives work in batches. In the first measurement of the
chunked perplexity, the first rows of the first chunk read logits that were all zero. The cause: the logits buffer was
made *inside* the batch, after the batch had already declared the buffers it would use, and the GPU did not see it.
The fix was to make it before (commit `25e5587` of the `mac/metal` branch). The lesson: in Metal, a buffer that a
kernel reaches by address must be known to the batch before the batch starts.

**2. Sums in blocks.** Reading a prompt in chunks and reading it one token at a time should give the same
probabilities. With the first GEMM kernels (the matrix products of the prompt) they did not: they added in another
order than the GEMV kernels (the matrix-vector products of generation), and floating-point numbers do not give the
same result when the order of the sums changes. The GEMM now makes partial sums over short steps and then adds them,
as the GEMV does (commit `0960bf7`). In v0.7.3 the two paths give, over 2,000 tokens, a KL divergence of 1.26e-4 for
the fast model and 5.46e-5 for the ultra-fast one, and the same 16 chosen tokens
([results.md](measurements/2026-12-12_v0.7.3-mac-m5/results.md)).

**3. Faster but not the same: `gemvs`.** For small matrices we had written a dedicated GEMV (`gemvs`). It wrote about
2% faster, but it moved the perplexity of the one-token path from 3.8796 to 3.8872
([v0.7.1](measurements/2026-12-11_v0.7.1-mac/results.md)). It was not a bug, only another rounding, but it changed a
number we use to notice bugs. In v0.7.1 it is off (`INKWELL_METAL_GEMVS=1` turns it on). In v0.7.3 the generation
optimizations were kept only if they gave **the same bits**: the probabilities of every position, with the KV in
16 bits, are identical to those of v0.7.2.

**4. The colon in file names.** The first build of v0.7.3 failed on Windows before compiling: two measurement files
were named `...-mix:2048.log`, and Windows does not accept `:` in a file name. On the Mac and on Linux nobody had
noticed. The files were renamed (`mix2048`) and the tag was moved to the fixed commit, before anyone could download
anything. The lesson: a repository used on three systems needs names that are valid on all three, also in the folders
that hold no code.

### What changed from v0.7.1 to v0.7.3

On the M5 Pro, with v0.7.2 and v0.7.3 measured the same morning
([results.md](measurements/2026-12-12_v0.7.3-mac-m5/results.md)):

| | fast model, v0.7.2 → v0.7.3 | ultra-fast model, v0.7.2 → v0.7.3 |
|---|---|---|
| prompt reading, 2,000 tokens | 327.0 → 395.3 tokens/s | 329.6 → 398.8 tokens/s |
| writing, 128 tokens, median of three runs | 44.40 → 52.26 tokens/s | 47.63 → 56.43 tokens/s |
| context with `--ctx auto` | 171,008 → 262,144 tokens | 262,144 tokens |

Where the gain comes from:

- **writing**: the matrix-vector products do two rows per thread group, reusing the same slice of the input, with
  the same order of the sums; the independent work of a token (the loop controllers, the norms, the messages of the
  core layers) goes to the GPU without barriers in between;
- **prompt reading**: chunks of up to 2,048 tokens instead of 512, when memory allows;
- **context**: the compressed KV cache of the CUDA engine (8 bits, 4 bits and mixed) is now on the Mac too, with the
  same format. With mixed KV, 204,800 tokens take 3.52 GiB instead of 6.78 GiB in f16.

The compressed KV costs little: on the fast model the perplexity of 4,000 tokens goes from 3.6823 (f16) to 3.6875
(8 bits), and the needle in a haystack was found at 32,543 tokens (3 depths of 3) and at about 262,000 tokens, with
8-bit and with mixed KV.

### Compared with llama.cpp

On the same M5 Pro we also measured llama.cpp v1.1.1 (the official build b12977, the same release compared on the
PC), with the same files and the same requests ([measurements](measurements/2026-12-12_llamacpp-mac-m5/results.md)).
One thing came out before the numbers: on Metal, llama.cpp's flash attention cannot run the attention of Inkling 2,
with its relative position term. With `-fa on`, therefore, llama.cpp runs the attention on the processor: its log
splits the graph of each step into 98 parts between GPU and CPU, against 2 with `-fa off`. And with the KV in 8 bits
llama.cpp does not accept `-fa off`.

The fair comparison, both engines on the GPU, is therefore at 16 bits. With the fast model:

| tokens/s | Inkwell | llama.cpp (`-fa off`) |
|---|---|---|
| writing after a short prompt | 52.2 | 37.5 |
| reading 2,020 tokens / writing after | 393.4 / 45.5 | 447.1 / 34.8 |
| reading 32,021 tokens / writing after | 291.9 / 29.4 | 289.2 / 26.2 |

Inkwell writes faster at every length; llama.cpp reads a 2,000-token prompt faster, and at 32,000 the two are even.
With the KV in 8 bits, where llama.cpp works with the attention on the processor, Inkwell reads 32,021 tokens at
285.7 tokens/s against 33.6. The needle in a haystack at 32K was found 3 times of 3 by both, at 16 and at 8 bits.

The lesson for us: on the PC Inkwell reads prompts faster than llama.cpp, on the Mac at 2,000 tokens it does not.
Prompt reading on the Mac still has room.

### What we did not do, and why

- **The precise mode was not tested on a Mac.** The precise file is larger than the fast one; on a 24 GB Mac the GPU
  may use 17.76 GiB, and without a separate RAM to move experts to, no room is left for a useful conversation.
- **Reading long prompts slows down.** At 2,000 tokens the fast model reads 395 tokens/s; in the needle runs 32,543
  tokens were read in about 114 s (about 285 tokens/s) and about 262,000 tokens in 2,703 s (about 97 tokens/s). It is
  the next thing to work on.
- **Macs with 16 GB** stay a minimum reference setup, like a 12 GB card on a PC: only the ultra-fast model fits.
  They were measured once, with v0.7.1.

<details><summary><b>Question 10.1</b> Why does the Metal engine receive the data addresses as 64-bit numbers,
instead of binding the buffers to the kernel one by one, as is usual in Metal?</summary>

Because then the Metal engine can use the same structure as the CUDA engine: the same table with the address of each
tensor, the same argument blocks. Every difference between the two engines is one more place where a bug can hide.
</details>

<details><summary><b>Question 10.2</b> A change makes writing 2% faster and moves the perplexity from 3.8796 to
3.8872. Did quality get worse?</summary>

Not necessarily: the order of some sums changed, and with it the rounding. But until we know, the rule is not to turn
it on for everybody. In v0.7.3 we preferred optimizations that give the same bits, which can be checked with an exact
comparison instead of a statistical measurement.
</details>

<details><summary><b>Question 10.3</b> On a PC, v0.7 moves the least used experts to RAM. Why can't the same be done
on a Mac?</summary>

Because on a Mac the "RAM" and the GPU's memory are the same memory: there is no second place, larger and slower, to
park the weights in. The limit is the part of the memory that macOS leaves to the GPU.
</details>

## 11. v0.7.4: the experts move while the model writes

This chapter tells the CUDA part of version 0.7.4. Like chapter 8, it is about precise mode and every setup in which
some experts do not fit on the card. The measurements behind the choices are in
[measurements/2026-12-12_expert-lru](measurements/2026-12-12_expert-lru/results.md) (the cache against 0.7.2); the
measurements of the released version, also against llama.cpp, are in
[measurements/2026-12-12_v0.7.4-release](measurements/2026-12-12_v0.7.4-release/results.md).

### The problem: a fixed profile does not know the conversation

In 0.7 the experts in RAM are chosen once, at startup, from a profile built on 48 requests (chapter 8). As long as the
conversation looks like those requests, the model rarely picks the experts left in RAM. When it changes topic, it picks
them more often, and every pick goes over the PCIe bus.

We saw it in two six-turn sessions with 0.7.2, in precise mode with a 64K context and 515 experts in RAM
([sessions](measurements/2026-12-12_expert-lru/results.md#chat-sessions-at-64k-3-runs-each-scriptssession2py-rawsessions)).
Session A stays on the same project (source files of Inkwell) and writes at 62.2 tokens/s. Session B spends three
turns on the same project and then changes topic: a ragù recipe, the fall of Rome, a trains problem in Python. In the
ragù turn writing drops to 35.4 tokens/s, and the whole session runs at 50.3.

### The idea: keep on the card the experts used recently

[Unsloth's release notes](https://github.com/unslothai/unsloth/releases) (v0.1.926) announced an LRU expert cache for
Inkling 2 (*least recently used*), with no further detail. The idea is simple: the conversation happening now says
which experts are needed better than a profile made before.

A comparison, with the library of chapter 8: the counter has a fixed number of places. When a reader asks for a book
that is in the storeroom, the librarian brings it to the counter and, to make room, takes back to the storeroom the
book nobody has asked for in the longest time. If today's readers talk about cooking, after a few requests the
cookbooks are on the counter.

Before writing the code we simulated the cache on the picks recorded during those same sessions. The simulation
predicted that 0.42% of the picks would come from RAM in session A and 0.44% in B, instead of 1.5% and 4.5% with the
fixed placement, and estimated +9% and +34% in writing.

### How it works

- The VRAM places of the experts become the places of one cache, shared by all layers.
- After every router, during generation, a kernel marks the 8 picked experts. For each pick that is in RAM it chooses
  the expert in VRAM used least recently, of the same format and size, in any layer. A second kernel swaps the bytes
  of the two experts. Then the expert kernel reads everything from VRAM.
- The swap is in place: the expert that leaves takes the RAM place of the one that enters. So the memory in use, on
  the card and in the PC, does not change, and neither does the context that fits on the card.
- Everything happens inside the token's CUDA graph, with no work on the processor. The router's picks are on the
  card: deciding on the processor would mean stopping the graph at every layer, copying them back and waiting.
- While a prompt is read the cache moves nothing. The bulk copy of 0.7 stays: if the model generated in the meantime,
  the tables of the copy are rebuilt from the current placement.
- `INKWELL_NO_EXPERT_LRU=1` goes back to the fixed placement of 0.7.

The weights move but do not change, so the card computes the same numbers. It is the rule of chapter 8 ("move the
weights, do not change them"), applied while the model writes.

### An alternative set aside with a measurement

Instead of copying the expert before the computation, one could read it from RAM as 0.7 does and meanwhile copy it for
the next token. But then the expert crosses the bus twice, and the copy has to be waited for before the next layer.
We measured what the swap costs
([measurement](measurements/2026-12-12_expert-lru/results.md#copy-before-the-gemv-or-read-from-ram-now-and-copy-for-the-next-token)):
about 0.1 ms per token, under 1%. That is the most the alternative could save, so we did not build it.

### The simple arithmetic

A swap costs more than a direct read from RAM: about 20% more per byte (11.2 GB/s against 13.5, computed from the
lines of the [measurement](measurements/2026-12-12_expert-lru/results.md#copy-before-the-gemv-or-read-from-ram-now-and-copy-for-the-next-token)). But it is paid once: after it, the expert is
read from VRAM, about thirty times faster than the bus. v0.7 instead crossed the bus every time it picked an expert
left in RAM.

Over the 36 answers of the sessions with the cache, the time per token follows a straight line (`scripts/fit_lru.py`,
r = 0.82):

> **ms per token = 14.34 + 0.0892 × MB brought from RAM**

With the cache 3.8 to 10.4 MB per token come from RAM. With 7 MB: 14.34 + 0.62 ≈ 15.0 ms, about 67 tokens/s
(computed); in the sessions the measured writing speed is 66 to 68 tokens/s.

### What we measured

Against 0.7.2, precise mode, writing in tokens per second, median of 3 runs
([measurements](measurements/2026-12-12_expert-lru/results.md#2-speed)):

| test | 0.7.2 | 0.7.4 |
|---|---|---|
| 32K tokens of source code, 8-bit KV | 45.4 | 59.8 |
| 32K tokens of source code, mixed KV | 47.2 | 62.1 |
| session A, 64K, same project | 62.2 | 66.3 |
| session B, 64K, changes topic | 50.3 | 66.9 |
| session B, the ragù turn | 35.4 | 66.3 |

- **How much comes from RAM:** with the cache 0.22-0.60% of the picks in each turn of the two sessions. The
  simulation had estimated +9% and +34%; the measurements give +7% and +33%.
- **Prompt reading** stays the same (1,268 tokens/s at 32K) or gets about 5% faster in the sessions.
- **Quality:** perplexity stays within the differences between three runs of 0.7.2; the needle in a haystack at 32K
  and 64K finds 6 of 6 with both versions; with the sums in a fixed order the numbers are those of 0.6, digit for digit
  (97.32% and +0.00125 with 16-bit memory).

The measurements of the released version, against 0.7.0 in the previous README and against llama.cpp on the same day
([release](measurements/2026-12-12_v0.7.4-release/results.md)):

- precise mode, 8-bit KV: writing from 45.1 to 59.8 tokens/s at 32K, from 28.3 to 42.6 at 128K, from 33.4 to 49.7 on a
  99,206-token book;
- fast mode at 262,144 tokens with 8-bit KV, where 1.93 GiB of experts are in RAM: from 31.0 to 37.8;
- on 32K tokens of source code Inkwell writes at 59.8 tokens/s, Unsloth's llama.cpp build at 53.7 and the official
  one at 50.9; but Unsloth's build reads the prompt faster, 1,407 tokens/s against 1,268.

### What changes for a harness

Question 8.4 asked which test describes your own use, because in 0.7 writing depended a lot on the requests. With
0.7.4 it depends little on the text. The gain still differs from one use to another: it is small (+7%) in a session
that stays on text similar to the profile's, and large when the text moves away from it, because the topic changes
(+33% in session B) or because the material is different (+32% on the 32K tokens of llama.cpp sources, which are not
among the profile requests).

Prompt reading does not change. In a harness every round brings thousands of new tokens to read (chapter 8), and that
reading uses the placement the cache has reached at that moment, with the bulk copy of 0.7. For someone working from
an agent, then, the gain of 0.7.4 is in writing.

### What we did not do, and why

- **Computing part of the missing experts on the processor**, as Unsloth added to its llama.cpp build: its own
  measurement says that on the RTX 5060 Ti connected as PCIe 4.0 x8 it is 13% slower, which is why it only turns it on
  by itself with PCIe 3.0 ([PR 22522](https://github.com/unslothai/unsloth/pull/22522)). The card of these
  measurements is connected as PCIe 4.0 x8 ([setup](measurements/2026-12-12_expert-lru/results.md#setup)).
- **Moving experts while a prompt is read:** a prompt chunk uses almost every expert of every layer, so there is no
  "recent" group to keep; the bulk copy of 0.7 stays.
- **Linux:** measured only with the released version, under WSL on the same PC: it reads prompts 4-6% and writes 1-2%
  more slowly than on Windows ([measurement](measurements/2026-12-12_v0.7.4-release/results.md#windows-against-linux)).
- **A profile built on other requests.** The starting placement still comes from the 48 requests of chapter 8, and
  the 36 public ones are taken from the sources and documentation of Inkwell and Inkpen. It matters most for the first
  prompt, read before the cache has moved anything. Prompt reading with requests far from those (other languages,
  non-technical texts) was not measured.

<details><summary><b>Question 11.1</b> The cache moves experts between RAM and VRAM while the model writes. Why does
the quality not change?</summary>

Because it moves bytes, it does not change them: the expert kernel does the same computations on the same weights,
only read from another memory. Indeed, with the sums in a fixed order, the quality numbers are those of 0.6, digit for
digit.
</details>

<details><summary><b>Question 11.2</b> In 0.7.2 the ragù turn wrote at 35.4 tokens/s, the others at about 62. Why do
all turns run at 66-68 with the cache?</summary>

Because the fixed placement was chosen on requests about code and technical text, and the recipe uses experts the
profile had left in RAM. With the cache, after a few tokens those experts are on the card, and the speed no longer
depends on the topic.
</details>

<details><summary><b>Question 11.3</b> Why does the cache free a place in any layer, and not in the layer of the expert
that enters?</summary>

Because every layer has experts that are used more or less in that conversation: one place per layer would keep on
the card experts nobody has picked for a long time only because they are in the "right" layer. The only constraint is
that the two experts have the same format and size, so the swap happens in place.
</details>

<details><summary><b>Question 11.4</b> In session A the cache gives +7%, in B +33%. Which number describes your use,
and how do you check?</summary>

It depends on how far your texts are from the 48 profile requests. You check it in the server log, which says for every
request how many experts the cache brought from RAM, or in the console, which shows the MB per token over the bus. In
the test sessions with the cache 0.22 to 0.60% of the picks came from RAM, 3.8 to 10.4 MB per token.
</details>

## 12. A stopped experiment: writing several tokens in one step

This chapter does not describe a release: it describes an idea we tried and then stopped, because it did not bring
the gain we had asked for. The code is not in any release; it stays on branch
[`claude/spec-verify-fast`](https://github.com/fullo/inkwell/tree/claude/spec-verify-fast). The measurements are in
[measurements/2026-12-12_spec-real](measurements/2026-12-12_spec-real/results.md).

### The idea: guess, then check everything at once

Chapter 1 explains that writing a token is a memory problem: for every token the card reads again the weights it
needs, and there is little arithmetic. If the card could check **several tokens with one read of the weights**, each
token would cost less.

That is the idea of *speculative decoding*:

1. something proposes the next tokens (a *draft*);
2. the model checks them all in one step, as if they were a small piece of prompt;
3. it keeps the draft tokens as long as they match what it would have chosen; at the first mismatch it puts its own
   token and throws the rest away.

A comparison: a teacher corrects a dictation. Instead of listening to the student word by word, the teacher has a
whole line written and checks it at a glance. If the first five words are right and the sixth is not, the five stay,
the sixth is corrected and the dictation goes on from there. It pays only if checking a line costs little more than
checking one word.

The check is exact: at temperature 0 a token is kept only if it is the most likely one; at higher temperatures an
acceptance rule gives the same probabilities as normal generation. So in theory the quality does not change: only the
speed does.

### Where drafts come from

We looked at three sources:

- **a small draft network** shipped with the model (MTP, *multi-token prediction*) or trained separately: it can draft
  on new text too, but its weights take VRAM, so they take room from the context memory. Francesco had set a
  limit: the draft may not cost more than 10% of the maximum context, in any mode;
- **training our own network**: it would need many examples generated by the model itself, too many for this
  machine;
- **looking it up in the prompt** (*prompt lookup*): if the last tokens written already appear in the context, the
  draft is what followed them there. It costs no VRAM and it works when the model copies: editing a file, quoting,
  converting a format.

All three need the same thing: a fast check of a few tokens. So we decided to build only that first, with prompt
lookup, and to measure. The deal was: if real requests do not get at least +10% in writing speed, at the same
quality, we stop.

### The first measurement: the check cost more than it saved

The engine already had a check, but it went through the prompt-reading path, built for blocks of hundreds of tokens.
On a copy task (rewriting a source file) normal generation ran at 74.3 tokens/s, speculative generation at 35.2-35.4:
half.

The cost of checking 9 tokens, computed from the same run: 42.43 s in all, with 345 normal steps of 13.46 ms and 249
checks, so (42.43 − 345 × 0.01346) / 249 = 0.152 s per check, that is 11.3 normal steps. To gain anything, a check
would have had to cost less than the tokens it lets us keep.

### The surprise: with 128 experts, nine tokens do not read the same weights

The reasoning "one read of the weights for several tokens" holds for a dense model, where every token uses every
weight. Inkling-2-Mini picks 8 experts out of 128 for every token and every pass (see
[the model in one picture](#the-model-in-one-picture)). Different tokens pick different experts, and one more expert
is one more piece of weights to read.

We measured it with `unionbench`: on generated text, how many different experts T consecutive tokens use, relative to
a single one ([measurement](measurements/2026-12-12_spec-real/results.md#2-how-many-experts-t-tokens-use-raw2-unionbenchtxt)).

| tokens together (T) | different experts, relative to 1 token |
|---|---|
| 2 | 1.56-1.64 |
| 3 | 2.02-2.15 |
| 5 | 2.76-2.99 |
| 9 | 3.92-4.27 |

Nine tokens read about four times the experts of one token. The experts are only part of a step, so checking 9
tokens cannot cost as little as a single step.

### Four rounds on the kernels

We rewrote the kernels the check uses, measuring after each round with `speccheck` (how many normal steps a check
costs, and whether it picks the same token as normal generation;
[measurements](measurements/2026-12-12_spec-real/results.md#3-kernel-rounds-raw3-kernel-roundstxt)):

| round | what changed | cost of one check, in normal steps |
|---|---|---|
| start | the prompt-reading path | 8 drafts: 14.1 |
| 1 | experts read once every two tokens, attention split in the sliding-window layers too | 8 drafts: 8.8 |
| 2 | more *warps* (groups of 32 threads) on the same row in small matrices | 8 drafts: 6.7 |
| 3 | measured by draft length | with 1, 2, 3, 4 and 6 drafts: 2.30 / 2.96 / 3.53 / 4.26 / 5.38 |
| 4 | expert rows in shared memory, as in the generation kernel | 3 drafts: 3.30 → 3.22 |

(The 14.1 of the start and the 11.3 of the first measurement are the same path measured in two ways: `speccheck`
always checks 8 drafts, the copy task checks drafts of any length.)

Round 3 tells the most important thing. A straight line through the five points gives: a check costs about **1.7
fixed steps plus 0.62 steps for every draft token**. Even if the draft were always right, with 8 tokens a check would
give 9 for 1.7 + 0.62 × 8 = 6.7 steps: at most 1.35 times faster (computed from the costs of round 3, not a
measurement). With drafts that are only partly right, the margin shrinks fast.

During these rounds we also found why the engine, at temperature 0, did not always repeat the same text: in prompt
reading some sums are split across several blocks (*split-K*) and the order of the sums changes from one run to the
next. With `INKWELL_NO_SPLITK=1` the same run gives the same result, digit for digit.

### The last measurement, on real requests

With an adaptive draft length and prompt lookup only on at least 4 matching tokens, the copy task went from 74.4 to
76.6 tokens/s (+2.9%) on one file and from 75.2 to 80.5 (+7.1%) on another. Then we wired speculation into the server
(off by default, `INKWELL_SPEC=8` turns it on) and tried it on a chat of 6 requests to change Inkwell's code, with the
same text in every run, alternating speculation off and on. The server used the normal settings of fast mode: a
204,800-token context, 8-bit KV, 312 experts in RAM with the v0.7.4 cache.

| | temperature 0 | temperature 0.7 |
|---|---|---|
| off | 71.4 and 71.4 | 71.2 |
| on | 75.5 and 70.8 | 69.4 |

Writing speed in tokens/s, weighted mean over the 6 turns. The model kept 41 to 85% of the drafts; the best turn went
+17%, and the turns where fewer than about two thirds of the drafts were kept were slower than without speculation.
On average: +2.4% at temperature 0, −2.6% at 0.7. Far from +10%, so we stopped.

The quality comparison did not work out: with speculation off, two identical runs at temperature 0 wrote different
texts after about 850 characters, so no difference could be put down to speculation. We did not check it, but the
most likely cause is the split sums seen above: the server ran without `INKWELL_NO_SPLITK`.

### What it taught us

- **An idea born for dense models does not work the same way for a model with experts.** The gain of speculation
  comes from reading the weights once; with 128 experts nine tokens read four times as much.
- **Measure the ceiling first, then write the kernels.** `unionbench` told us in a few minutes the most we could
  gain; the kernel rounds came close to that ceiling, but the ceiling was low.
- **A gate decided beforehand prevents going on out of inertia.** "+10% on real requests" was written before the
  measurements; when the number arrived, the decision was already made.
- **Repeated runs must be clean.** One round of measurements was redone because the script left the `INKWELL_*`
  variables of the previous run set.

### What we did not do, and why

- **The MTP draft network and separately trained draft networks:** they would all have used the same check, which
  costs about 1.7 steps plus 0.62 per token. A better draft would keep more tokens, but it would stay under the 1.35x
  ceiling computed above, and its weights would take room from the context.
- **A check with fewer experts per token** would change the model, and so the quality: outside the project's rules
  ("move the weights, do not change them").

<details><summary><b>Question 12.1</b> Why does speculation, in theory, not change the quality?</summary>

Because the model checks every draft token with its own probabilities: at temperature 0 it keeps only the token it
would have picked anyway; at higher temperatures the acceptance rule gives the same probabilities as normal
generation. The draft only decides how many tokens are checked together, not which are kept.
</details>

<details><summary><b>Question 12.2</b> With a dense model, checking 9 tokens costs little more than one step. Why not
with Inkling-2-Mini?</summary>

Because every token picks its own 8 experts out of 128, and nine consecutive tokens use about four times as many as
one. The extra experts are extra weights to read from memory, and writing is limited by memory.
</details>

<details><summary><b>Question 12.3</b> A check costs 1.7 steps plus 0.62 per draft token. With a 3-token draft that is
always right, how much do we gain?</summary>

We keep the 3 draft tokens plus the model's own, 4 tokens, for 1.7 + 0.62 × 3 = 3.56 steps: 4 / 3.56 ≈ 1.12 times
faster. If the draft is wrong the gain drops, and below a certain number of kept tokens it is slower than without
speculation.
</details>

## Try it yourself

1. Build Inkwell and run the speed benchmark at two context lengths:

   ```powershell
   cargo build --release
   .\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf -Kvs "q4 q8" -Ctxs "32768 131072"
   ```

   (On Linux: `MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf KVS="q4 q8" CTXS="32768 131072" bench/bench.sh speed`.)
2. From the generation speeds at 32K and 128K, compute the line 1/speed = a + b·n (chapter 1). Predict the speed at
   256K, then measure it with `-Ctxs 262144`. How close is the prediction?
3. Compare q4 and q8: by how much does the 8-bit memory slow generation at 128K? Does it match the ratio of their
   bytes per token (9 KB against 17 KB) plus the weights (chapter 3)?
4. Run `noise` (`.\bench\bench.ps1 noise -Model ...`) to see how much perplexity moves on your PC between identical
   runs.
5. Start the server and open `http://127.0.0.1:8085/console`: watch the 48 passes, the 8 experts chosen for each
   token, and the memory growing as you send a long text.

## Glossary

- **Token**: a piece of text, about three quarters of an English word on average. The model reads and writes tokens.
- **Weights**: the numbers learned in training. Inkling-2-Mini has about 26 billion of them.
- **Quantization**: storing numbers with fewer bits (8, 4, 3, 2) and a scale per small group, to save memory. It
  rounds them, so it costs some accuracy.
- **VRAM**: the graphics card's own memory. Fast, but limited (16 GB here).
- **Memory bandwidth**: how many bytes per second the card can read from its memory (about 420 GB/s measured here).
  Not to be confused with the *size* of the memory.
- **Prefill**: reading the prompt, many tokens at a time.
- **Decode, generation**: writing the answer, one token at a time.
- **KV cache**: the keys and values the model keeps for every token already read, so it does not have to read them
  again. It is the memory of the conversation.
- **Context**: how many tokens are in the KV cache. *Window* means the same in some programs; here a *sliding window*
  is a layer that looks only at the last 1,024 tokens.
- **Global layer**: a layer that looks at every token in the context (8 of the 48 passes).
- **Mixture of experts (MoE)**: a layer made of many small networks (128 here) of which only a few (8) run for each
  token.
- **Kernel**: a small program that runs on the GPU. (In operating systems the word means something else.)
- **Kernel fusion**: merging several steps into one kernel so intermediate results stay inside the chip.
- **CUDA graph**: a recording of many kernels that the GPU replays with one command.
- **Tensor core**: a unit of the GPU that multiplies small matrices in one instruction.
- **SM (streaming multiprocessor)**: one of the GPU's processors; this card has 36.
- **Wave**: the set of blocks the GPU can run at the same time; a job of more blocks runs in several waves.
- **Shared memory, bank conflict**: a small fast memory inside each SM, split into 32 banks; threads that use the
  same bank at the same time have to wait for each other.
- **Checkpoint**: a saved state of the model at a point of the conversation, to continue from there later.
- **Perplexity, ΔNLL**: how surprised the model is by a real text; ΔNLL is how much more surprised a compressed model
  is than the reference, in nats per token (lower is better).
- **Same top-1 token**: how often the compressed model would pick the same next token as the reference.
- **NVFP4**: a 4-bit floating-point format with one scale every 16 values, the format the model's experts were
  released in.
- **LRU cache** (*least recently used*): a small memory that, when it must make room, removes the item used least
  recently. In v0.7.4 its slots are the places of the experts in VRAM.

## Appendix: the benchmark page before v0.6

This is the benchmark page as it was up to v0.6.0, with measurements of Inkwell v0.4 and v0.5 (and llama.cpp
b12858), kept as a record. Each section says which version it measured. Some of these numbers were taken on the
previous corpus and are not comparable with the fixed corpus of `bench/`. The current numbers are in
[benchmark.md](benchmark.md).

### What these numbers mean in a working day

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
(+0.0004) about a tenth. (These costs were measured on the previous corpus; the scripts in [Reproducing](benchmark.md#reproducing)
measure them again on the fixed one.) At 256K tokens, bit for bit: with 4-bit memory Inkwell writes at 42.7 tokens/s
and llama.cpp at 30.7; with 8-bit memory llama.cpp no longer fits on the card (3.8 tokens/s writing, 60 reading: 73
minutes to read 256K tokens again, computed), while Inkwell moves 2 GB of experts to RAM and writes at 26.4 tokens/s.
Inkwell also has the mixed memory (+0.0005, about 0.1 GB more than 4 bits), which writes at 38.8 tokens/s at 256K;
llama.cpp does not have this format.

### The modes

| mode | file | size | for |
|---|---|---|---|
| precise | `Inkling-2-Mini-official-NVFP4.gguf` (built from the official weights) | 15.6 GB | the best answers; normal conversations |
| precise (fallback) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | used when the file above is missing |
| fast | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | very long conversations on a 16 GB card |
| ultra-fast | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | 12 GB cards, or when nothing else fits |

### Method

- **Speed**: `inkwell matrix <model> <kv> <context>` fills the context with a code corpus (the llama.cpp sources), measures the prompt speed over the whole context, then generates 128 tokens
  greedily and measures the generation speed with that context in memory. One run per configuration unless noted.
- **Quality**: `inkwell ppl --n 32768 --ref q8xl_32k.bin`: the first 32,768 tokens of the same corpus are fed to the
  model (teacher forcing), and at every position its prediction is compared with the one UD-Q8_K_XL made with f16
  KV, saved earlier. The corpus repeats after about 12K tokens, so part of it is easy to predict: the absolute
  numbers are low, the differences between configurations are what matters.
- **Comparison with llama.cpp**: `llama-bench` from the llama.cpp build shipped with Unsloth Studio (b12858, CUDA
  13), on the same GGUF files, flash attention on, KV q8_0, 512 prompt tokens and 128 generated tokens, with an
  empty context and with 32K tokens already in the KV (`-d 32768`), 2 repetitions.

### Summary (mixed KV, 32K tokens of context)

| mode | weights | VRAM | prompt | generation | same top-1 token | ΔNLL |
|---|---|---|---|---|---|---|
| precise | official NVFP4 | 15.3 GiB | 522 tokens/s | 39.5 tokens/s | 97.5% | +0.0011 |
| fast | IQ3_XXS | 13.3 GiB | 897 tokens/s | 55.6 tokens/s | 96.6% | +0.0047 |
| ultra-fast | IQ2_XXS | 9.8 GiB | 844 tokens/s | 58.3 tokens/s | 93.3% | +0.0207 |

- The **precise** mode gives the most accurate answers at about 40 tokens/s, with 2 GB of the model read from RAM.
- The **fast** mode is 40% faster and fits entirely in the card, at the cost of 3-4 times the extra error.
- The **ultra-fast** mode is as fast as the fast mode but uses 3.5 GB less VRAM, so it runs on 12 GB cards; its
  extra error is about 4 times that of the fast mode. Use it when the others do not fit.

### Inkwell and llama.cpp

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

### Inkwell 0.6 and llama.cpp, same bits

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

### Long context: Inkwell and llama.cpp

(The chart of this section, `longctx.png`, now shows the v0.6 numbers: see [benchmark.md](benchmark.md).)

Same file (UD-IQ3_XXS), same card, measured on 2026-12-04: Inkwell 0.5 and llama.cpp from Unsloth's build b12858
(CUDA 13, flash attention on, `-ngl 999`). Every comparison uses the memory at the same number of bits for both
engines: Inkwell's `q8` and llama.cpp's `q8_0`, `q4` and `q4_0`, are the same format (groups of 32 values with a
16-bit scale), so the same quality. Both engines read the same text, the llama.cpp sources at a fixed commit (the
corpus of [Reproducing](benchmark.md#reproducing)). No other program was using the GPU.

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

### What we tried from llama.cpp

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

### Speed and memory, every configuration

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

#### Speed and context length

![Speed against context length](context_scaling.png)

Generation slows down as the context grows because every new token reads the memory of the 8 global-attention
visits: at 256K tokens that is almost as much data (2.3 GB with the mixed KV) as the weights read per token (2.8 GB).
Compressing the KV makes long contexts slightly faster, not slower, because there is less to read. The ultra-fast
weights (dashed line) follow the fast ones closely: past 128K the KV, not the weights, sets the speed.

#### Speed and memory per mode

![Speed and memory of every mode at 32K](modes_32k.png)

- **Precise, Q4_K_XL**: the file does not fit in 16 GB, so 3.5-4.6 GB of experts stay in RAM and are read over
  PCIe for every token: about two thirds of the generation speed is lost (18-20 tokens/s).
- **Precise, official NVFP4**: the same experts, with the last four layers converted to NVFP4 too, leave only about
  2 GB in RAM: twice as fast (33-40 tokens/s).
- **Fast and ultra-fast**: everything fits in VRAM, so generation runs at 50-57 tokens/s. The ultra-fast file
  leaves 4 GB of VRAM free on a 16 GB card.
- In precise mode the compressed KV is both faster and as accurate as f16: it leaves more VRAM for the experts.

### Quality, every configuration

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

### Long-context recall

Needle in a haystack: a number hidden at 10%, 50% and 90% of a long text made of code and documentation (the
llama.cpp sources), then asked for at the end. With the fast weights and the mixed KV: 3/3 at 32K, 64K and 128K
tokens and 1/1 at 256K (837 s to read 262K tokens).

### Long prompts and the disk cache

Reading a 27,600-token prompt from scratch took 68 s; reloading it from the disk cache took 0.27 s, and the whole
request 4.9 s instead of 68 s.

