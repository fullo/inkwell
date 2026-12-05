# How Inkwell got here: the history of the strategies

*[Leggi in italiano](storia.md) · [back to the README](../README.md)*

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
5. [Chapter 8](#8-how-we-check-that-faster-did-not-become-worse) and [Try it yourself](#try-it-yourself): how to
   measure, on your own PC.

All numbers come from measurements on one machine: AMD Ryzen 5 3600, 48 GB RAM, NVIDIA RTX 5060 Ti 16 GB, Windows
11, with the model file UD-IQ3_XXS unless stated otherwise. When a number is computed from measurements rather than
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
separate steps; that is checked against a plain CPU implementation of the model (chapter 8).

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
the same within noise (chapter 8).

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
deterministic anyway (chapter 8), so the check is statistical: perplexity over many runs and the needle test.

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
smaller than the 4-bit rounding already in the stored key. It was checked like every other change (chapter 8):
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

## 8. How we check that faster did not become worse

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

<details><summary><b>Question 8.1</b> One run says the new build is 0.0006 worse. What do you do before believing
it?</summary>

Run both builds several times, alternating them, on a GPU with nothing else running. Compare the ranges, not single
values.
</details>

<details><summary><b>Question 8.2</b> Why is the needle test not enough on its own?</summary>

It checks that a fact can be found, not how sure the model is of every word. A small loss in perplexity can leave the
needle test perfect.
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
