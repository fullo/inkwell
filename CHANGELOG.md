# Changelog

## Unreleased

- **`--ctx auto`** (also `--ctx-precise auto`, `--ctx-ultra-fast auto`): the largest context that keeps every weight
  in VRAM, sized at startup from the free VRAM with the same formula the engine allocates by (`src/vram.rs`). The
  defaults do not change. Measured on the 16 GB card
  ([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md)): 156,672 tokens for the
  fast mode with the KV at 8 bits, 262,144 with the mixed KV and for the ultra-fast mode, 65,536 for the precise mode
  (where no context keeps every weight in VRAM). `auto` reads the prompt in chunks of 512 tokens: at 98,304 tokens
  and 8 bits that is 1,231 tokens/s against 1,451 with chunks of 1,024; generation is the same.
- **`/v1/inkwell/profile`** gains `vram` (free VRAM at startup and, per mode, the context, whether every weight
  stays in VRAM, and the largest context that does for each prompt chunk) and `engine` (what the loaded engine
  really got: context, prompt chunk, GiB of experts in RAM).

## v0.6.0 (2026-12-05)

Faster than llama.cpp at the same number of bits, in prompt reading as well as generation
([#18](https://github.com/fullo/inkwell/pull/18)). Measured on 2026-12-05 against llama-server b12858, same file
(UD-IQ3_XXS), same card, nothing else on the GPU. Prompt / generation in tokens/s:

| memory | context | Inkwell 0.5 | Inkwell 0.6 | llama.cpp |
|---|---|---|---|---|
| 8 bits | 32K | 1,097 / 60.4 | 1,861 / 68.5 | 1,389 / 57.6 |
| 8 bits | 128K | 907 / 45.2 | 1,321 / 52.7 | 1,068 / 42.6 |
| 4 bits | 32K | 1,094 / 63.0 | 1,869 / 71.5 | 1,428 / 58.4 |
| 4 bits | 128K | 941 / 52.1 | 1,461 / 60.3 | 1,075 / 43.0 |

The Inkwell 0.5 column was measured on 2026-12-04.

### Prompt reading
- **Chunks of up to 2,048 tokens**, chosen at startup from the free VRAM (`INKWELL_PT` forces a size).
- **Expert GEMM `gemmq2`**:
  - 64 weight rows × 64 tokens per block, each thread decodes a whole 32-value group;
  - capped at 4 blocks per SM;
  - IQ2_S experts on 128-token tiles.

  The tile shape follows [InklingEngine](https://github.com/ManyGlue0/InklingEngine) (MIT).
- **Dense q8_0 projections** on `gemmq2`, bit-identical to the previous kernel.
- **Short convolution parallel over time** (`conv_b2`): 142 → 20 ms per 2,048-token chunk.
- **Small f32 matrices** (loop controller, router) on a 64×64-tile kernel (`gemm_f32b`): 92 → 43 ms per chunk.

### Generation
- **Attention on 8- and 4-bit memory with integer dot products** (`attn_split_dq`, dp4a):
  - Q is quantized to int8 per 16 dimensions, the keys are used as stored;
  - registers are capped so twice as many warps run.
- **Loop controller:**
  - one block per output row (`ctl_down2`);
  - the router also quantizes the experts' input;
  - the depth mix also runs the attention's short convolution, and runs on 9 blocks with a grid barrier (`mix3`).
- **Window layers:** 16 key splits.
- **Experts:** 4 rows per block.
- **`inkwell dbench <model> <kv> <ctx>`:** decode timing robust to a desktop in use (fastest of 24 blocks of 32
  tokens).

### Quality
- ppl ΔNLL against UD-Q8_K_XL with 8-bit / mixed / 4-bit memory: +0.0058 / +0.0056 / +0.0056. Repeated runs move
  between +0.0057 and +0.0067.
- Needle in a haystack at 128K: 3 of 3.
- GPU against the CPU reference: the same as v0.5.

### Tried and dropped
- One kernel for the whole MoE step (15.1 against 14.7 ms per token).
- Tensor-core attention for generation with f16 staging (+0.3% on window layers, 2× slower on 4-bit global layers).
- L2 prefetch of the weights before the PDL wait.

Why each one failed is in [the history](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work).

### Targets
| target | result |
|---|---|
| prompt at 32K ≥ 1,800 tokens/s | met |
| generation at 32K ≥ 75 tokens/s | missed: 71.5 |
| generation at 128K with 8-bit memory ≥ 55 tokens/s | missed: 52.7 (60.3 with 4-bit memory) |

### Thinking loops
Inkling-2-Mini sometimes gets stuck repeating the same reasoning, especially while debugging code; its model card
says so and recommends a limit on the output. Before, a loop could run until the context was full.
- **Loop guard** (`src/loopguard.rs`): while the model writes, Inkwell counts every run of 30 consecutive tokens.
  When one run has come back 20 times in the thinking, or 40 times in the answer, the generation stops. It is like a teacher who hears a student read the same
  line for the twentieth time and closes the book. The rule is the one of the study "Wait, Wait, Wait... Why Do
  Reasoning Models Loop?" (arXiv 2512.12895), applied during generation instead of afterwards. The answer needs twice
  the repeats, because a table or a list may repeat on purpose; tool calls are not watched. In a test on the PC the
  model did not loop in its thinking, but it did in the answer: asked for a sentence 100 times, it wrote it 127 times
  until `max_tokens`.
  - `--loop-guard NGRAM:REPEATS` (default `30:20`, `off` disables it); per request `inkwell_loop_guard`
    (`"30:20"`, `"off"`, `false` or `{"ngram": 30, "repeats": 20}`).
  - The client sees a normal stop for length (`finish_reason: "length"`, `stop_reason: "max_tokens"`,
    `done_reason: "length"`); `usage.inkwell_stop_reason` (`inkwell_stop_reason` in Ollama) says `"loop"`.
- **Answer length**: a request without `max_tokens` stops at `--max-tokens` (default 32768), no longer at the end of
  the context.

## v0.5.0 (2026-12-04)

Faster attention and prompt reading, found with a kernel profiler (Nsight Compute), and reproducible benchmarks.
No new approximations: the same input values, fp32 accumulation, the same online softmax.

### Engine
- **Prompt attention** (`attn_tc_b`, [#12](https://github.com/fullo/inkwell/pull/12),
  [#13](https://github.com/fullo/inkwell/pull/13)):
  - the compressed K/V cache is read with vector loads, not byte by byte;
  - fragments go to the tensor cores through `ldmatrix`, which removes the shared-memory bank conflicts (14.7-way);
  - two blocks per SM, with no register spills;
  - 64 queries per block;
  - the full-attention layers split the keys into up to 9 slices, merged by `attn_tc_merge`.

  One full layer at about 130K keys: 90 → 28 ms.
- **Generation attention** (`attn_split`, [#12](https://github.com/fullo/inkwell/pull/12)):
  - eight lanes share a key and read it with one contiguous load;
  - the compressed memory is dequantized straight into fp32 registers;
  - the keys are split by the current length, not by the allocated context: 576 blocks, whole waves on 36 SMs.

  One full layer at 131K keys: 1.49 → 0.62 ms with 4-bit memory, 1.67 → 0.94 ms with 8-bit.
- **Prompt matrix multiplications** (`gemmq`, [#13](https://github.com/fullo/inkwell/pull/13)):
  - the weight loads are issued two steps ahead;
  - the int8 expansion is packed: sign masks, an NVFP4 table in registers, 16-bit loads.

  The NVFP4 and Q8_0 kernels are 2.2 times faster.
- `INKWELL_ATTN_SPLITS` caps the key splits, for checks. The dev commands `pprof` and `profile` can jump to a position
  without reading a prompt (`INKWELL_FAKE_CTX`), for timing only.

Speed on UD-IQ3_XXS, RTX 5060 Ti 16 GB, 4-bit memory, v0.4.1 → v0.5.0, prompt / generation in tokens/s:

| context | v0.4.1 | v0.5.0 |
|---|---|---|
| 32K | 906 / 56.1 | 1,094 / 63.0 |
| 128K | 639 / 38.6 | 941 / 52.1 |
| 256K | 462 / 27.1 | 789 / 42.7 |

Quality is unchanged within the run-to-run noise (ppl against UD-Q8_K_XL, needle in a haystack 21/21, GPU against
the CPU reference). The engine is not bit-deterministic: the same build moves by about ±0.0005 ΔNLL between runs.

### Benchmarks
- `bench/bench.sh` and `bench/bench.ps1` ([#14](https://github.com/fullo/inkwell/pull/14)):
  - a fixed corpus (llama.cpp v1.1.0, checked by commit);
  - each speed measured several times, with the median and the range;
  - a command that rebuilds the ppl reference from UD-Q8_K_XL;
  - a noise band from repeated ppl runs;
  - the GPU, driver, clocks and commit recorded with every result.
- docs: [the history of the strategies](docs/history.md) ([in Italian](docs/storia.md)), written to be studied, with
  diagrams, everyday comparisons, questions with answers, an exercise and a glossary; charts from `tools/plot_history.py`.
- docs: a bit-for-bit comparison with llama.cpp on 2026-12-04 (speed, needle in a haystack, resume after a restart,
  largest context), with llama.cpp's speeds taken from llama-server.

### Not comparable with earlier numbers
The corpus now names each file relative to the corpus folder with `/` ([#14](https://github.com/fullo/inkwell/pull/14)),
so the text is the same on every machine. Quality numbers (ppl, same top-1 token, ΔNLL) measured before v0.5.0, on
the Unsloth copy of llama.cpp with absolute paths in the text, are **not comparable** with the ones measured from now
on. Speeds are not affected.
