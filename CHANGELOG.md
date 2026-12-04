# Changelog

## Unreleased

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
