# Inkwell

**Read a whole book or a whole codebase with a local model, on a 16 GB graphics card, keeping as much of the
model's quality as the card allows.**

*[Leggi in italiano](README.it.md)*

**Not sure which options to use?** [Configure Inkwell](https://fullo.github.io/inkwell/configure.html) asks five questions (system, card or Mac, program, priorities, network) and writes the start command and the variables, with the measurement behind each choice.

**New to how an inference engine works?** [The history of Inkwell's strategies](docs/history.md) explains each idea from first principles, with diagrams, everyday comparisons, questions and an exercise to try on your PC.

**Where the numbers come from.** The numbers about Inkwell's CUDA engine in this README are those of **Inkwell 0.8**
on the machine described [below](#machine). Most of them were measured on 2026-12-12 with the code of 0.7.4: the
CUDA kernels of 0.8 are the same, and 0.8, measured again on 2026-12-13, reads and generates within 1% of those
numbers from 32K to 256K tokens; in the five public requests it was as fast as the 0.7.4 binary run the same
afternoon ([0.8 data](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)). A few numbers were
measured with 0.7.0 in cases where every expert stays on the card, where 0.7.0 runs the same CUDA code as 0.8; each of
them says so. One part did change: since 0.8 the files of the disk cache carry checksums, so the times of a resume
after a restart are those of 0.7.4 and say so; 0.8 has its own numbers in
[the disk cache](#long-context-kv-cache-compression-and-the-disk-cache). Each measurement has its own folder with the
raw output, the exact commands and the state of the GPU during the run:
[docs/measurements/2026-12-12_v0.7.4-release](docs/measurements/2026-12-12_v0.7.4-release/results.md) and
[docs/measurements/2026-12-13_v0.8-cuda](docs/measurements/2026-12-13_v0.8-cuda/results.md). How the speed changed
from one version to the next: [benchmark.md](docs/benchmark.md#version-by-version). The llama.cpp numbers come from the two newest public builds on
2026-12-12, measured the same day on the same PC: the official build b13171 and Unsloth's build b13146
([data](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)). The comparison with
[Strata](#measured-against-strata) was measured on 2026-12-20 with the 0.8.0 release binary
([data](docs/measurements/2026-12-20_strata/results.md)). Every test uses public files and texts, so anyone can repeat it:
[how](docs/benchmark.md#reproducing). **0.8.1** adds the
[elastic expert places](#which-experts-go-to-system-memory), which change only runs with experts in system memory:
every Inkwell number of this README with experts in RAM was measured again with 0.8.1 on 2026-12-20/21
([data](docs/measurements/2026-12-21_v0.8.1-readme/results.md); the places themselves: [data](docs/measurements/2026-12-20_elastic-experts/results.md)).
With every expert on the card 0.8.1 runs the code of 0.8, so those numbers stay. **0.8.2** makes the checkpoints of
the disk cache smaller ([numbers below](#long-context-kv-cache-compression-and-the-disk-cache)) and makes prompt reading give the same bits at
every run; the speeds of 0.8.1 were measured again with 0.8.2 code and stay within 0.5% in prompt reading
(32K tokens, 8-bit memory: precise 1,315 → 1,311 tokens/s, fast 1,887 → 1,886;
[data](docs/measurements/2026-12-21_splitk/results.md), [control](docs/measurements/2026-12-21_release-0.8.2/results.md)), so the 0.8.1 numbers stay. **0.9.0** does not change
the engine (weights, kernels, defaults) and has no speed measurements of its own: every number here is the one of the versions named above. **0.10.0** adds the engines of [Qwen4 and Mistral 5 Nano](#other-models-qwen4-and-mistral-5-nano) and leaves
Inkling's unchanged: `gpu-check`, `pcheck` and `logprobs` of Inkling give byte for byte the output of the 0.9.0
release binary ([data](docs/measurements/2027-01-02_inkling-010/README.md)), so the Inkling numbers stay. Numbers of older Inkwell versions are only in the [changelog](CHANGELOG.md)
and in [the history](docs/history.md).

**On a Mac.** Since 0.7.1 Inkwell has an engine for Macs with Apple chips (Metal). The Mac numbers were measured with
**Inkwell 0.8** (main 6546f23) on an M5 Pro with 24 GB: [docs/measurements/2026-12-13_v0.8-mac-m5/readme](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md). Against
llama.cpp on the same Mac, at the same KV bits (llama.cpp measured on 12 December):
[docs/measurements/2026-12-12_llamacpp-mac-m5](docs/measurements/2026-12-12_llamacpp-mac-m5/results.md).

## Why Inkwell exists

Local models are good enough to work on real material: a 300-page book for a course, the sources of an
application, a long specification. The hard part is not the model, it is the memory. To answer about a book the
model has to keep all of it in its context at once, and on a consumer card there is not enough room for both the
model and that much text. The usual way out is to shrink something: a more compressed model, a shorter window, or
chunks of the document fed one at a time. A more compressed model agrees less often with the original (the
[quality table](#benchmarks) measures how much), and a shorter window or chunks mean that the model never sees the
whole text at once.

Inkwell is an inference engine built for this one job, for one model
([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) on one class of card (NVIDIA RTX 50,
16 GB). Its rule is to spend memory where it costs the least quality:

- **keep the experts in the format the model was released in** (NVFP4) while the conversation fits the precise
  mode (65,536 tokens by default). The official checkpoint ships the experts of layers 20-23 in MXFP8; Inkwell's
  precise file converts them to NVFP4 so that more of the model fits on the card
  ([how](#the-precise-gguf-from-the-official-weights));
- **when the precise weights do not all fit, keep on the card the experts that work most**: the least used ones wait
  in the PC's memory, and while a prompt is read they are copied to the card once per layer
  ([how](#which-experts-go-to-system-memory));
- **compress the conversation's memory (the KV cache) before the weights**: at 49,152 tokens, 8-bit and mixed
  memory cost nothing measurable against 16-bit memory, and 4-bit memory costs +0.0009 nats per token
  ([measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)). Only the 8 of 48
  layer visits that look at the whole text keep it;
- **do not read the same text twice**: the state after a long prompt is saved to disk; after a restart, a
  128K-token conversation was answered from the disk cache 2.9 s after the server was up, with 0.7.4
  ([resume](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart));
- **switch weights automatically** only when a conversation no longer fits the precise mode, and tell harnesses how
  to keep their prompts reusable.

### Measured against llama.cpp

Same card, same GGUF file, with the memory at the same number of bits for both engines: Inkwell's `q8` against
llama.cpp's `q8_0`, `q4` against `q4_0`, which are the same format (groups of 32 values with a 16-bit scale), so the
same quality. Two llama.cpp builds, because they differ a lot in prompt reading: the official build b13171 and
Unsloth's build b13146, which reads prompts 1.2-2.1 times as fast as the official one
([data](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)).

- **Fast mode (UD-IQ3_XXS): Inkwell is faster than both builds in every test.** Against Unsloth's build, the faster
  of the two, it reads prompts 1.19-1.39 times as fast and generates 1.09-1.57 times as fast, from 32K to 256K tokens.
- **Precise mode (official NVFP4): Inkwell generates faster; in reading Unsloth's build is ahead by up to 6%.** Neither engine fits this
  file on a 16 GB card; both keep some experts in the PC's memory (llama.cpp with `-ncmoe 1`, its fastest setting
  here; Inkwell moves them between RAM and the card as the text needs them). On 32K tokens of source code Inkwell
  generates 12% faster than Unsloth's build and 18% faster than the official one; it reads 6% slower than Unsloth's
  build and 15% faster than the official one. On five short
  public requests (2-5K tokens: code review, a C function, a translation, a table, tools) it generates 14% faster and
  reads 1% faster than Unsloth's build; on an opening of *I promessi sposi* it generates 12% faster and reads 4%
  slower (Inkwell 0.8.1, [data](docs/measurements/2026-12-21_v0.8.1-readme/results.md#against-llamacpp); llama.cpp measured on 2026-12-12,
  [data](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code)).
- **Resuming after a restart: Inkwell needs no action from the client.** With 0.7.4 a 128K-token conversation was
  answered 10.1 s after the server started, with 8-bit or 4-bit memory; 0.8 also checks the file while it reads it
  ([the disk cache](#long-context-kv-cache-compression-and-the-disk-cache)). llama.cpp (official build) read it again in 222 s, or
  took 13.4 / 12.9 s when the slot was saved and restored by hand ([data](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart)).
- **Long context:** both engines start with 393,216 tokens and 4-bit memory; with a short prompt Inkwell generates
  at 79.0 tokens/s and llama.cpp (official) at 68.8. With 8-bit memory and 327,680 tokens Inkwell generates at 78.8
  and llama.cpp at 7.6 ([Inkwell 0.8.1](docs/measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts), [llama.cpp](docs/measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)).
- **Finding a fact in a long text:** needle in a haystack, 21 tests from 32K to 256K tokens: Inkwell 20 of 21,
  llama.cpp (official) 19 of 21. Every miss stopped at the 600-token answer limit while still reasoning; repeated 5
  times each, the 32K tests found it 28 times of 30 with Inkwell ([details](#validation)).

Someone working on a large codebase also waits for the model to read the project again. Three cases follow, with
the numbers of the measurements above; where a number is computed from them, the formula is shown. To measure your
own machine the same way, run `bench/bench.ps1` (Windows) or `bench/bench.sh`
([how](docs/benchmark.md#reproducing)).

**1. Resuming a Claude Code session on a large codebase.** Claude Code reads files and runs commands, and the
conversation grows to 128K tokens. Then the server is restarted, or the PC is turned off, or the next morning you
pick up with `claude --resume`. Claude Code sends the whole conversation again. Measured with a 130,676-token
conversation, server start included:

- Inkwell finds it in its disk cache and answers in **10.1 s** with either 8-bit or 4-bit memory (measured with
  0.7.4; 0.8 also checks the file, see [the disk cache](#long-context-kv-cache-compression-and-the-disk-cache));
- llama.cpp (official build) reads it again from the start: **222 s** (8 bits). It took 13.4 s when the slot had been
  saved by hand before the shutdown (`/slots/0?action=save`, 6.8 s) and restored after the start. That save and
  restore are HTTP calls of llama-server ([its documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server));
  a client written for the OpenAI or Anthropic API does not make them.

Over a day, under these assumptions: the conversation is 131,072 tokens long all day (the speeds measured at 128K
are used throughout, so the real times are a little lower for both), the model writes 24,000 tokens in all, and the
session is resumed 3 times. Time = 131,072 / prompt speed + 24,000 / generation speed + 3 × resume time. The resume
time of Inkwell is the one of 0.7.4. llama.cpp is the official build, the only one whose resume was measured.

| waiting in one day | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit |
|---|---|---|---|---|
| reading the code once | 131,072 / 1,336 = 98 s | 131,072 / 622 = 211 s | 131,072 / 1,476 = 89 s | 131,072 / 622 = 211 s |
| writing the answers | 24,000 / 52.5 = 457 s | 24,000 / 43.4 = 553 s | 24,000 / 60.0 = 400 s | 24,000 / 43.2 = 556 s |
| 3 resumes | 3 × 10.1 = 30 s | 3 × 221.8 = 665 s (3 × 20.2 = 61 s with the slot by hand) | 3 × 10.1 = 30 s | 3 × 220.6 = 662 s (3 × 16.8 = 50 s with the slot by hand) |
| **total** | **585 s (9.8 min)** | **1,429 s (23.8 min)**; 825 s (13.8 min) with the slot by hand | **519 s (8.7 min)** | **1,429 s (23.8 min)**; 817 s (13.6 min) with the slot by hand |

The llama.cpp resume with the slot by hand is the save before the shutdown plus the measured time from start to
answer (6.8 + 13.4 s at 8 bits, 3.9 + 12.9 s at 4 bits). With Unsloth's build the first two rows would be shorter:
131,072 / 1,060 = 124 s and 24,000 / 45.6 = 526 s at 8 bits.

**2. The same codebase with 256K tokens in memory.** The memory format changes both quality and speed:

- quality, at 49,152 tokens against 16-bit memory with the same weights
  ([measured with v0.7.0, the same code in 0.8](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)): 8-bit and mixed
  memory, no measurable difference; 4-bit memory, +0.0009 nats per token (between +0.0008 and +0.0014 in three
  runs), and about 2.1% of the predicted tokens differ from the 16-bit run (1.5-1.7% for 8-bit and mixed);
- speed at 262,144 tokens ([data](docs/measurements/2026-12-12_v0.7.4-release/results.md#fast-file-at-the-same-bits)), prompt / generation in tokens/s: Inkwell 8-bit
  891 / 37.8 (1.93 GiB of experts in system memory, 0.8.1), mixed 929 / 48.8, 4-bit 931 / 50.5 (all on the card). llama.cpp
  4-bit: Unsloth's build 785 / 32.2, the official one 382 / 31.0. With 8-bit memory llama.cpp does not fit with every
  layer on the GPU: the Windows driver moves the rest to shared system memory without an error, and the official
  build then reads at about 50 tokens/s. With some experts on the CPU it reads 715 / 29.4 (Unsloth's build,
  `-ncmoe 2`) and 291 / 19.6 (official, `-ncmoe 8`).

The **mixed memory** (the latest 8,192 tokens at 8 bits, older ones at 4 bits) exists only in Inkwell.

**3. A project beyond 300K tokens** ([data](docs/measurements/2026-12-12_v0.7.4-release/results.md#long-contexts)).
With every layer on the GPU, Inkwell starts with 327,680 and 393,216 tokens: with 4-bit memory 0.39 and 1.02 GiB of
experts go to system memory and a short prompt generates at 74.3 and 79.0 tokens/s; with 8-bit memory 2.98 and 4.05
GiB (78.8 and 78.7 tokens/s: with a short conversation every expert in RAM has an elastic place in the unused KV).
With the 393,216-token context full and 4-bit memory Inkwell reads at 774 tokens/s and generates at 41.4 (3 runs;
Inkwell 0.8.1, [data](docs/measurements/2026-12-21_v0.8.1-readme/results.md#large-contexts)). llama.cpp (official) also starts with 327,680 and 393,216 tokens and 4-bit memory (short
prompt: 67.9 and 68.8 tokens/s), and with 327,680 and 8-bit memory at 7.6 tokens/s, because part of it is in shared
system memory; it was not measured with these contexts full.

### The comparison table

![Inkwell and llama.cpp with a long context](docs/longctx.png)

Prompt / generation in tokens/s, 2026-12-12 ([data](docs/measurements/2026-12-12_v0.7.4-release/results.md)). Inkwell 0.8, measured with the code of 0.7.4
(the same CUDA kernels): `inkwell matrix`; one run in the fast rows where every expert stays on the card and the code
is the one of 0.7.0. The precise rows, 256K with 8-bit memory and the largest context, where experts are in system
memory, are of **0.8.1**, measured on 2026-12-20/21 ([data](docs/measurements/2026-12-21_v0.8.1-readme/results.md)), median of 3 runs. The resume row is
of 0.7.4 (since 0.8 the cache files carry checksums). llama.cpp:
llama-server's own timings, the same corpus, median of 3 runs alternated with the other build; before every cell
the smallest `-ncmoe` that leaves 400 MiB of VRAM free was found (0 everywhere except where written).

| one RTX 5060 Ti 16 GB, same file | Inkwell 0.8 / 0.8.1 | llama.cpp, Unsloth b13146 | llama.cpp, official b13171 |
|---|---|---|---|
| **fast file** (UD-IQ3_XXS), **8-bit memory**, 32K tokens | 1,885 / 68.0 | 1,393 / 62.2 | 1,136 / 60.2 |
| 8-bit memory, 128K tokens | 1,336 / 52.5 | 1,060 / 45.6 | 622 / 43.4 |
| 8-bit memory, 256K tokens | 891 / 37.8 (1.93 GiB of experts in system memory, 0.8.1) | 715 / 29.4 (`-ncmoe 2`) | 291 / 19.6 (`-ncmoe 8`) |
| **4-bit memory**, 32K tokens | 1,896 / 71.1 | 1,401 / 62.6 | 1,135 / 59.6 |
| 4-bit memory, 128K tokens | 1,476 / 60.0 | 1,065 / 44.9 | 622 / 43.2 |
| 4-bit memory, 256K tokens | 931 / 50.5 | 785 / 32.2 | 382 / 31.0 |
| mixed memory (Inkwell only), 32K / 128K / 256K | 1,891 / 70.3, 1,473 / 58.7, 929 / 48.8 | does not have this format | does not have this format |
| **precise file** (official NVFP4), 8-bit memory, 32K tokens of source code | 1,317 / 59.9 (0.8.1) | 1,407 / 53.7 (`-ncmoe 1`) | 1,146 / 50.9 (`-ncmoe 1`) |
| precise file, five public requests of 2-5K tokens, mean | 1,394 / 69.9 (0.8.1) | 1,375 / 61.1 | 1,328 / 56.8 |
| a 128K-token conversation after a restart, server start included | 10.1 s at 8 and 4 bits, automatic (0.7.4) | not measured | 13.4 s and 12.9 s with the slot saved and restored by hand; 222 s otherwise |
| needle in a haystack, 32K to 256K, depths 10/50/90% | 20 of 21 (see [Validation](#validation)) | not measured | 19 of 21 |
| largest context with every layer on the GPU, 4-bit memory, short prompt | 393,216 tokens, 79.0 tokens/s (0.8.1) | not measured | 393,216 tokens, 68.8 tokens/s |

All the numbers of this table were measured on 2026-12-12, on the same PC with the same files; the 0.8 numbers of
2026-12-13 are within 1% of them ([0.8 data](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)). The requests are in [K/requests](docs/measurements/2026-12-09_v0.7-release/K/requests/).

### Measured against Strata

[Strata](https://github.com/Niko1221/Strata) is another engine for Inkling-2-Mini, with a fast mode for this card.
Inkwell 0.8.0 (the release binary) and Strata (server 0.2.35, engine 0.1.83, its SQ-20 pack of the official NVFP4
weights) ran on 2026-12-20 on the same PC, with the same requests and the same quality reference; Strata's drafters
were off ([data](docs/measurements/2026-12-20_strata/results.md), [details](docs/benchmark.md#inkwell-and-strata)).
Prompt / generation in tokens/s; Inkwell's 8-bit memory against Strata's FP8, Inkwell's 4-bit memory against
Strata's `k8v4` (K at 8 bits, V at 4: Strata has no 4-bit K).

| one RTX 5060 Ti 16 GB, official weights | Inkwell 0.8, 8 bits | Strata, FP8 | Inkwell 0.8, 4 bits | Strata, `k8v4` |
|---|---|---|---|---|
| six requests of 2-5K tokens, median | 1,368 / **69.0** | **2,092** / 66.9 | 1,425 / **69.7** | **2,037** / 64.7 |
| 30K tokens of source code | 1,380 / **60.5** | **1,626** / 59.3 | 1,415 / **63.9** | **1,622** / 57.8 |
| *I promessi sposi*, 99K tokens (context 128K) | **819 / 48.2** | 381 / 36.6 | **1,090 / 58.3** | 375 / 38.3 |
| 120K tokens of source code (context 128K) | **553 / 43.6** | 325 / 32.4 | **1,067 / 53.7** | 321 / 34.8 |
| same top-1 token / ΔNLL against UD-Q8_K_XL | **97.83% / +0.0013** | 95.53% / +0.0051 | **97.36% / +0.0006** | 94.04% / +0.0135 |

Up to about 30K tokens Strata reads prompts 1.2-1.5 times as fast; Inkwell writes faster, stays closer to the
reference, and with 100-120K tokens of text reads 1.7-3.3 times as fast. With the same UD-Q4_K_XL file Inkwell is faster in every
column (short requests 728 / 60.6 against 518 / 40.4).

<a id="machine"></a>
> Inkwell is an independent project. It is not affiliated with or endorsed by Thinking Machines (who built Inkling)
> or Unsloth (who publish the GGUF quantizations it runs), and not related to Strata. Every measurement was taken on one machine: AMD Ryzen 5
> 3600, 48 GB RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120, driver 621.47), Windows 11, with 0.4-0.7 GB of
> VRAM held by the desktop and no other engine running.

## At a glance

- resumes a 128K-token conversation after a restart by itself and with any client: 10.1 s with 0.7.4 (llama.cpp:
  222 s, or 13.4 s with a slot saved and restored by hand);
- in fast mode reads prompts 1.19-1.39 times as fast and generates 1.09-1.57 times as fast as the faster llama.cpp
  build measured, from 32K to 256K tokens, with the memory at the same number of bits; in precise mode it generates
  12-14% faster than that build and reads between 6% slower and 1% faster, depending on the text;
- keeps **262,144 tokens on the card** with 4-bit or mixed memory, and starts with **393,216** (1.02 GiB of experts
  in system memory with 4-bit memory);
- found the hidden fact in 20 of 21 needle-in-a-haystack tests, from 32K to 256K tokens (llama.cpp: 19 of 21); every
  miss ran out of answer tokens while reasoning;
- has a precise mode at 97.25% same top-1 token and +0.0019 nats per token against the 8-bit reference (16-bit
  memory; 97.20% and +0.0012 with mixed memory);
- has an ultra-fast mode that uses 11.1 GiB of VRAM with 32K tokens (measured with v0.7.0), meant for 12 GB cards (not
  tested on one);
- speaks the **OpenAI, Ollama and Anthropic** APIs, so it works with chat apps, coding agents and Claude Code;
- runs on **Macs with Apple chips** (M1 and newer): on an M5 Pro with 24 GB, in fast mode, it reads prompts at
  573.9 tokens/s, writes 52.3 tokens/s and keeps 262,144 tokens of context ([macOS](#macos-apple-silicon)).

## Contents

- [Recommended setup](#recommended-setup) (start here if you are not a developer)
- [Installation](#installation)
- [macOS (Apple Silicon)](#macos-apple-silicon)
- [Troubleshooting](#troubleshooting)
- [Connecting apps](#connecting-apps): web chat, OpenAI and Ollama clients, Claude Code, pi, Unsloth Studio
- [Using Inkwell from Claude Code](#using-inkwell-from-claude-code): the `inkwell` skill, Claude hands tasks to Inkwell
- [Models](#models)
- [Other models: Qwen4 and Mistral 5 Nano](#other-models-qwen4-and-mistral-5-nano)
- [Modes: precise, fast and ultra-fast](#modes-precise-fast-and-ultra-fast)
- [Long context: KV cache compression and the disk cache](#long-context-kv-cache-compression-and-the-disk-cache)
- [Teaching console](#teaching-console)
- [Reference](#reference): commands, options, HTTP endpoints, environment variables
- [For harness authors](#for-harness-authors)
- [Why it is accurate and fast](#why-it-is-accurate-and-fast): the ideas behind Inkwell, in plain words
- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Validation](#validation)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements) and [License](#license)

## Recommended setup

If you just want a private assistant on your own PC, this is the setup to copy. Every value below is already the
default, so you do not need to type any option.

**You need:** Windows 11 (the tested system), an NVIDIA RTX 50-series card with 16 GB (for example the RTX 5060 Ti
16 GB) with a driver for CUDA 13, 12 GB of free disk for the fast model plus up to 40 GB for the disk cache
(`--kv-cache-gb`), about 65 GB while you build the precise model, and a browser.

| setting | recommended | why |
|---|---|---|
| program | the latest [release](https://github.com/fullo/inkwell/releases) | nothing to compile |
| fast model | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11.7 GB) | fits entirely in the card (14.5 GiB of VRAM with 32K tokens and mixed memory); context 204,800 tokens by default |
| on a 12 GB card | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8.5 GB) instead | it takes the place of the fast model by itself (11.1 GiB of VRAM with 32K tokens, measured with v0.7.0; not tested on a 12 GB card) |
| precise model | `Inkling-2-Mini-official-NVFP4.gguf` (15.6 GB, [built once](#the-precise-gguf-from-the-official-weights)) | the closest to the 8-bit reference (97.25% same top-1 token, against 95.92% for the fast model); optional, skip it to start sooner |
| mode | automatic | precise for normal conversations, fast when a conversation gets very long |
| memory compression (`--kv`) | `mix` | no measurable difference from 16-bit memory at 49K tokens (v0.7.0), and it takes about half the space of 8-bit memory |
| reasoning effort | `medium` | the default; a lower effort writes fewer reasoning tokens |
| address | `http://127.0.0.1:8085` | only your PC can reach it; Ollama, if you have it, keeps its own port |

**Steps:**

1. Follow [Installation](#installation), steps 1-3 (program, NVRTC, models). Step 4 (the precise model) can wait.
2. Close games, video players and browser tabs with videos: they take graphics memory that Inkwell needs.
3. Open PowerShell in the Inkwell folder and run `.\inkwell.exe serve`. Wait for `inkwell listening on ...`.
4. Open `http://127.0.0.1:8085` in your browser and start chatting.

To stop it, press `Ctrl+C` in the PowerShell window.

On a Mac, follow [macOS (Apple Silicon)](#macos-apple-silicon) instead. For another card, another program or other
priorities, [Configure Inkwell](https://fullo.github.io/inkwell/configure.html) gives the command for your case.

## Installation

The steps below are for Windows; Linux differs only in step 2. On the machine Inkwell was measured on: Windows 11,
RTX 5060 Ti 16 GB (driver 621.47), 48 GB of RAM.

**Requirements**

- An NVIDIA GPU with compute capability 12.0 (RTX 50-series, Blackwell) and a driver with CUDA 13 support
  (580 or newer, [NVIDIA's CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)).
- A 64-bit x86 CPU with AVX2.
- NVRTC 13, NVIDIA's runtime compiler (step 2). The CUDA Toolkit is **not** needed.
- Disk: 11.7 GB for the fast mode. The precise mode adds 15.6 GB, plus about 37 GB while you build it (the official
  weights, 19.5 GB, and UD-Q4_K_XL as a template, 17.6 GB), which you can delete afterwards.

**1. Get the program.** Download the archive for your system from
[Releases](https://github.com/fullo/inkwell/releases) and unpack it: `inkwell-v<version>-x86_64-pc-windows-msvc.zip`
for Windows, `inkwell-v<version>-x86_64-unknown-linux-gnu.tar.gz` for Linux (glibc 2.35 or newer, also under
WSL 2). Or build it with Rust 1.85 or newer (no CUDA Toolkit needed here either); the program is then
`target\release\inkwell.exe`:

```powershell
git clone https://github.com/fullo/inkwell
cd inkwell
cargo build --release
```

`.cargo/config.toml` builds for the Ryzen 5 3600 (`target-cpu=znver2`); on another CPU change or remove that line.
The published binaries run on any x86-64 CPU with AVX2.

**2. NVRTC.** Inkwell compiles its kernels at startup with NVRTC 13. On Windows it looks for
`nvrtc64_130_0.dll` on the `PATH`, in the folder named by `INKWELL_CUDA_LIB_DIR`, and in Unsloth Studio's PyTorch
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib`). If you have none of them, install
NVIDIA's Python wheel and point Inkwell at it:

```powershell
pip install --target $HOME\nvrtc "nvidia-cuda-nvrtc>=13,<14"
$env:INKWELL_CUDA_LIB_DIR = "$HOME\nvrtc\nvidia\cu13\bin\x86_64"   # the folder that holds nvrtc64_130_0.dll
```

On Linux Inkwell loads `libnvrtc.so.13` from the library path (a CUDA 13 install in `/usr/local/cuda` is found) or
from `INKWELL_CUDA_LIB_DIR`:

```bash
python3 -m venv ~/nvrtc && ~/nvrtc/bin/pip install "nvidia-cuda-nvrtc>=13,<14"
export INKWELL_CUDA_LIB_DIR=$(echo ~/nvrtc/lib/python3*/site-packages/nvidia/cu13/lib)
```

On WSL keep the models on the Linux file system: Microsoft
[recommends it](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems)
because reading Windows files from Linux (`/mnt/c`, `/mnt/f`) is slower.

**3. Download the models** from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
into a `models` folder next to where you start Inkwell, for example with the Hugging Face CLI
(`pip install -U huggingface_hub`):

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ3_XXS.gguf --local-dir models
```

With this file alone Inkwell works in fast mode only. On a 12 GB card download
`Inkling-2-Mini-UD-IQ2_XXS.gguf` (8.5 GB) instead: when the fast weights do not fit in the free VRAM, Inkwell uses
it in their place ([ultra-fast mode](#modes-precise-fast-and-ultra-fast)). A file already in the Hugging Face cache is found without
copying it (see [where Inkwell looks for the weights](#where-inkwell-looks-for-the-weights)).

**4. Build the precise model** (optional, recommended). Download UD-Q4_K_XL and the official weights, then convert
them as described in [The precise GGUF from the official weights](#the-precise-gguf-from-the-official-weights).

**5. Start the server** from the folder that holds `models`:

```powershell
.\inkwell.exe serve
```

It listens on `http://127.0.0.1:8085`, next to Ollama if you have it (Ollama keeps port 11434). It loads the
precise weights first and prints `inkwell listening on ...` when ready. `--mode fast` or
`--mode precise` (or `--mode ultra_fast`) fixes the mode; [Modes](#modes-precise-fast-and-ultra-fast) explains
the automatic choice.

**6. Check that it works.** Open `http://127.0.0.1:8085` in a browser, or run this in a second PowerShell window:

```powershell
$body = @{ model = "inkling-2-mini"; max_tokens = 300; reasoning_effort = "low"; messages = @(@{ role = "user"; content = "Say hello in three words." }) } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Uri http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message
```

The answer comes back in `content`, the reasoning in `reasoning_content`. Then [connect your apps](#connecting-apps).

## macOS (Apple Silicon)

On a Mac, Inkwell runs on the graphics part of the Apple chip through Metal. The program, the options and the APIs
are the same as on Windows; underneath is a second engine written for Metal (`src/metal/`), checked against the same
CPU reference as the CUDA one.

**Requirements**

- A Mac with an Apple chip, M1 or newer (the engine needs Metal 3). Intel Macs are not supported.
- Nothing to install: no Xcode, no developer tools. macOS compiles the kernels when Inkwell starts.
- Memory: on a Mac the graphics part shares the memory with the rest of the system, and macOS lets it use only part
  of it (the value macOS reports as `recommendedMaxWorkingSetSize`: 17.76 GiB on the M5 Pro with 24 GB). With 24 GB
  both the fast model (`Inkling-2-Mini-UD-IQ3_XXS.gguf`, 11.7 GB) and the ultra-fast one fit. With 16 GB only the
  ultra-fast model fits (`Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8.5 GB): see the [minimum reference
  setup](#minimum-reference-setup-16-gb). The precise model has not been tested on a Mac.

**1. Get the program.** Download `inkwell-v<version>-aarch64-apple-darwin.tar.gz` from
[Releases](https://github.com/fullo/inkwell/releases) and unpack it. The binary is not signed by Apple, so macOS
blocks a copy downloaded with a browser; remove the download mark once, in the unpacked folder (only if you
downloaded it with a browser: `curl` and `gh` do not set the mark):

```bash
xattr -d com.apple.quarantine inkwell
```

Or build it (Rust 1.85 or newer; the Command Line Tools are enough): `cargo build --release`.

**2. Download the model** into a `models` folder next to where you start Inkwell:

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-IQ2_XXS.gguf --local-dir models
```

**3. Start the server** with the largest context that fits:

```bash
./inkwell serve --ctx-ultra-fast auto
```

On the M5 Pro with 24 GB that is 262,144 tokens with either model (0.8, KV `mix`). On a Mac with room for the
fast model, `./inkwell serve --ctx auto` does the same for it. Then open `http://127.0.0.1:8085`, or check it with `curl`:

```bash
curl -s http://127.0.0.1:8085/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":300,"reasoning_effort":"low","messages":[{"role":"user","content":"Say hello in three words."}]}'
```

**What differs from the CUDA engine**

- Every weight stays in the memory the GPU may use: there is no RAM to move the least used experts to. Without
  `--ctx`, the fast context is the largest one up to 204,800 tokens that fits; a `--ctx` that does not fit is
  started anyway, with a message.
- The prompt is read in chunks of 2,048, 1,024 or 512 tokens, the largest that fits next to the context
  (`INKWELL_METAL_PT` sets it, from 16 to 2048).

The memory of the context (KV cache) has the formats of the CUDA engine, with the same layout: `--kv mix` by
default, `q8`, `q4`, `f16`.

**Measured on an M5 Pro with 24 GB** (20-core GPU, macOS 27.2.1, Inkwell 0.8, main 6546f23;
[raw data and commands](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md); v0.7.3: [its measurements](docs/measurements/2026-12-12_v0.7.3-mac-m5/results.md)):

| what | fast `UD-IQ3_XXS` | ultra-fast `UD-IQ2_XXS` |
|---|---|---|
| prompt reading, 2,000 tokens | 573.9 tokens/s (v0.7.3: 395.3) | 555.0 tokens/s (v0.7.3: 398.8) |
| writing, 128 tokens after a short prompt, median of three runs | 52.3 tokens/s (v0.7.3: 52.3) | 56.4 tokens/s (v0.7.3: 56.4) |
| context with `--ctx auto` / `--ctx-ultra-fast auto` | 262,144 tokens (v0.7.3: the same) | 262,144 tokens |
| needle in a haystack, KV `q8` and `mix` | found at 32,543 tokens (3 depths); at 261,918–261,919 tokens with v0.7.3, not measured again | — |
| same most likely token as the CPU reference | 13 of 13 positions, logits within 0.0034 | 13 of 13, within 0.0036 |
| perplexity of 4,000 tokens of `docs/storia.md`, chunks / one token at a time, KV f16 | 3.6865 / 3.6841 | 3.8834 / 3.8867 |
| same, KV q8 | 3.6856 / 3.6863 | 3.8835 / 3.8917 |

**Compared with llama.cpp on the M5 Pro** (llama.cpp v1.1.1, official build b12977; the PC tables above use the newer official build b13171;
Inkwell 0.8, main 6546f23; fast model `UD-IQ3_XXS`, the same requests to both servers, 128 tokens written, median of three
runs; llama.cpp [measured on 12 December](docs/measurements/2026-12-12_llamacpp-mac-m5/results.md), Inkwell
[on 13 December](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md)). Only KV formats
with the same bits are compared. On Metal, llama.cpp's flash attention does not run Inkling 2's attention, so with
`-fa on` its log shows the attention on the CPU (98 graph splits against 2 with `-fa off`; see also
[unslothai/unsloth#22768](https://github.com/unslothai/unsloth/pull/22768)). 16 bits is therefore measured with
`-fa off`, both engines on the GPU; 8 bits needs `-fa on` in llama.cpp, with the attention on the CPU.

| tokens/s, prompt reading / writing | Inkwell, KV 16 bits | llama.cpp, KV 16 bits (`-fa off`) | Inkwell, KV 8 bits | llama.cpp, KV `q8_0` (`-fa on`) |
|---|---|---|---|---|
| short prompt (30 tokens), writing | **51.7** | 37.5 | **51.9** | 22.2 |
| 2,020-token prompt | **570.3** / **45.3** | 447.1 / 34.8 | **569.9** / **43.8** | 146.5 / 13.6 |
| 32,021-token prompt | **407.3** / **29.2** | 289.2 / 26.2 | **393.6** / **21.9** | 33.6 / 4.8 |
| needle in a haystack, 32K tokens, 3 depths | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |

With 16 bits Inkwell writes 1.11 to 1.38 times as fast, and since 0.8 it also reads faster: 1.28 times as fast at
2,020 tokens, 1.41 times at 32,021 (with v0.7.3 llama.cpp read 2,020 tokens 1.14 times as fast). The ultra-fast model gives the same picture (in the raw data).

<a id="minimum-reference-setup-16-gb"></a>
**Minimum reference setup: 16 GB.** A Mac with 16 GB is to Inkwell what a 12 GB card is on a PC: only the ultra-fast
model fits (`UD-IQ2_XXS`), and it is not used for the public numbers above. It was checked once, with **Inkwell
v0.7.1** on an M1 Pro with 16 GB (KV in 16 bits, the only format of that version on a Mac): it runs, passes the same
checks against the CPU, and keeps 74,752 tokens of context. Speed and the rest:
[docs/measurements/2026-12-11_v0.7.1-mac](docs/measurements/2026-12-11_v0.7.1-mac/results.md). Not measured again
with v0.7.3 or 0.8.

The Mac-only commands behind these numbers: `inkwell metal-test --model F` (every kernel against the CPU),
`metal-gen --model F --tokens N` (writing speed; with `INKWELL_METAL_PROFILE=1` the time of every kernel),
`metal-prefill --model F --tokens N` (the prompt read in chunks against one token at a time) and
`metal-ppl --model F --file TEXT --tokens N` (the perplexity of both).

## Troubleshooting

- **Slow generation in precise mode.** The precise weights do not fit in 16 GB: at startup Inkwell prints
  `weights in RAM (PCIe): N least used experts (K in the looped layers; ...), X GiB (free VRAM ...)`, and, while it
  reads prompts, `prompt reading: experts in RAM copied to VRAM once per layer, 2 x N MB of staging buffers`. The
  more VRAM other programs hold, the more experts go to RAM and the slower it gets. Browsers, games and video players hold VRAM; close them, or use
  `--mode fast`.
- **It slows down after a while.** Inkwell sizes itself on the VRAM that is free when it starts and leaves almost
  none. A program that asks for VRAM later forces Windows to move memory around, and speed drops.
  Close that program and restart the server.
- **`the model does not fit even with every expert in RAM: lower --ctx`.** Lower `--ctx` / `--ctx-precise`, or
  use a more compressed `--kv` (`q4`).
- **NVRTC not found.** The startup stops with an NVRTC error before `kernels compiled in ...`. Set
  `INKWELL_CUDA_LIB_DIR` to the folder that holds `nvrtc64_130_0.dll` ([step 2](#installation)).
- **`inkwell.json` ignored.** The file is read from the current folder, and a path with single `\` is invalid
  JSON: Inkwell then uses the defaults without a warning. Write paths with `/` or with doubled `\`.

## Connecting apps

Inkwell started without `--api-key` (the default, listening only on this machine) needs no API key: when an app asks
for one, any value works. With `--api-key` ([access from other machines](#access-from-other-machines)) every app
must send that key in its API key field.

| app | how to connect |
|---|---|
| your browser | `http://127.0.0.1:8085`: chat with streaming, reasoning in a collapsible box, speed statistics |
| OpenAI-compatible apps (Open WebUI, Continue, the `openai` SDK, ...) | base URL `http://127.0.0.1:8085/v1`, model `inkling-2-mini` |
| Ollama-compatible apps | host `http://127.0.0.1:8085` |
| Claude Code | Anthropic API, see below |
| pi | see below |
| Unsloth Studio | see below |

**Claude Code** uses the Anthropic Messages API, which Inkwell also exposes (`POST /v1/messages` with streaming,
thinking and tool use, plus `/v1/messages/count_tokens`). In PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8085"
$env:ANTHROPIC_AUTH_TOKEN = "inkwell"   # any value
$env:ANTHROPIC_API_KEY = ""
claude
```

Model names starting with `claude-` go to the automatic mode (as `inkling-2-mini`). The first turn reads Claude
Code's system prompt and tool definitions; later turns reuse the cache. Text only: images and documents in the messages are ignored.

**[pi](https://github.com/badlogic/pi-mono)**: with [Inkpen](https://github.com/fullo/inkpen), the pi extension
made for Inkwell, run `pi install git:github.com/fullo/inkpen` and skip the entry below: Inkpen registers the
`inkwell` provider by itself, and an `inkwell` entry in `models.json` must be removed. Without Inkpen, add to
`~/.pi/agent/models.json`

```json
"inkwell": {
  "api": "openai-completions",
  "apiKey": "inkwell",
  "baseUrl": "http://127.0.0.1:8085/v1",
  "compat": { "supportsDeveloperRole": false, "maxTokensField": "max_tokens" },
  "models": [{ "id": "inkling-2-mini", "name": "Inkling 2 Mini (Inkwell)", "input": ["text"],
               "reasoning": true, "contextWindow": 204800, "maxTokens": 16384 }]
}
```

then run `pi --model inkwell/inkling-2-mini --thinking low`.

**Unsloth Studio**: in its settings, under **Connections**, add a **Custom** provider (Studio's description: it
"works with any OpenAI-compatible endpoint") with Base URL `http://127.0.0.1:8085/v1`, then **Add connection** and
load the models.

Tool calls follow the model's chat template (`<|content_invoke_tool_json|>`) and are returned as OpenAI, Ollama or
Anthropic tool calls; tool results go back the same way. The full list of endpoints is in
[Reference](#http-endpoints).

## Using Inkwell from Claude Code

This is different from the section above: here Claude stays the model of Claude Code and sends tasks to Inkwell.
The `inkwell` skill tells Claude how to hand tasks to a local Inkwell and check what comes back. It covers briefs,
the prefix cache, sessions, and what to do when an answer is cut or loops. Its two scripts, `ask.py` and
`status.py`, need only Python 3.9 or later and work on macOS, Linux and Windows.

Install it from the marketplace:

```bash
claude plugin marketplace add fullo/claude-plugins-marketplace
claude plugin install inkwell@fullo-plugins
```

Update it:

```bash
claude plugin update inkwell@fullo-plugins
```

Without the marketplace, you can load the plugin straight from a copy of this repo for one session:
`claude --plugin-dir /path/to/inkwell`. The skill and its instructions are in
[skills/inkwell/SKILL.md](skills/inkwell/SKILL.md).

## Models

Inkwell runs the Unsloth GGUFs of Inkling-2-Mini from
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), in both of Unsloth's layouts
(`inkling2` and `inkling2_loop`).

Inkling-2-Mini is a 26.4B-parameter mixture-of-experts model (3.4B active, 128 experts, top-8) with an unusual
architecture: 24 layers of which layers 6-17 run three times per token (48 layer visits), no RoPE (a learned
relative-position bias instead), short causal convolutions on K, V and the block outputs, attention sinks,
"attention residuals" (each layer reads a learned mix of earlier blocks) and a low-rank controller that feeds the
previous loop pass into the next one. The parameter counts and the loop are in the
[official announcement](https://thinkingmachines.ai/news/inkling-2-mini/); the other details come from Unsloth's
llama.cpp implementation (`src/models/inkling2*.cpp`), which Inkwell was ported from. Inkwell implements exactly
this model, so every kernel is specialized for it. Two other models have their own engines: see
[Other models](#other-models-qwen4-and-mistral-5-nano).

| file | size | role | fits in 16 GB |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | **fast** mode | yes: 14.5 GiB of VRAM with 32K tokens and mixed memory |
| `Inkling-2-Mini-official-NVFP4.gguf` | 15.6 GB | **precise** mode: every expert in NVFP4, built from the official weights (see below) | no: with mixed memory 1.97 GiB in system memory with 32K tokens and 2.81 GiB with 128K (experts and the token-embedding table, 0.24 GiB) |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | precise mode if the file above is missing: the same weights, but experts of layers 20-23 in Q8_0 | no (not measured) |
| `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | **ultra-fast** mode, meant for 12 GB cards (experts at about 2 bits) | yes: 11.1 GiB of VRAM with 32K tokens, 12.5 GiB with 128K (mixed memory; measured with v0.7.0) |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.9 GB | quality reference | no |

Supported tensor types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL,
IQ4_XS, NVFP4 and Q2_0 (Unsloth's 2-bit type: 64 values in 18 bytes). MXFP4 and the 1-bit types other than IQ1_S
are not supported. Fine-tunes exported by Unsloth as
merged GGUFs with these types work. The vision projector (`mmproj`) and the DSpark draft model are not used.

### The precise GGUF from the official weights

The official checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
ships the experts of layers 0-19 in NVFP4 and those of layers 20-23 in MXFP8. Unsloth's UD-Q4_K_XL already contains
the official NVFP4 experts bit for bit (and Q8_0/BF16/F32 copies of everything else), but keeps layers 20-23 in
Q8_0. `tools/convert_official.py` rebuilds the file with those four layers requantized from MXFP8 to NVFP4, so the
file is 2.0 GB smaller (15.6 against 17.6 GB) and more of it fits on the card. With 0.8 it agrees with UD-Q8_K_XL
on 97.25% of the next tokens with 16-bit memory ([Benchmarks](#benchmarks)); UD-Q4_K_XL was not measured.

It needs UD-Q4_K_XL as a template for metadata and tokenizer, the official weights (the converter only reads
`model-00001-of-00001.safetensors`), and a Python with numpy, torch and `gguf`. Unsloth Studio's
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe`) has all three.

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors --local-dir models\Inkling-2-Mini-official
python tools\convert_official.py --official models\Inkling-2-Mini-official --template models\Inkling-2-Mini-UD-Q4_K_XL.gguf --out models\Inkling-2-Mini-official-NVFP4.gguf --verify
```

Afterwards `models\Inkling-2-Mini-official` and UD-Q4_K_XL can be deleted:
UD-Q4_K_XL is only the fallback when the NVFP4 file is missing. Tensor mapping, formats and measurements:
[docs/official-nvfp4.md](docs/official-nvfp4.md) (in Italian).

### Where Inkwell looks for the weights

In this order:

1. the `--model` / `--model-precise` / `--model-ultra-fast` options;
2. the `INKWELL_MODEL` / `INKWELL_MODEL_PRECISE` / `INKWELL_MODEL_ULTRA_FAST` variables;
3. an `inkwell.json` file in the folder you start Inkwell from;
4. the `models/` folder, by file name;
5. the Hugging Face caches (`HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub`).

`model` is the fast mode, `model_precise` the precise one, `model_ultra_fast` the ultra-fast one. `inkwell.json` is JSON, so write the paths with `/` or
with doubled `\`:

```json
{
  "model": "D:/llm/Inkling-2-Mini-UD-IQ3_XXS.gguf",
  "model_precise": "D:/llm/Inkling-2-Mini-official-NVFP4.gguf",
  "corpus": "D:/llm/corpus.txt"
}
```

(`corpus` is only used by the development commands `ppl`, `niah` and `matrix`.)

## Other models: Qwen4 and Mistral 5 Nano

Since 0.10.0 `inkwell serve` also runs two other mixture-of-experts models. It reads `general.architecture` in the
GGUF given with `--model` and starts the engine of that family; nothing else is needed. These two engines are for
local tests and course work next to Inkling. They are newer and have fewer measurements than the Inkling engine:
every number below is from the folder it links, measured on 27-29 December 2026 with the code of this release.

| | Qwen4-35B-A3B | Mistral 5 Nano (Preview) |
|---|---|---|
| GGUF architecture | `qwen4exp` | `nemochonk` |
| file used | Unsloth [`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) on the PC (20.5 + 11.5 GB), `UD-IQ3_XXS` on the Mac | ggml-org [`MXFP4`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) (53.4 GB, experts in MXFP4, the rest Q8_0) |
| engines | CUDA (PC) and Metal (Mac) | CUDA only (the PC: the file does not fit in the memory of the Macs) |
| model names in `/v1/models` | `qwen4-35b-a3b`, `qwen4-35b-a3b-uncensored` | `mistral5-nano`, `mistral5-nano-uncensored` |
| default context of `serve` | 32,768 (`--ctx`) | 32,768 (`--ctx`) |

The same things as with Inkling: the OpenAI, Anthropic and Ollama endpoints, tool calls in each model's own chat
template, reasoning streamed apart from the answer, the loop guard, the API key, checkpoints in memory and the disk
cache (`--kv-cache-dir`), the 8-bit/4-bit KV (`--kv`, default `mix`) and the LoRA "uncensored" switched on per
request by the model name (`--lora FILE`). pi and Inkpen were tried with both on the PC
([Qwen4](docs/measurements/2026-12-28_qwen4-clients/README.md), [Nano](docs/measurements/2026-12-29_nano-server/README.md));
Inkpen 0.7.1 reads their context from the server's profile. Not yet: the console's routing telemetry,
named sessions (`X-Inkwell-Session`) and `inkwell chat`.

```
inkwell serve --model models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --lora models/lora-uncensored-qwen4/adapter_model.safetensors
inkwell serve --model models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --lora models/lora-uncensored-nano/adapter_model.safetensors
```

**How they were checked.** As for Inkling, each model has a CPU reference written from llama.cpp's implementation
(`inkwell qwen4-ref`, `inkwell mistral5-ref`), checked against llama.cpp on the CPU, and each GPU engine is checked
against that reference token by token.

| check | Qwen4 | Nano |
|---|---|---|
| CPU reference against llama.cpp, perplexity | 4.066 = 4.066 (387 tokens; [data](docs/measurements/2026-12-27_qwen4-oracle/README.md)) | 4.246 against 4.247 and 4.250 (371 tokens; KLD 0.0019, llama.cpp against itself 0.0027; [data](docs/measurements/2026-12-28_nano-oracle/README.md)) |
| GPU against the CPU reference, mean KLD | CUDA 0.000079, same top-1 93/93 ([data](docs/measurements/2026-12-28_qwen4-cuda/README.md)); Metal 0.000558, 93/93 ([data](docs/measurements/2026-12-27_qwen4-metal/README.md)) | CUDA 0.00012 token by token, 0.00004 with the prompt in chunks ([data](docs/measurements/2026-12-28_nano-gpu/README.md)) |
| same logits at every run | 10 of 10 ([data](docs/measurements/2026-12-28_qwen4-determinism/README.md)) | 10 of 10 (same folder) |
| KV 8 bit / 4 bit, KLD against the CPU | CUDA 0.0085 / 0.026 ([data](docs/measurements/2026-12-28_qwen4-kv/README.md)); Metal 0.0056 / 0.022 ([data](docs/measurements/2026-12-28_qwen4-metal-kv/README.md)) | 0.0005 / 0.0034 ([data](docs/measurements/2026-12-29_nano-kv/README.md)) |

**Speed.** Medians of three runs on a quiet machine, or the range of the runs where one is given.

| | Qwen4, PC (CUDA) | Qwen4, Mac M5 Pro (Metal) | Nano, PC (CUDA) |
|---|---|---|---|
| generation, "The capital of France is", greedy, 128 tokens | 65.7-66.2 tok/s ([data](docs/measurements/2026-12-28_qwen4-fused/README.md), [repeatable build](docs/measurements/2026-12-28_qwen4-determinism/README.md)) | 62.6 tok/s ([data](docs/measurements/2026-12-28_qwen4-metal-decode/README.md)) | 15.9 tok/s at context 4096, 15.3 at 32K with KV `mix` ([data](docs/measurements/2026-12-28_nano-gpu/README.md), [32K](docs/measurements/2026-12-29_nano-kv/README.md)) |
| prompt reading | 441.5 tok/s on 2,300 tokens (chunks of 512, the default; 607.8 with `INKWELL_Q4_PT=2048`; [data](docs/measurements/2026-12-28_qwen4-prefill/README.md)) | 402.4 tok/s on 2,300 tokens ([data](docs/measurements/2026-12-28_qwen4-metal-prefill/README.md)) | 60.9 tok/s on 371 tokens, 57.1 on 3,138 ([data](docs/measurements/2026-12-28_nano-gpu/README.md)) |
| resume from the disk cache after a restart | 432-token prompt: 416 tokens restored in 0.07 s ([data](docs/measurements/2026-12-28_qwen4-checkpoints/README.md)) | 0.03 s ([data](docs/measurements/2026-12-28_qwen4-metal-server/README.md)) | 106 tokens restored in 0.09 s ([data](docs/measurements/2026-12-29_nano-server/README.md)) |

On the PC both engines keep part of the experts in system memory and move them with an LRU cache, as Inkling's
engine does. Qwen4 holds 7,056 of its 10,240 experts in VRAM (13.66 GiB in VRAM, 5.05 GiB of experts in RAM;
[data](docs/measurements/2026-12-28_qwen4-expert-lru/README.md)). The Nano at 32K holds about 2,850 of its 14,336 experts in
VRAM (13.82 GiB) and copies the others from the mapped file when they are picked: its generation is bound by those
copies, not by the attention ([data](docs/measurements/2026-12-29_nano-kv/README.md)). On the Mac, Qwen4 at 32K with
KV `mix` takes 16.03 GiB of mapped weights and 1.00 GiB of own buffers, under the 17.76 GiB the GPU may use; with
f16 KV the first batch is refused, so `mix` is needed there
([data](docs/measurements/2026-12-28_qwen4-metal-server/README.md)).

**The LoRA "uncensored".** Qwen4:
[OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)
(rank 2), perplexity +1.05% on the CPU reference ([data](docs/measurements/2026-12-27_qwen4-lora/README.md)), on 16
cybersecurity prompts full refusals 3 → 0 and partial 1 → 0 on the Mac
([data](docs/measurements/2026-12-27_qwen4-metal/README.md)). Nano:
[OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA)
(rank 3, commit 2855216), perplexity 4.248 → 4.286 (+0.9%), on the same 16 prompts no full refusals with or without
it and partial refusals 4 → 0; the reasoning needs a budget of about 4,096 tokens on these prompts
([data](docs/measurements/2026-12-29_nano-server/lora.md)).

**Other GGUF files.** On 28 December Unsloth published new "Dynamic 3.5" files of Qwen4; `UD-IQ4_XS` did not
change, and the second part (11.5 GB) is the same file in every folder. The CUDA engine of 0.10.0 also loads
`UD-Q3_K_XL` (19.4 GB, experts partly IQ3_S) and `UD-Q4_K_XL` (25.1 GB). Measured on the PC on 2 January 2027 with
the 0.10.0 code ([data](docs/measurements/2027-01-02_qwen4-ud35/README.md)):

| | `UD-IQ4_XS` | `UD-Q3_K_XL` | `UD-Q4_K_XL` |
|---|---|---|---|
| GPU against the CPU reference, mean KLD, 387 tokens | 0.000976 | 0.000555 | 0.000112 |
| perplexity, 387 tokens / NLL from 2052 of 2,300 tokens | 4.073 / 0.8841 | 4.165 / 0.9025 | 4.180 / 0.8666 |
| generation, 128 tokens (3 runs) | 58.5-59.1 tok/s | 61.4-62.2 tok/s | 54.8-55.0 tok/s |
| prompt reading, 2,300 tokens | 435-441 tok/s | 475-483 tok/s | 352-353 tok/s |
| experts in system memory / lowest free system RAM during the run | 5.55 / 11.6 GiB | 4.67 / 13.4 GiB | 9.98 / 2.9 GiB |

On the 93-token check `UD-Q3_K_XL` departs from the CPU at one position (mean KLD 0.0013): there the router of
layer 24 has two experts 0.000013 apart, and the GPU and the CPU keep different ones; up to that position the two
agree exactly, so the IQ3_S kernels compute what the CPU does
([data](docs/measurements/2027-01-02_qwen4-ud35/README.md)). `UD-Q4_K_XL` leaves under 3 GiB of RAM free on a
48 GB PC. `UD-IQ3_XXS` on CUDA has not been measured.

## Modes: precise, fast and ultra-fast

Only one set of weights fits in VRAM at a time. With the model name `inkling-2-mini` the server chooses
(`src/server.rs`):

```mermaid
flowchart LR
    R[request] --> F{prompt + min of max_tokens and 8192<br/>fits ctx-precise?}
    F -- yes --> P[precise: official NVFP4<br/>least used experts in RAM<br/>KV compressed first]
    F -- no --> V{fast weights fit<br/>in free VRAM?}
    V -- yes --> Q[fast: UD-IQ3_XXS<br/>all in VRAM<br/>context 204,800 by default]
    V -- no --> U[ultra-fast: UD-IQ2_XXS<br/>8.5 GB, for 12 GB cards]
    C[conversation already<br/>running on fast weights] -.stays.-> Q
```

- The KV cache is compressed before the weights lose precision: the precise mode always uses the compressed KV
  (`--kv`), and only a request whose prompt plus `max_tokens` (counted up to 8,192) does not fit the precise context
  (65,536 tokens by default) moves to the fast weights.
- A conversation that continues on the fast weights stays there when it shares at least 4,096 tokens of its
  beginning with the one already loaded and the model name does not ask for the precise mode.
- Switching weights frees the VRAM and loads the other file.
- The model names `inkling-2-mini-fast`, `inkling-2-mini-precise` and `inkling-2-mini-ultra-fast` force a mode: any
  model name that contains `ultra`, `precis`, or `fast` / `veloc` forces that mode. With `--mode fast` or `--mode ultra_fast` the
  precise file is not opened at all.
- **Ultra-fast** runs UD-IQ2_XXS (8.5 GB; experts at about 2 bits). At startup Inkwell checks the free VRAM: if
  the fast weights plus buffers and 32K tokens of KV do not fit, the ultra-fast weights take their place, with the
  largest context that fits (at most 262,144; `--ctx-ultra-fast` sets it). On the 16 GB card, with 32K tokens and
  mixed memory, it generates at 72.5 tokens/s against 70.3 for the fast mode and uses 11.1 GiB of VRAM against
  14.6 ([measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md); both stay on the card, so
  0.8 runs the same code), but it agrees less with the reference: 92.3% same top-1 token against 95.9%, so about one
  prediction in 13 differs, against one in 25 ([quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). It is only used when asked for or when
  nothing else fits. It was built for 12 GB cards but has not been tested on one.

## Long context: KV cache compression and the disk cache

The KV cache grows only in the 8 global-attention visits per token (layers 5 and 23, and 11 and 17 in each of the
three loop passes). The other 40 visits use a 1,024-token sliding window, held in a ring of 1,024 positions plus one
prompt chunk per visit: about 250 MB with 512-token chunks and about 500 MB with 2,048-token chunks (40 × (1,024 +
chunk) × 4 KB).

| `--kv` | bytes per token | at 49,152 tokens, against `f16` with the same weights ([measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)) |
|---|---|---|
| `f16` | 32 KB | reference |
| `q8` | 17 KB | no measurable difference (98.5% same top-1 token) |
| `mix[:N]` | 9 KB + a fixed ring | no measurable difference (98.4% same top-1 token): the latest N tokens (default 8,192) in 8 bit, older ones in 4 bit |
| `q4` | 9 KB | ΔNLL +0.0009 (+0.0008 to +0.0014 in 3 runs), 97.9% same top-1 token |

Both quantized formats use 32-value groups with an f16 scale. The token-embedding table (one row read per token)
lives in pinned host memory, and when weights + KV + buffers exceed the VRAM, the least used experts move to pinned
host memory one by one ([why these](#which-experts-go-to-system-memory)); during generation the GPU swaps a picked
expert in RAM with the least recently used one in VRAM, prompt reading copies them to VRAM once per layer.
`INKWELL_HOST_GB` forces the amount.

**Disk KV cache.** After every long prompt the server saves its state: the KV rows of the global-attention layers
(shared) and checkpoints at message boundaries (the sliding-window rings, the 8-bit ring of the mixed KV and the
convolution states). A later prompt that starts the same way reloads the longest saved prefix instead of reading it
again. Measured after a restart with a 130,676-token conversation ([resume](docs/measurements/2026-12-12_v0.7.4-release/results.md#resume-after-a-restart)): the
first request after the restart, state restored from disk included, took 2.9 s with 0.7.4 with 8-bit and with 4-bit
memory, where reading the text had taken 124.3 and 99.0 s; the files take 3.04 GB and 2.73 GB. Since 0.8 the files also carry
XXH64 checksums, checked while they are read (about 0.5 s for the 3.04 GB file at the 6.2 GB/s measured on this PC). On
2026-12-13 the resume was measured again, but on that day the PC read the weights slowly from disk for both versions
(42 s instead of 4-29 s), so it is not a clean comparison: started the same afternoon, two runs each, 0.8 answered
from the cache 15.2 s after the server was up and 0.7.4 12.4 s; the two runs do not separate the checksums from the
reading of the file ([data](docs/measurements/2026-12-13_v0.8-cuda/results.md#4-speed-inkwell-only-rawspeed)).

```mermaid
flowchart LR
    subgraph prompt
      A[system + memory files] --> B[book / documents] --> C[conversation] --> D[new turn]
    end
    A -.checkpoint.-> K[(kvcache/*.inkv)]
    B -.checkpoint.-> K
    C -.checkpoint.-> K
    K -- reload longest prefix --> E[prefill only the new turn]
```

**Sessions (projects).** Only one long KV fits in 16 GB, so Inkwell keeps one session in VRAM and the others on disk.
A client can name the session with the header `X-Inkwell-Session: <name>` (1-64 letters, digits, `.`, `_`, `-`), for
example the name of the project. When a request of another session arrives, Inkwell first saves the KV in VRAM to
the disk cache, then serves the new request (from its own saved state, if any); without a name, the same happens when
a prompt would overwrite 2,048 tokens or more of the KV in VRAM. The save after a long prompt is done after the
answer is sent, not before it; for a named session it is done right away only when the request read 16,384 new tokens
or more, otherwise when another session takes the VRAM. A request that waits meanwhile reports the seconds in `usage.inkwell_queue_s`, and
`/v1/inkwell/profile` says what the engine is doing (`activity`) and which session is in VRAM (`session`). Measured
before this change, with `main` cd4e0db ([sessions](docs/measurements/2026-12-13_sessions/results.md)): the save
takes about 3 s per GB (8.3 s for 116,569 tokens at 8 bits, a 2.80 GB file), a resume 0.8-0.9 s from the Windows
file cache and at most 5.1 s from the disk, against 110.3 s to read the prompt again. The KV is still found by its
tokens: a name never makes Inkwell reuse a KV computed on another text.

**Smaller checkpoints (0.8.2).** A checkpoint now keeps only the last 1,024 positions (the window) of each
sliding-window ring, not the whole ring of window + prompt chunk. Measured with the fast file and three checkpoints
per file ([data](docs/measurements/2026-12-21_ckpt-ring/results.md#4-size-and-time-on-disk-rawsizes-scriptssessionspy-scriptssizes_tablepy)):
at 116,569 tokens the file goes from 2.80 to 2.54 GB with 8-bit memory and from 2.60 to 1.59 GB with 4-bit memory;
with 4-bit memory the save takes 4.5 s instead of 7.3 s and reading the file cold 2.9 s instead of 4.7 s. A file
written with one prompt chunk now loads into an engine that reads prompts with another. Files of 0.8.1 and earlier do
not match the new format: they are skipped and the prompt is read again (no error).

## Teaching console

Open `http://127.0.0.1:8085/console` (or the **Console** link at the top of the chat) to watch how the engine works
while it answers. It is meant for learning how a mixture-of-experts model runs, not only for monitoring.

![The teaching console: the path of a token, the expert routing map, memory and GPU](docs/console.png)

In the picture: Inkwell 0.7 in precise mode with a 64K context, token by token with no pause. The orange marks on
the map are the experts kept in RAM.

- **The path of a token.** Each token goes through 48 visits: layers 0-5, layers 6-17 three times (the loop), then
  18-23. Visits with global attention and visits with some experts in RAM are marked; in token-by-token mode each
  visit lists the 8 experts it chose.
- **Routing map.** One row per visit, one column per expert (128): how often the router chose each expert, for the
  last request or since the last reset, separately for prefill and generation. Each expert kept in RAM is marked, so
  you can see how often the router picks them.
- **Token by token.** Generation is slowed down on purpose (a pause of 0-2 s you choose) so that a person can follow
  it. Click a token to see the experts of every visit and the five next tokens the model was choosing between, with
  their probabilities.
- **Prefill and generation**, with tokens/s and an estimate of the memory bandwidth used, against 420 GB/s (this
  card measured 423-429 GB/s, [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md)).
- **Memory**: VRAM split into weights, KV cache and other programs; experts in RAM and the PCIe traffic they cause.
- **GPU**: load, power, temperature, clocks and PCIe, read from the driver (NVML, loaded when a console first asks
  for the telemetry).

**Cost.** The routing kernels are recorded into the CUDA graphs only while a console polls the server (in the last
5 s); the graphs are recorded again between requests, so the routing shows from the request after you open the
page. The five alternatives of each token are computed only in token-by-token mode. After 30 s without mouse or
keyboard input the page goes to standby and stops polling (a Resume button brings it back). With the console closed
nothing changes, and the token-by-token pause does not apply either. Measured in precise mode with a 929-token
prompt and 256 generated tokens, median of 3 requests (0.8.1, [console cost](docs/measurements/2026-12-21_v0.8.1-readme/results.md#console-cost)): console closed 75.0
tokens/s, open in cumulative mode 73.9 (−1.5%), open in token-by-token mode with no pause 71.5 (−4.7%).
On the Mac (M5 Pro, fast mode, 1,342-token prompt, 256 tokens, median of 3,
[measured](docs/measurements/2026-12-13_v0.8-mac-m5/results.md#5-console-on-the-mac-60)): console closed 44.68 tokens/s,
open in cumulative mode 44.46 (−0.5%), open in token-by-token mode with no pause 43.86 (−1.8%).

## Reference

### Commands

| command | what it does |
|---|---|
| `inkwell serve` | HTTP server: web GUI, OpenAI, Ollama and Anthropic APIs, automatic modes, disk KV cache |
| `inkwell chat` | interactive chat in the terminal |
| `inkwell gen --prompt TEXT` | one answer, with timings |
| `inkwell tokenize TEXT` | token ids |

Options of `serve`:

| option | default | meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8085` | listening address; any address that is not a loopback one (`0.0.0.0`, a LAN address) needs `--api-key` ([access from other machines](#access-from-other-machines)) |
| `--api-key` | none (or `INKWELL_API_KEY`) | key the clients send as `Authorization: Bearer KEY` or `x-api-key: KEY`; at least 16 characters; with a key every request needs it, also from this machine |
| `--local-no-key` | off | with `--api-key`: the programs of this machine need no key (not with a proxy or a tunnel on the machine) |
| `--cors-origin` | none | web origins allowed besides the server's own pages, comma-separated (`*`: any) |
| `--allowed-host` | none | names, besides `localhost` and IP addresses, accepted in the `Host` header of requests without the key |
| `--max-body-mb` | `32` | largest request body; larger ones get 413 |
| `--model` | auto-discovered IQ3_XXS | weights of the fast mode |
| `--model-precise` | auto-discovered official NVFP4, else Q4_K_XL | weights of the precise mode (if missing: fast only) |
| `--model-ultra-fast` | auto-discovered IQ2_XXS | weights of the ultra-fast mode (used when the fast ones do not fit) |
| `--mode` | `auto` | `auto`, `fast`, `precise` or `ultra_fast` |
| `--ctx` | `204800` | context of the fast mode, in tokens; `auto`: the largest one that keeps every weight in VRAM (at most 262144) |
| `--ctx-precise` | `65536` | context of the precise mode; `auto` as above (65536 when the weights do not fit in VRAM anyway) |
| `--ctx-ultra-fast` | what fits, at most 262144 | context of the ultra-fast mode; `auto` sizes it with the engine's own formula |
| `--kv` | `mix` | KV cache storage: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | default reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `max` (or `xhigh`, the same) or 0-0.99 |
| `--max-tokens` | `32768` | answer length of a request that sets no `max_tokens` (before: the whole context) |
| `--loop-guard` | `30:20` | stops the generation when a run of 30 tokens has come back 20 times in the thinking, or 40 times in the answer (`off` disables it); per request: `inkwell_loop_guard` |
| `--kv-cache-dir` | `kvcache` | directory of the disk KV cache |
| `--kv-cache-gb` | `40` | disk space of the cache (least recently used files go first); `0` disables it |
| `--kv-cache-min` | `8192` | prompts shorter than this are not saved |
| `--sessions-keep` | `3` | named sessions used last whose files the cache keeps before the others: when it is full, anonymous files go first, then the other sessions, least recently used first; pinned sessions never |
| `--profile` | `inkwell-profile.json` | measured profile served to harnesses (see [For harness authors](#for-harness-authors)) |

Options of `chat` and `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1.0;
0 is greedy), `--top-p` (1.0), `--seed`, `--effort` (0.9 by default: a number from 0 to 0.99, or a name as in `serve`), `--think` (show the reasoning), `--system TEXT`
(chat), `--prompt TEXT` and `--n` (maximum new tokens, gen).

Development commands (see `src/main.rs`): `ppl` (teacher-forced perplexity on a corpus, with top-1 agreement
against a saved reference; flags `--model`, `--corpus`, `--n`, `--kv`, `--save`, `--ref`), `niah`
(needle-in-a-haystack; flags `--ctx`, `--depths`, `--kv`, `--effort`), `matrix` (speed and memory of one
configuration), `bench`, `dbench`, `profile`, `pprof` (per-kernel times of one prompt chunk), `vbench`, `specbench`,
`gpu-check` and `pcheck` (GPU against the CPU reference), `ref` (CPU reference), `inspect`, `dequant`, `dequant-raw`.
On macOS also `metal-test`, `metal-gen`, `metal-prefill` and `metal-ppl` ([macOS](#macos-apple-silicon)).

### Access from other machines

By default Inkwell listens on `127.0.0.1` and only this machine reaches it. To use it from the local network (an agent
on another PC, a phone), listen on the network and give it a key; without the key it does not start:

```
openssl rand -hex 24          # once: a random key
inkwell serve --host 0.0.0.0 --api-key KEY
```

Clients send the key as `Authorization: Bearer KEY` (OpenAI and Ollama clients: it is their "API key" field) or as
`x-api-key: KEY` (Anthropic); for Inkpen set `INKWELL_API_KEY=KEY` in the environment of pi. The GUI and the console
ask for it the first time the API answers 401 and keep it in the browser.

- **With a key, every request needs it, also the ones from this machine.** Behind a reverse proxy or a tunnel on
  the same machine (nginx, cloudflared, ngrok, `ssh -R`) every client of the internet reaches Inkwell from
  127.0.0.1, and nothing in the request tells it from a local program. On a machine with no proxy or tunnel,
  `--local-no-key` lets the programs of this machine in without the key again. A request that says it was forwarded
  (`X-Forwarded-For`, `Forwarded`, `Via`, `X-Real-IP`, `CF-Connecting-IP`...) always needs the key.
- **Without a key** (Inkwell listening on `127.0.0.1`) only this machine is served, and only with a `Host` of
  `localhost` or an IP address (`--allowed-host` adds names): a site whose name points to 127.0.0.1 (DNS rebinding)
  is refused.
- **Web pages**: a request that carries an `Origin` is accepted only from the pages of Inkwell itself or from the
  origins given with `--cors-origin`; any other page is refused before the server does anything. `--cors-origin '*'`
  is accepted only together with a key.
- **Limits**: at most 64 requests open at once (503 beyond), a body of at most 32 MB (`--max-body-mb`, 413 beyond).
- **What is not covered**: the HTTP library (tiny_http) gives every connection a thread and reads the request line
  and the headers with no time or size limit, before Inkwell sees them. The key travels in clear over HTTP. To expose
  Inkwell to the internet, put in front a reverse proxy with TLS, timeouts and connection limits, and keep the key
  (without `--local-no-key`).

### HTTP endpoints

| endpoint | notes |
|---|---|
| `GET /` | web GUI |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tools, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatic), `inkling-2-mini-fast`, `inkling-2-mini-precise`, `inkling-2-mini-ultra-fast` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages (for Claude Code): SSE streaming, `thinking`, `tool_use` / `tool_result`; text only |
| `POST /api/chat`, `POST /api/generate` | Ollama: NDJSON streaming, `think`, `tools`, `options.temperature / top_p / seed / num_predict / stop` |
| `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` | Ollama metadata |
| `GET /v1/inkwell/profile` | measured profile and live state for harnesses |
| `GET /v1/inkwell/sessions` | named sessions of the disk cache: files, bytes, tokens, last use, pinned, kept, in VRAM |
| `POST /v1/inkwell/sessions/{name}/suspend` | save that session now, if it is the one in VRAM (for example before closing the client) |
| `POST /v1/inkwell/sessions/{name}/pin` | `{"pinned": true}` keeps its files whatever the eviction; `false` releases them |
| `DELETE /v1/inkwell/sessions/{name}` | delete the files of that session |
| `GET /console` | the [teaching console](#teaching-console) |
| `GET /v1/inkwell/telemetry?since=N` | everything the console draws, as JSON; tokens newer than `N` only |
| `POST /v1/inkwell/console` | `{"mode": "cumulative" \| "token", "delay_ms": 400, "reset": true}` |

### Environment variables

| variable | meaning |
|---|---|
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_MODEL_ULTRA_FAST`, `INKWELL_CORPUS` | default paths (see [where Inkwell looks for the weights](#where-inkwell-looks-for-the-weights)) |
| `INKWELL_KV` | KV storage of the development commands (`f16` by default); `serve`, `chat` and `gen` use `--kv` instead |
| `INKWELL_PT` | force the prompt chunk (512, 1,024 or 2,048 tokens; by default the largest that fits in the free VRAM; with `INKWELL_LOAN=1` and experts in RAM, 1,024) |
| `INKWELL_LOAN` | `1`: lend the buffers of prompt reading to the experts in RAM while tokens are generated, and read prompts in chunks of 1,024 tokens (CUDA, 0.8.2, off by default). Precise file, 8-bit memory, 32K: prompt 1,315 → 1,516 tokens/s, generation 61.6 → 62.2, short turns not slower, but a few more experts stay in RAM while a prompt is read ([data](docs/measurements/2026-12-21_prompt-loan-small/results.md)). `INKWELL_LOAN_FILL=1` fills the lent places all at once, `INKWELL_LOAN_SMALL` sets the largest chunk that keeps them (256) |
| `INKWELL_HOST_GB` | force this many GB of expert weights into host memory |
| `INKWELL_EXPERT_PROFILE` | file of expert use frequencies that decides which experts go to host memory at load; `off` puts whole expert tensors there, as v0.6 did (default: the profile built into the program, `profiles/inkling-2-mini-experts.json`) |
| `INKWELL_EXPERT_PREFILL_WEIGHT` | weight of prompt reading in that choice (default 4) |
| `INKWELL_STAGE_MB` | size of each of the two VRAM buffers into which prompt reading copies the experts in host memory (default 128; 0 = no limit) |
| `INKWELL_NO_STAGE_EXPERTS` | do not copy: prompt reading too reads the experts in host memory over PCIe, as generation does |
| `INKWELL_NO_ELASTIC` | no elastic expert places (CUDA, 0.8.1): by default, with experts in RAM, the part of the KV cache the conversation has not reached yet holds copies of the most used experts in RAM, which leave as the context grows. `INKWELL_ELASTIC_LOG=1` prints every change |
| `INKWELL_NO_EXPERT_LRU` | keep every expert where the profile put it at load. By default (CUDA) the GPU manages the VRAM places of the experts as a cache: during generation an expert picked in host memory is swapped with the least recently used one in VRAM |
| `INKWELL_EMBED_GPU` | keep the embedding table in VRAM |
| `INKWELL_CUDA_LIB_DIR` | directory of `nvrtc64_130_0.dll` (Windows) or `libnvrtc.so.13` (Linux) |
| `INKWELL_METAL_PT` | macOS: prompt chunk, 16 to 2,048 tokens (default: the largest of 2,048, 1,024 and 512 that fits next to the context, leaving 1 GiB) |
| `INKWELL_METAL_GEMV_R`, `INKWELL_METAL_GEMV_TG` | macOS: rows of a matrix-vector product per simdgroup (1, 2 or 4; default 2) and the threadgroups it aims at (default 512); `1` and `256` are the v0.7.2 kernels |
| `INKWELL_METAL_FLUSH` | macOS: when a token's work is sent to the GPU while it is still being encoded: default after the second layer, `1` after every layer, `0` only at the end (v0.7.2) |
| `INKWELL_METAL_PROFILE` | macOS: `metal-gen` and `metal-prefill` time every kernel (slower: each kernel runs alone); `profile` and `pprof` always do |
| `INKWELL_METAL_PROF` | macOS: how the profile times the kernels: by default GPU timestamps at the start and end of each kernel's own encoder, `cb` one command buffer per kernel (before 0.8: adds the cost of a command buffer to every kernel) |
| `INKWELL_METAL_ATTN_T` | macOS, M5 and later: the prompt attention runs on the Metal 4 matrix units with f32 operands (`gemmt_attn_b`), the default since 0.8 (32,000-token prompt +11%, [measured](docs/measurements/2026-12-13_v0.8-mac-m5/results.md)); `0` runs `attn_mma_b` as before |
| `INKWELL_METAL_ICB` | macOS: `1` encodes the kernels of a token once (indirect command buffer) and replays them for every token, as the CUDA graph does; off by default: on the M5 Pro it wrote 1-2% slower with the same NLL ([measured](docs/measurements/2026-12-13_v0.8-mac-m5/results.md)) |
| `INKWELL_METAL_GEMVS` | macOS: `1` turns on the matrix-vector product for short matrices (about 2% faster writing, one-token perplexity 3.8872 instead of 3.8796) |
| other `INKWELL_METAL_*` variables in `src/metal/` | macOS: older code paths, kept for comparisons and checks |
| `INKWELL_CTX` | context of the `bench` command |
| `INKWELL_SKIP=k1,k2` | skip these kernels (timing ablations: results become garbage) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disable the decode graph, the small-batch graphs, programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | small-batch GEMV off, expert-row staging off, rows per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | older code paths, kept for comparisons |
| `INKWELL_GEMM_F32`, `INKWELL_NO_SPLITK`, `INKWELL_QBN_E`, `INKWELL_QBN_D` | prompt reading: the float GEMM of v0.3 instead of the int8 tensor cores, no split-K for the small matrices (since 0.8.2 not needed for repeatable results: the split sums are added in a fixed order), activation rows per tile (experts, dense) |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | kernel micro-benchmarks in `profile` / `vbench` |
| other `INKWELL_*` variables in `src/` | development and timing switches (ablations, kernel variants); not meant for normal use |

## For harness authors

`GET /v1/inkwell/profile` returns the Inkwell version (`version`, also in `/health` and in the console), the current mode, the context of every mode, the KV storage, the files of the disk
cache, the measured speeds and costs of every mode on this machine (from `--profile`), and these rules.
`vram` holds the plan made at startup: the free VRAM and, per mode, the context, whether every weight stays in VRAM
with it, and the largest context that does for each prompt chunk (2,048, 1,024 and 512 tokens). `engine` holds what the
loaded engine really got: context, prompt chunk and GiB of experts in RAM. A reserved context costs no speed while
every weight is in VRAM (what slows generation is the number of tokens in it), so a harness can take the context as
given and choose only when to compact.

`--ctx auto` asks for the largest of those contexts. Measured on the 16 GB card
([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md), v0.7.0; the plan did not
change up to 0.8): 156,672 tokens for the
fast mode with the KV at 8 bits (163,840 already sends 18 experts to RAM), 262,144 with the mixed KV and for the
ultra-fast mode; in the precise mode no context keeps every weight in VRAM, so `auto` gives 65,536. `auto` sizes the
context for prompt chunks of 512 tokens, and smaller chunks read the prompt more slowly: with the fast weights and
8 bits, a 98,304-token prompt is read at 1,231 tokens/s in chunks of 512 and at 1,451 in chunks of 1,024 (generation is
57.1 tokens/s with both). `INKWELL_PT=1024` with `--ctx auto` gives the largest context for the 1,024 chunk instead
(131,072 tokens at 8 bits).

**What v0.7 and later change for a harness.** An agent loop reads new tokens at every round (tool results, files, the summary
after a compaction), so prompt reading matters as much as generation. In precise mode v0.7 reads prompts 1.5-1.8
times as fast as v0.6 with the same weights, and since 0.7.4 (so also in 0.8) Inkwell generates faster whenever experts are in RAM: 59.8 tokens/s at
32K, 42.4 at 128K and 50.7 on a 99,206-token book, with 8-bit memory (0.8.1, [data](docs/measurements/2026-12-21_v0.8.1-readme/results.md)).
Since 0.8.1 the unused part of the KV also holds copies of experts in RAM, so prompt reading is faster too.
How this was measured, and a real case of Claude handing pieces of a coding task to pi with Inkwell, are in
[the history, chapter 8](docs/history.md#8-v07-the-experts-that-work-most-stay-on-the-card). The lesson of that case:
pieces of 1-3 files, each with its tests and the needed lines of documentation, finished with every test green; the
same task given whole did not finish.

1. Put stable content first (system prompt, memory files, the book) and append new turns at the end: the prefix is
   reused from VRAM or from disk.
2. Do not edit or reorder earlier messages: that invalidates the cache from the first change on.
3. Use `inkling-2-mini` and let the server pick the weights; stay under the precise context when precision matters.
4. A follow-up turn only reads its own new tokens; plan compaction from the prefill rates of the profile.
5. The model's `generation_config.json` sets temperature 1.0; Inkwell's default top_p is 1.0.

**Managing long conversations.** The cache only helps while the beginning of the prompt stays byte for byte the
same: if an old message is edited or summarized, everything after it is read again.

- When the conversation must be compacted, keep the system prompt and the first messages untouched and summarize
  only the middle block; the new turns stay at the end.
- Keep the decisions taken in the chat (style, scope, names, things to avoid) in a block of fixed rules right after
  the system prompt, which survives every compaction. A harness can offer the model a tool such as `save_rule`,
  with the user's confirmation, to record them.
- A new rule can go at the end of the conversation at first (cheap: nothing is read again) and move into the rules
  block at the next compaction, when the middle is read again anyway. Append it to the block instead of rewriting
  the block: whatever comes before the first change keeps its cache.
- Convert web pages from HTML to Markdown before passing them to the model: the tags are dropped, so the same text
  takes fewer tokens.

**Checkpoints on request.** Inkwell saves a restorable state at the end of a long prompt and at some message
boundaries, but a harness knows better where the conversation will be cut. Put `"cache_control": {"type":
"ephemeral"}` on a message (OpenAI and Ollama APIs), or on a content block or tool (Anthropic API, as Claude Code
already does), and Inkwell keeps the state right after that message, in memory and on disk. The response lists the
positions that have one in `usage.inkwell_checkpoints` (`inkwell_checkpoints` in Ollama responses). At most 4 marks
per request; a mark inside a part that is already cached but has no saved state is read once more to create it (if that
means re-reading at most 8,192 tokens).
Mark the end of what you will keep when compacting: the next prompt that starts the same way resumes from there.

**What happened in a loop.** When the loop guard stops a generation, the client sees a normal stop for length and
`usage.inkwell_stop_reason: "loop"`. `usage.inkwell_loop` (`inkwell_loop` in Ollama responses) tells the rest:

```json
"inkwell_loop": {
  "part": "answer",
  "fragment": "The quick brown fox jumps over the lazy dog.\nThe quick brown fox jumps over the lazy dog.\nThe quick brown ",
  "repeats": 40,
  "started_at_token": 299,
  "stopped_at_token": 835,
  "last_coherent": "",
  "tokens": {"prompt": 44, "cached": 0, "generated": 835, "max_context": 32768},
  "settings": {"mode": "fast", "reasoning_effort": "none", "temperature": 0.0, "top_p": 1.0,
               "loop_guard": {"ngram": 30, "thinking": 20, "answer": 40}}
}
```

- `part` is `thinking` or `answer`; `fragment` is the repeated run and `repeats` how many times it was seen.
- `started_at_token` and `stopped_at_token` count the generated tokens from 1, thinking included: the difference is
  what the loop cost.
- `last_coherent` holds up to 200 characters written in that part right before the loop: empty when the part started
  with the loop, as here.
- `tokens` and `settings` are what the request really used, defaults included. `reasoning_effort` is a name, or a
  number when it matches none; `loop_guard` is `null` when the guard is off.

Every other response has the same object with `fragment`, `last_coherent` and the two positions set to `null`;
`repeats` is then the highest count seen (1: nothing came back; 0: fewer tokens than a run) and `part` where it was
seen. Check `fragment`, not `part`, to know whether there was a loop. In a stream the object is in the last usage
chunk or event; on `/v1/chat/completions` ask for it with `"stream_options": {"include_usage": true}`. The text of
a loop in the thinking is included also when the client did not ask to see the thinking.

**Side requests are free.** A request that branches off the conversation and is then dropped (a question "by the
way", a summary) used to leave nothing to resume from, so the next turn read everything again. Inkwell now keeps the
state right before the last message of every prompt, which is exactly where such a branch starts: the next turn of
the main conversation resumes from it (`"side_branches": true` in the profile).

A sample profile, measured on the machine above, is in
[docs/inkwell-profile.example.json](docs/inkwell-profile.example.json): copy it to `inkwell-profile.json` next to the
binary (or pass `--profile`) after measuring your own machine.

## Why it is accurate and fast

This section explains the ideas behind Inkwell in plain words. The architecture is in [How it works](#how-it-works),
the measurements in [Benchmarks](#benchmarks).

### Speed: writing text is limited by memory reads

To write one token, the card has to read the weights of the experts the router picked, the weights shared by every
token, and the memory of the conversation (the KV cache) of the global layers. The arithmetic on those numbers is
cheap compared with reading them. This card reads its memory at 423-429 GB/s
([measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); the specification says 448 GB/s,
[TechPowerUp](https://www.techpowerup.com/gpu-specs/geforce-rtx-5060-ti-16-gb.c4246)), so the fewer bytes a token
reads, the faster it is written. How many bytes one token reads was measured with Nsight Compute during the v0.6
work: see [the history, chapter 7](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work). Speed comes
from three things:

- **Read less.** The weights are stored in compact formats (2-4 bits per value) and expanded only inside the chip,
  right where they are used. The memory of the conversation is compressed too.
- **Read once.** Several steps that would each read and write memory are merged into a single step (a *fused
  kernel*): for example mixing the earlier layers, normalizing and projecting.
- **Do not wait.** The whole computation of a token is recorded once as a CUDA graph and replayed; the next token
  is picked on the card and stays there, so the card does not wait for the processor between tokens.

Reading a prompt is different: all its tokens are processed together, so each weight read from memory serves many
tokens and the limit becomes the arithmetic. Inkwell turns the compressed weights into 8-bit integers inside the
chip and multiplies them on the card's tensor cores. In fast mode it reads prompts 1.19-1.39 times as fast as the
faster llama.cpp build measured, from 32K to 256K tokens (same bits). In precise mode part of the experts is in
system memory: Inkwell copies them to the card in bulk while a prompt is read, and reads 32K tokens of source code at
1,317 tokens/s against 1,407 for Unsloth's llama.cpp build and 1,146 for the official one
([Measured against llama.cpp](#measured-against-llamacpp)). The disk cache avoids reading a text twice: a book or a long system
prompt is read once and restored from disk afterwards.

### Accuracy: where the errors come from, and how Inkwell limits them

Every compression rounds numbers. The loss is measured with two numbers, always against the largest Unsloth file
(UD-Q8_K_XL, 8 bits) with 16-bit memory, on 32,768 tokens of the llama.cpp sources
([quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)):

- **same top-1 token**: how often the compressed model would pick the same next token as the reference;
- **ΔNLL**: how much more "surprised" the compressed model is by the real text, on average, in nats per token.
  +0.001 means about 0.1% more perplexity (e^0.001 ≈ 1.001).

Inkwell's choices:

1. **Use the format the model was released in.** The experts of Inkling-2-Mini are published in NVFP4 (layers
   0-19), a 4-bit format with a scale every 16 values. Inkwell runs NVFP4 natively, so the precise file keeps those
   experts bit for bit ([docs/official-nvfp4.md](docs/official-nvfp4.md)). With 16-bit memory: precise file 97.25%
   same top-1 token and +0.0019; the 3-bit fast file 95.92% and +0.0061; the 2-bit ultra-fast file 92.21% and
   +0.0263 ([quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). Three runs of the precise file with 8-bit memory gave 97.25-97.32% and +0.0008
   to +0.0016, so differences smaller than about 0.001 are not differences.
2. **Compress the memory before the weights.** At 49,152 tokens, 8-bit and mixed memory show no measurable
   difference from 16-bit memory and 4-bit memory costs +0.0009 (+0.0008 to +0.0014 in three runs,
   [measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens));
   the fast file costs +0.0042 more than the precise one (0.0061 − 0.0019, with 16-bit memory). So the automatic mode
   keeps the precise weights and compresses the KV first; it moves to smaller weights only when the conversation no
   longer fits.
3. **Keep the recent past at 8 bits.** In the mixed memory the latest 8,192 tokens stay at 8 bits; only older ones
   go to 4 bits.
4. **Compress only what grows.** Of the 48 layer visits per token, 40 only look at the last 1,024 tokens. Only 8
   visits keep the whole conversation, so 262,144 tokens with 4-bit memory take 262,144 × 9,216 bytes = 2.4 GB.
5. **32-bit sums.** Sums are accumulated in 32-bit floating point. Every kernel is checked against a plain CPU
   implementation of the model (`src/model.rs`): on a 25-token test prompt the median KL divergence between the two
   is 0.0012 per token when generating, and 0.014 at the end of a batched prompt read
   (measured with v0.6.0,
   [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7.x).
6. **Same state, not a new one.** The disk cache saves the exact state after a long prompt. Restoring it gives the
   model the same memory it had, instead of computing it again.
7. **Move weights, do not change them.** When the precise weights do not fit in VRAM, some experts are kept in
   system memory, but they are the same bytes: with the split-K reduction off (`INKWELL_NO_SPLITK=1`, which makes
   the sums happen in a fixed order) the quality numbers of 0.8 (measured with the code of 0.7.4), with the expert cache moving experts, are identical
   to those of 0.6, digit for digit (97.32% and +0.00125 with 16-bit memory, two runs; [quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)).
   Since 0.8.2 the split sums are added in a fixed order also with split-K on, so two runs give the same bytes with
   the default settings ([data](docs/measurements/2026-12-21_splitk/results.md)).

### Which experts go to system memory

The precise file is 15.6 GB and the card has 16 GB, shared with the KV cache and the working buffers: with 32K
tokens and 8-bit memory 1.64 GiB of experts (392 of them) do not fit. They wait in the PC's memory (RAM), which the card reaches over the PCIe
bus. That bus is much slower than the card's own memory: about 13-14 GB/s on this PC
([measurement I](docs/measurements/2026-12-09_v0.7-stage-experts/results.md#1-bandwidth-inkwell-profile-inkwell_kbench1-inkwell_kvq8-rawbw)),
against 423-429 GB/s. Every GiB in RAM cost about 5 ms per generated token with v0.6
([measurement A](docs/measurements/2026-12-08_v0.6-v07pre/A-host-gb/results.md)). Two questions decide the speed:
which experts go to RAM, and how the card reads them.

**Which ones.** In every layer the model picks 8 of its 128 experts for each token, and it does not pick them evenly.
In 48 requests of 8 kinds (code in three languages, course writing, document analysis, data tables, technical
English, tool use), the 11% of experts used least received about 1% of the picks
([measurement F](docs/measurements/2026-12-08_v0.6-v07pre/F-tasks/analysis.md)). Up to v0.6 Inkwell sent whole layers
to RAM, so a rarely used expert and a very busy one went together. Since v0.7 it sends single experts, the cheapest
first. A profile built into the program (`profiles/inkling-2-mini-experts.json`) counts how often each expert was
picked; the cost of an expert per byte is how often it is picked per generated token plus a term for prompt reading,
explained below. Think of a small library: the books asked for every day stay on the counter, the ones nobody asks
for go to the store room, one by one, instead of whole shelves.

**The loop makes some experts cost three times as much.** Inkling-2-Mini runs layers 6-17 three times for every
token. When it reads a prompt, a block of 512 tokens uses almost all 128 experts of every layer, so an expert in RAM
in one of those layers crosses the bus three times per block, even if generation rarely picks it. The cost per byte
therefore adds `INKWELL_EXPERT_PREFILL_WEIGHT` (4 by default, the best of 0, 1 and 4) × the visits of its layer ÷ the
block size. With weight 4, 35 of the experts in RAM are in the looped layers, instead of 101
([measurement H2](docs/measurements/2026-12-08_v0.7-hot-experts/results.md)).

**How they are read.** While generating, a token needs only a few experts per layer. The VRAM places of the experts
work as a cache, managed by the GPU inside the CUDA graph: after the router of every layer a small kernel marks the 8
picked experts as used and, for each one still in RAM, swaps it with the expert in VRAM of the same format and size
used least recently, in any layer. The expert that leaves takes the RAM place of the one that enters, so RAM and VRAM
use do not change, and the weights only move: the GPU computes the same numbers (perplexity and needle in a haystack
measured unchanged). The three passes of the loop then find the expert in VRAM. In precise mode at 64K with 8-bit
memory, 0.22-0.60% of the picks came from RAM in each turn of a coding session and of one that changes topic, and
writing ran at 65.6-67.8 tokens/s (median of 3 runs) in every turn of both ([measurement](docs/measurements/2026-12-12_expert-lru/results.md),
with the code of 0.7.4 built before its release, the same CUDA code as 0.8).

**Elastic places (0.8.1).** The KV cache is reserved for the whole context at load, but a conversation shorter than
that leaves its end empty. Since 0.8.1 that part of the large KV streams holds extra places of the same cache, filled
at load with the most used experts in RAM. An expert in one keeps its place in RAM, so filling a place is a copy one
way and leaving one moves no bytes. A place leaves before the KV comes within 4,096 tokens of it, and comes back when
a shorter conversation starts. With 262,144 tokens reserved (precise file, 8-bit memory) 935 of the 1,279 experts in
RAM get a place, and a short request goes from 483 / 57.8 to 1,389 / 70.2 tokens/s, about the speed of a 32K context;
at 32K reserved only 98 of 388 do, and short requests gain about 6% in prompt reading
([measurement](docs/measurements/2026-12-20_elastic-experts/results.md)). The idea comes from
[Strata](docs/measurements/2026-12-20_strata/results.md#5-what-strata-does-differently-sources-at-1503ce9), which
lends the free part of its KV to the experts. `INKWELL_NO_ELASTIC=1` turns it off.

`INKWELL_NO_EXPERT_LRU=1` keeps the experts where the profile put them at load. While reading a prompt it needs almost all of them, many times, so Inkwell copies the experts in
RAM of each layer to VRAM once per block, with one bulk transfer (DMA) on a second queue of the card, while the card
computes the previous layer. Two VRAM buffers of 128 MB take turns: one is read while the other fills. The idea comes
from llama.cpp, which copies weights kept in RAM to the card before processing a batch of 32 tokens or more
(`ggml-cuda.cu`, [`offload_op`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)).
The link is not faster (14.1 GB/s for the copy against 13.0 for direct reads, measurement I): the gain comes from
reading each byte once per block instead of many times. The price is the two buffers, which push about 0.2 GiB more
experts to RAM, so generation can be a few percent slower.

What it gives, precise mode with 8-bit memory, prompt / generation in tokens/s:

| test | experts in RAM | 0.8 (code of 0.7.4) | 0.8.1 |
|---|---|---|---|
| 32K tokens of source code | 2.09 GiB | 1,268 / 59.8 | 1,317 / 59.9 |
| 128K tokens of source code | 3.69 GiB | 724 / 42.6 | 914 / 42.4 |
| *I promessi sposi*, 99,206 tokens, one request, 128K context | | 845 / 49.7 with the copy, 414 / 50.2 without | 1,046 / 50.7 with the copy |

Sources: 0.8 [precise file](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-file-32k-tokens-of-source-code), [precise mode](docs/measurements/2026-12-12_v0.7.4-release/results.md#precise-mode-at-32k-and-128k)
and [public book](docs/measurements/2026-12-12_v0.7.4-release/results.md#public-book) (with and without the copy, `INKWELL_NO_STAGE_EXPERTS=1`, mean of two runs; the
RAM column counts the token-embedding table too, 0.24 GiB); 0.8.1 [data](docs/measurements/2026-12-21_v0.8.1-readme/results.md) (the same tests, median of 3, the book mean of 2).
The copy doubles prompt reading and does not change generation; in 0.8.1 the elastic places add 4% at 32K and 24-26%
at 128K, where the prompt starts in a KV that is still empty. What each step gave, version by version, is in
[the history, chapters 8](docs/history.md#8-v07-the-experts-that-work-most-stay-on-the-card) and
[11](docs/history.md#11-v074-the-experts-move-while-the-model-writes) and in the [changelog](CHANGELOG.md).

## How it works

```mermaid
flowchart TB
    subgraph host [CPU]
      T[tokenizer<br/>byte-level BPE] --> S[server / chat]
      S --> W[worker thread<br/>one engine at a time]
      D[(disk KV cache)] <--> W
    end
    subgraph gpu [GPU, one CUDA stream]
      W -->|prompt| PF[batched prefill<br/>chunks of 512-2,048 tokens]
      W -->|each token| G[CUDA graph:<br/>the whole forward pass]
      PF --> KV[(KV cache<br/>f16 / q8 / q4 / mixed)]
      G --> KV
      G --> SMP[sampling on GPU]
      SMP -->|next token stays on GPU| G
    end
    RAM[(pinned RAM:<br/>embeddings, offloaded experts)] -. PCIe .-> G
```

Design choices (each one is in the source files named):

| part | Inkwell |
|---|---|
| scope | one model family (Inkling-2-Mini), one GPU generation (compute capability 12.0) |
| graph | the whole token is one CUDA graph; token and position live in device memory, so decoding does not wait for the CPU (`src/gpu.rs`) |
| kernels | compiled at startup with NVRTC: no CUDA Toolkit needed (`src/*.cu`) |
| MoE decode | int8 dp4a dot products with the expert rows staged through shared memory, router + top-k fused |
| prefill | tiled matrix products on the int8 tensor cores with on-the-fly dequantization, experts grouped so each is read once per chunk, tensor-core attention (`src/prefill.rs`) |
| loops, attention residuals, relative bias, convolutions | fused kernels (depth mix + RMS norm, convolution + clip + KV store, SITU inside the down projection, ...) |
| KV cache | f16, q8, q4 and mixed 8/4-bit, only where it grows (the 8 global visits) |
| long prompts | prefix reuse in memory and on disk, with checkpoints at message boundaries (`src/kvdisk.rs`) |
| weights larger than VRAM | experts in pinned RAM read by the GPU over PCIe |

The card reads its memory at 423-429 GB/s ([measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md)).
Where the time of one token goes, kernel by kernel, is in
[the history, chapter 7](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work).

### Things that were tried and left off

- **Speculative decoding.** The code (exact acceptance at any temperature, recurrent-state rollback) is in
  `src/spec.rs` and is disabled. Its measurements were not kept, so none are reported here.
- **int8 activations for the dense projections.** Off by default (`INKWELL_Q8_DENSE`).
- What was tried for v0.6 and dropped, with the measured numbers, is in
  [the history, chapter 7](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work).

## Benchmarks

The method and the meaning of every column are in **[docs/benchmark.md](docs/benchmark.md)**, with a chart of the speed
version by version; the raw data are in [docs/measurements/2026-12-12_v0.7.4-release](docs/measurements/2026-12-12_v0.7.4-release/results.md)
(the code of 0.7.4, the same CUDA kernels as 0.8) and [docs/measurements/2026-12-13_v0.8-cuda](docs/measurements/2026-12-13_v0.8-cuda/results.md)
(0.8; those of v0.7.0, for the measurements not
repeated, in [docs/measurements/2026-12-09_v0.7-release](docs/measurements/2026-12-09_v0.7-release/suite/results.md)),
and [how to repeat every measurement](docs/benchmark.md#reproducing) lists the files, their checksums and the commands. The
essentials, on an RTX 5060 Ti 16 GB with mixed memory and 32K tokens of context:

| mode | weights | VRAM | prompt | generation | same top-1 token | ΔNLL |
|---|---|---|---|---|---|---|
| precise | official NVFP4 | 15.4 GiB (1.97 GiB in system memory: experts and the token-embedding table) | 1,327 tokens/s | 62.3 tokens/s | 97.20% | +0.0012 |
| fast | UD-IQ3_XXS | 14.5 GiB | 1,891 tokens/s | 70.3 tokens/s | 95.92% | +0.0062 |
| ultra-fast | UD-IQ2_XXS | 11.1 GiB | 1,580 tokens/s | 72.5 tokens/s | 92.26% | +0.0261 |

- Speeds and VRAM ([data](docs/measurements/2026-12-12_v0.7.4-release/results.md)): precise, 0.8.1, median of 3 runs ([data](docs/measurements/2026-12-21_v0.8.1-readme/results.md#matrix)); fast, one run (the same code as 0.7.0, which measured
  1,890 / 70.3 as the median of 3); ultra-fast, measured with v0.7.0
  ([measurement 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)), where 0.8 runs the same code.
- Quality: one run per row against UD-Q8_K_XL with 16-bit memory ([quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)). Three runs of the precise
  mode with 8-bit memory gave ΔNLL between +0.0008 and +0.0016: differences smaller than about 0.001 are noise.
- Since v0.6 the prompt chunk (512, 1,024 or 2,048 tokens) is the largest that fits in the free VRAM at startup;
  `INKWELL_PT` forces it. A larger chunk takes more VRAM, which is why the VRAM column is close to 16 GiB.

Against llama.cpp, see [Measured against llama.cpp](#measured-against-llamacpp). Which llama.cpp techniques were
tried, adopted or set aside is in [What we tried from llama.cpp](docs/history.md#what-we-tried-from-llamacpp) (in the history).

## Validation

- `src/model.rs` is a plain f32 CPU implementation of the model, written for readability. `gpu-check` and `pcheck`
  compare the GPU with it step by step: on a 25-token prompt the median KL divergence is 0.0012 per token when
  generating one token at a time and 0.014 at the end of a batched prompt read; the greedy token differs at 2 of 41
  positions, both near-ties (measured with v0.6.0, [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7.x).
- Every dequantizer is checked bit for bit against `gguf-py` (`tools/check_dequant.py`).
- Long-context recall: needle in a haystack in the llama.cpp sources, depths 10%, 50% and 90%, fast mode
  ([quality](docs/measurements/2026-12-12_v0.7.4-release/results.md#quality)): 20 of 21. Every test from 64K to 256K tokens found the needle; at 32K the test with
  4-bit memory and the needle at 10% gave an answer without the number. Repeated 5 times each, the 32K tests found it
  28 times of 30: every miss used up the 600-token answer limit while still reasoning. llama.cpp b13171 found 19 of 21
  in the same tests: it missed the 32K test with 8-bit memory and the needle at 10%, and the 256K test with 4-bit
  memory and the needle at 90%, both for the same reason.

## Limitations

- Kernels target compute capability 12.0 only; other GPUs need at least a different NVRTC target and retuning.
- One request at a time (requests queue).
- One user: Inkwell is made for one person on their own machine. Sessions keep that person's projects apart; they
  do not isolate different people from each other.
- Text only: no images.
- Every measurement in this README was taken on Windows 11, except those of the macOS section, taken on an M5 Pro
  (and, as a minimum reference, on an M1 Pro with v0.7.1).
  Linux binaries are published, but no measurement was taken on Linux.
- On a Mac: the precise mode was not tested; 0.8 was measured on an M5 Pro only; llama.cpp was compared there with the fast and ultra-fast
  models up to 32K tokens; the binary is not signed by Apple.
- The ultra-fast mode is meant for 12 GB cards but has not been tested on one.
- Qwen4 and Mistral 5 Nano: no console telemetry, no named sessions, no `inkwell chat`; the Nano runs on CUDA only;
  Qwen4 `UD-IQ3_XXS` on CUDA was not measured.

## Acknowledgements

- Inkling-2-Mini by [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/).
- GGUF quantizations by [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini).
- The architecture was ported from Unsloth's llama.cpp implementation (`src/models/inkling2*.cpp`); the
  quantization lookup tables in `src/tables.rs` come from ggml (MIT license, the ggml authors).

## License

MIT, see [LICENSE](LICENSE). The model weights are not part of this repository and keep their own licenses.
