# Inkwell

**Read a whole book or a whole codebase with a local model, on a 16 GB graphics card, and get answers as close as
possible to the full model.**

*[Leggi in italiano](README.it.md)*

**New to how an inference engine works?** [The history of Inkwell's strategies](docs/history.md) explains each idea from first principles, with diagrams, everyday comparisons, questions and an exercise to try on your PC.

## Why Inkwell exists

Local models are good enough to work on real material: a 300-page book for a course, the sources of an
application, a long specification. The hard part is not the model, it is the memory. To answer well about a book
the model has to keep all of it in mind at once, and on a consumer card there is never enough room for both the
model and that much text. The usual way out is to shrink something: a more compressed model, a shorter window, or
chunks of the document fed one at a time. Each of these makes the model guess more, and guessing is where
hallucinations come from.

Inkwell is an inference engine built for this one job, for one model ([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
on one class of card (NVIDIA RTX 50, 16 GB). Its rule is to spend memory where it costs the least quality:

- **keep the weights in the format the model was released in** (NVFP4) when the conversation fits, so the answers
  are those of the original model;
- **compress the conversation's memory before the weights**: the latest 8,192 tokens stay at 8 bits, older ones go to
  4 bits, and only the 8 of 48 layer visits that look at the whole text keep it;
- **never read the same book twice**: the state after a long prompt is saved to disk and reloaded in about a second;
- **switch weights automatically** only when a conversation no longer fits, and tell harnesses how to keep their
  prompts reusable.

### When raw speed is not what matters

Measured bit for bit against llama.cpp on the same card and the same file (UD-IQ3_XXS, memory at 8 bits against 8,
4 against 4), Inkwell 0.6:

- **reads and writes faster**: prompts 31-34% faster at 32K tokens and 24-36% at 128K, generation 19-22% faster at
  32K and 24-40% at 128K (measured with v0.6); at 256K it writes 65% faster (llama.cpp measured on 2026-12-04);
- **keeps 256K and even 384K tokens on the card**, where llama.cpp with 8-bit memory no longer fits (3.8 tokens/s)
  and with 4-bit memory refuses 384K;
- **is back in half the time after a restart, by itself**: 8-9 s for a 128K-token conversation, against 16 s for
  llama.cpp with a slot saved by hand before the shutdown and 140 s without it;
- **finds a fact hidden in the text as reliably**: 21 of 21 needle tests for both engines, from 32K to 256K.

Up to v0.5 **llama.cpp read new prompts faster** up to 128K tokens (about 26% at 32K). Since v0.6 Inkwell reads them
faster at every length measured: 1,861 against 1,389 tokens/s at 32K with 8-bit memory, 1,461 against 1,075 at 128K
with 4-bit memory. How, and what did not work, is in [the history](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work).

Someone working on a large codebase does not spend the day counting tokens per second: they wait for the model to
read the project again, and they need to trust what it answers. Three concrete cases follow; the numbers come only
from the measurements in [docs/benchmark.md](docs/benchmark.md), and when a number is computed from those
measurements it says so. To measure your own machine the same way, run `bench/bench.ps1` (Windows) or
`bench/bench.sh` ([how](docs/benchmark.md#reproducing)).

![A day on a large codebase and the memory at 256K tokens](docs/session.png)

**1. Resuming a Claude Code session on a large codebase.** During the day Claude Code reads files and runs commands,
and the conversation grows to 128K tokens. Then you go to lunch and turn the PC off, or restart the server, or the
next morning you pick up with `claude --resume`. Claude Code sends the whole conversation again. Measured with a
128K-token conversation, server start included:

- Inkwell finds it in the disk cache and answers in **9.3 s** with 8-bit memory, **8.2 s** with 4-bit memory,
  without anyone doing anything;
- llama.cpp reads it again from the start: **140 s every time**. It gets down to 16 s only if someone saves the slot
  by hand (`/slots/0?action=save`, 6.4 s at 8 bits) before every shutdown and restores it after the start. Neither
  Claude Code nor pi does that, and a crash or an unplanned restart skips it anyway.

Over a typical day it adds up like this (computed from the speeds measured at 128K tokens, assuming the conversation
reaches 128K tokens, the model writes 24,000 tokens in all and the session is resumed 3 times; the calculation is in
[docs/benchmark.md](docs/benchmark.md#what-these-numbers-mean-in-a-working-day)):

| waiting in one day | Inkwell, 8-bit memory | llama.cpp, 8-bit memory | Inkwell, 4-bit memory | llama.cpp, 4-bit memory |
|---|---|---|---|---|
| reading the code once | 2.4 min | 2.1 min | 2.3 min | 2.1 min |
| writing the answers | 8.9 min | 9.6 min | 7.7 min | 9.8 min |
| 3 resumes after a restart | 28 s | 7.0 min (68 s with the slot saved by hand) | 25 s | 7.0 min (60 s with the slot saved by hand) |
| **total** | **11.7 min** | **18.6 min** (12.8 with the slot by hand) | **10.4 min** | **18.9 min** (12.9 with the slot by hand) |

Inkwell is ahead even when the slot is saved by hand every time: it writes faster at 128K and its resumes cost
nothing. llama.cpp's faster reading saves it 10-20 seconds a day.

**2. The same codebase with 256K tokens in memory: quality and speed.** The conversation's memory (the KV) can be
kept at 8 or 4 bits, and the 4-bit version costs quality: ΔNLL +0.0017 against +0.0004 for 8 bits. ΔNLL measures how
much less sure the model becomes of the right word. On its own +0.0017 is small, invisible in a single answer; it
matters because it adds to the error of the weights and builds up over long answers. For scale: 4-bit memory costs
about a third of what going from 4-bit to 3-bit weights costs (+0.0046). In code the difference weighs more than in
a chat, because a wrong token can be a function name or an argument. (These costs were measured on the previous
corpus; see the [notes on v0.5](CHANGELOG.md).)

At 256K tokens, bit for bit:

- **4-bit memory**: fits for both; Inkwell writes at 42.7 tokens/s, llama.cpp at 30.7 (39% faster for Inkwell);
- **8-bit memory**: in 16 GB llama.cpp no longer fits, writing drops to 3.8 tokens/s and reading 256K tokens again
  takes 73 minutes (computed from the measured 60 tokens/s). Inkwell moves 2 GB of experts to RAM and keeps
  working: 26.4 tokens/s writing, 202 reading.

Inkwell also has a third format that llama.cpp does not, the **mixed memory**: the latest 8,192 tokens at 8 bits,
older ones at 4 bits. It costs ΔNLL +0.0005, close to 8 bits, takes about 0.1 GB more than 4 bits and stays on the
card: at 256K tokens it writes at 38.8 tokens/s and reads at 785.

**3. A project beyond 300K tokens.** With every layer on the GPU, llama.cpp with 4-bit memory starts at 327K tokens
and refuses 393K; with 8-bit memory it starts at 256K and 327K only by spilling into system memory, at 5.9
tokens/s. Inkwell with 4-bit memory starts at 327K and 393K, moving 0.24 and 0.97 GB of experts to RAM, and writes
at 65.7 and 53.2 tokens/s with a short prompt; with 8-bit memory it starts too, with 2.8 and 3.8 GB in RAM (35.9 and
30.2 tokens/s).

**When speed really matters.** A short conversation, a single question about a text you will not read again, a
prompt that is new every time: up to v0.5 llama.cpp read the prompt faster there; since v0.6 Inkwell does (1,861
against 1,389 tokens/s at 32K with 8-bit memory). On the
precise weights (official NVFP4), which Inkwell uses by itself while the conversation fits in 64K tokens, Inkwell is
the faster one: 43.1 tokens/s with 32K tokens in memory (mixed memory) against llama.cpp's 31.7 (8-bit memory,
measured on 2026-12-02).

### What that buys, on the same card and the same file as llama.cpp

![Inkwell and llama.cpp with a long context](docs/longctx.png)

Same file (UD-IQ3_XXS), same card, llama.cpp b12858 (llama-server). Inkwell's speeds were measured on 2026-12-05
with v0.6, with nothing else on the GPU, and so were llama.cpp's at 32K and 128K; llama.cpp at 256K and the rows
below the speeds were measured on 2026-12-04 (with Inkwell 0.5 for the restart and needle rows). Each row
compares the two engines with the memory at the same number of bits (the same format: groups of 32 values with a
16-bit scale, so the same quality). Prompt / generation in tokens/s.

| one RTX 5060 Ti 16 GB, same IQ3_XXS file | Inkwell | llama.cpp |
|---|---|---|
| **8-bit memory** (ΔNLL +0.0004), 32K tokens | 1,861 / 68.5 | 1,389 / 57.6 |
| 8-bit memory, 128K tokens | 1,321 / 52.7 | 1,068 / 42.6 |
| 8-bit memory, 256K tokens | 412 / 30.1 (2 GB of experts in RAM) | 60 / 3.8: does not fit on the card (\*) |
| **4-bit memory** (ΔNLL +0.0017), 32K tokens | 1,869 / 71.5 | 1,428 / 58.4 |
| 4-bit memory, 128K tokens | 1,461 / 60.3 | 1,075 / 43.0 |
| 4-bit memory, 256K tokens | 929 / 50.7 | 693 / 30.7 (\*\*) |
| mixed memory (Inkwell only; ΔNLL +0.0005), 32K / 128K / 256K | 1,864 / 70.8, 1,458 / 59.0, 928 / 49.0 | does not have this format |
| a 128K-token conversation after a restart, server start included | 9.3 s at 8 bits, 8.2 s at 4 bits, automatic | 16.1 s and 16.5 s with the slot saved and restored by hand; 140 s otherwise |
| needle in a haystack, 32K to 256K, depths 10/50/90% | 21 of 21 | 21 of 21 |
| largest context with every layer on the GPU | 393K tokens at 4 and 8 bits (some experts in RAM) | 327K at 4 bits (393K refused); at 8 bits it spills into system memory (5.9 tokens/s) |
| **precise weights** (official NVFP4), 32K tokens: generation | 43.1 (mixed memory) | 31.7 (8-bit memory, 2026-12-02) |

llama.cpp's speeds come from llama-server's own log during the needle tests, because that is the program people run
and its numbers were the stable ones; `llama-bench` gave 807 tokens/s at 128K with 8-bit memory, well below the
server's 1,051. (\*) llama.cpp with 8-bit memory at 256K was measured with `llama-bench` on 2026-12-02: reading takes
over an hour per run, so it was not measured again. (\*\*) First request; llama-server slows down on the following
requests with 256K tokens (365, then 201 tokens/s reading). The full comparison is in
[docs/benchmark.md](docs/benchmark.md#long-context-inkwell-and-llamacpp).

> Inkwell is an independent project. It is not affiliated with or endorsed by Thinking Machines (who built Inkling)
> or Unsloth (who publish the GGUF quantizations it runs). It was built for and measured on one machine:
> AMD Ryzen 5 3600, 48 GB RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120), Windows 11.

## At a glance

- resumes a long conversation in seconds even after a restart, by itself and with any client (9.3 s for 128K tokens
  with 8-bit memory, server start included, against llama.cpp's 140 s, or 16 s with a slot saved by hand);
- reads and writes faster than llama.cpp, bit for bit: prompts 31-36% faster and generation 19-40% faster at 32K and
  128K tokens (v0.6), generation 65% faster at 256K (llama.cpp measured on 2026-12-04);
- keeps **256K tokens on the card** with 4-bit or mixed memory and starts with **393K**, where llama.cpp with 8-bit
  memory no longer fits at 256K and with 4-bit memory refuses 393K;
- found the hidden fact in 21 of 21 needle-in-a-haystack tests, from 32K to 256K tokens (as did llama.cpp);
- has a precise mode within **0.001 nats per token** of the 8-bit reference, and is faster than llama.cpp on that
  file (43 against 32 tokens/s with 32K tokens in memory);
- has an ultra-fast mode for **12 GB cards** (under 10 GB of VRAM with 32K tokens of context);
- speaks the **OpenAI, Ollama and Anthropic** APIs, so it works with chat apps, coding agents and Claude Code.

## Contents

- [Recommended setup](#recommended-setup) (start here if you are not a developer)
- [Installation](#installation)
- [Troubleshooting](#troubleshooting)
- [Connecting apps](#connecting-apps): web chat, OpenAI and Ollama clients, Claude Code, pi, Unsloth Studio
- [Models](#models)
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
16 GB) with an up-to-date driver, 12 GB of free disk (about 65 GB while you build the precise model), and a
browser.

| setting | recommended | why |
|---|---|---|
| program | the latest [release](https://github.com/fullo/inkwell/releases) | nothing to compile |
| fast model | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11.7 GB) | fits entirely in the card, up to 256K tokens of context |
| on a 12 GB card | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8.5 GB) instead | it takes the place of the fast model by itself |
| precise model | `Inkling-2-Mini-official-NVFP4.gguf` (15.6 GB, [built once](#the-precise-gguf-from-the-official-weights)) | fewer mistakes; optional, skip it to start sooner |
| mode | automatic | precise for normal conversations, fast when a conversation gets very long |
| memory compression (`--kv`) | `mix` | almost no quality cost, and it leaves room for longer conversations |
| reasoning effort | `medium` (use `low` for coding agents) | a good balance between speed and care |
| address | `http://127.0.0.1:8085` | only your PC can reach it; Ollama, if you have it, keeps its own port |

**Steps:**

1. Follow [Installation](#installation), steps 1-3 (program, NVRTC, models). Step 4 (the precise model) can wait.
2. Close games, video players and browser tabs with videos: they take graphics memory that Inkwell needs.
3. Open PowerShell in the Inkwell folder and run `.\inkwell.exe serve`. Wait for `inkwell listening on ...`
   (about a minute).
4. Open `http://127.0.0.1:8085` in your browser and start chatting.

To stop it, press `Ctrl+C` in the PowerShell window.

## Installation

The steps below are for Windows; Linux differs only in step 2. On the machine Inkwell was built on: Windows 11,
RTX 5060 Ti 16 GB (driver 621.24), 48 GB of RAM.

**Requirements**

- An NVIDIA GPU with compute capability 12.0 (RTX 50-series, Blackwell) and a driver with CUDA 13 support
  (R580 or newer).
- A 64-bit x86 CPU with AVX2.
- NVRTC 13, NVIDIA's runtime compiler (step 2). The CUDA Toolkit is **not** needed.
- Disk: 11.7 GB for the fast mode. The precise mode adds 15.6 GB, plus about 37 GB while you build it (the official
  weights, 19.5 GB, and UD-Q4_K_XL as a template, 17.6 GB), which you can delete afterwards.

**1. Get the program.** Download the archive for your system from
[Releases](https://github.com/fullo/inkwell/releases) and unpack it: `inkwell-<version>-x86_64-pc-windows-msvc.zip`
for Windows, `inkwell-<version>-x86_64-unknown-linux-gnu.tar.gz` for Linux (glibc 2.35 or newer, also under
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

On WSL keep the models on the Linux file system: reading them from `/mnt/c` or `/mnt/f` takes minutes.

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
precise weights first (about a minute) and prints `inkwell listening on ...` when ready. `--mode fast` or
`--mode precise` (or `--mode ultra_fast`) fixes the mode; [Modes](#modes-precise-fast-and-ultra-fast) explains
the automatic choice.

**6. Check that it works.** Open `http://127.0.0.1:8085` in a browser, or run this in a second PowerShell window:

```powershell
$body = @{ model = "inkling-2-mini"; max_tokens = 300; reasoning_effort = "low"; messages = @(@{ role = "user"; content = "Say hello in three words." }) } | ConvertTo-Json -Depth 4
(Invoke-RestMethod -Uri http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message
```

The answer comes back in `content`, the reasoning in `reasoning_content`. Then [connect your apps](#connecting-apps).

## Troubleshooting

- **Slow generation in precise mode.** The precise weights do not fit in 16 GB: at startup Inkwell prints
  `weights in RAM (PCIe): N expert tensors, X GiB (free VRAM ...)`. The more VRAM other programs hold, the more
  experts go to RAM and the slower it gets. Browsers, games and video players hold VRAM; close them, or use
  `--mode fast`.
- **It slows down after a while.** Inkwell sizes itself on the VRAM that is free when it starts and leaves almost
  none. A program that asks for VRAM later forces Windows to move memory around, and speed can drop several times.
  Close that program and restart the server.
- **`the model does not fit even with every expert in RAM: lower --ctx`.** Lower `--ctx` / `--ctx-precise`, or
  use a more compressed `--kv` (`q4`).
- **NVRTC not found.** The startup stops with an NVRTC error before `kernels compiled in ...`. Set
  `INKWELL_CUDA_LIB_DIR` to the folder that holds `nvrtc64_130_0.dll` ([step 2](#installation)).
- **`inkwell.json` ignored.** The file is read from the current folder, and a path with single `\` is invalid
  JSON: Inkwell then uses the defaults without a warning. Write paths with `/` or with doubled `\`.

## Connecting apps

Inkwell needs no API key: when an app asks for one, any value works.

| app | how to connect |
|---|---|
| your browser | `http://127.0.0.1:8085`: chat with streaming, reasoning in a collapsible box, speed statistics |
| OpenAI-compatible apps (Open WebUI, Continue, the `openai` SDK, ...) | base URL `http://127.0.0.1:8085/v1`, model `inkling-2-mini` |
| Ollama-compatible apps | host `http://127.0.0.1:8085` |
| Claude Code | Anthropic API, see below |
| pi | see below |
| Unsloth Studio | see below |

**Claude Code** uses the Anthropic Messages API, which Inkwell also exposes (`POST /v1/messages` with streaming,
thinking and tool use, plus `/v1/messages/count_tokens`). Tested with the real Claude Code: a task that ran Glob,
then Read, then answered correctly. In PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8085"
$env:ANTHROPIC_AUTH_TOKEN = "inkwell"   # any value
$env:ANTHROPIC_API_KEY = ""
claude
```

Model names starting with `claude-` go to the automatic mode (as `inkling-2-mini`). The first turn takes about
45-70 s to read Claude Code's system prompt and tool definitions (about 20K tokens); later turns reuse the cache.
Text only: images and documents in the messages are ignored.

**[pi](https://github.com/badlogic/pi-mono)**: add to `~/.pi/agent/models.json`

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

## Models

Inkwell runs the Unsloth GGUFs of Inkling-2-Mini from
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), in both of Unsloth's layouts
(`inkling2` and `inkling2_loop`).

Inkling-2-Mini is a 26.4B-parameter mixture-of-experts model (3.4B active, 128 experts, top-8) with an unusual
architecture: 24 layers of which layers 6-17 run three times per token (48 layer visits), no RoPE (a learned
relative-position bias instead), short causal convolutions on K, V and the block outputs, attention sinks,
"attention residuals" (each layer reads a learned mix of earlier blocks) and a low-rank controller that feeds the
previous loop pass into the next one. Inkwell implements exactly this model, and nothing else, so every kernel is
specialized for it.

| file | size | role | fits in 16 GB |
|---|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | **fast** mode | yes, with ~2 GB left for the KV cache |
| `Inkling-2-Mini-official-NVFP4.gguf` | 15.6 GB | **precise** mode: every expert in NVFP4, built from the official weights (see below) | no: 2-3 GB of experts stay in RAM |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | precise mode if the file above is missing: the same weights, but experts of layers 20-23 in Q8_0 | no: 3-5 GB of experts stay in RAM |
| `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | **ultra-fast** mode, for 12 GB cards (experts at about 2 bits) | yes, with room for 256K tokens |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.9 GB | quality reference | no |

Supported tensor types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL,
IQ4_XS, NVFP4 and Q2_0 (Unsloth's 2-bit type: 64 values in 18 bytes). MXFP4 and the 1-bit types other than IQ1_S
are not supported. Fine-tunes exported by Unsloth as
merged GGUFs with these types work. The vision projector (`mmproj`) and the DSpark draft model are not used.

### The precise GGUF from the official weights

The official checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
ships the experts of layers 0-19 in NVFP4 and those of layers 20-23 in MXFP8. Unsloth's UD-Q4_K_XL already contains
the official NVFP4 experts bit for bit (and Q8_0/BF16/F32 copies of everything else), but keeps layers 20-23 in
Q8_0: 4 GiB that do not fit next to the rest. `tools/convert_official.py` rebuilds the file with those four layers
requantized from MXFP8 to NVFP4:

- 1.9 GiB smaller;
- about twice as fast on a 16 GB card (39.5 against 19.6 tokens/s at 32K with the mixed KV);
- a small quality cost: same top-1 token as UD-Q8_K_XL 97.6% of the time instead of 98.4% (with f16 KV), and about
  the same extra loss (ΔNLL +0.0008 against +0.0009).

It needs UD-Q4_K_XL as a template for metadata and tokenizer, the official weights (the converter only reads
`model-00001-of-00001.safetensors`), and a Python with numpy, torch and `gguf`. Unsloth Studio's
(`%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe`) has all three.

```powershell
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors --local-dir models\Inkling-2-Mini-official
python tools\convert_official.py --official models\Inkling-2-Mini-official --template models\Inkling-2-Mini-UD-Q4_K_XL.gguf --out models\Inkling-2-Mini-official-NVFP4.gguf --verify
```

It takes a few minutes on a GPU. Afterwards `models\Inkling-2-Mini-official` and UD-Q4_K_XL can be deleted:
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

## Modes: precise, fast and ultra-fast

Only one set of weights fits in VRAM at a time. With the model name `inkling-2-mini` the server chooses:

```mermaid
flowchart LR
    R[request] --> F{prompt + max_tokens<br/>fits ctx-precise?}
    F -- yes --> P[precise: official NVFP4<br/>experts in NVFP4, part in RAM<br/>KV compressed first]
    F -- no --> V{fast weights fit<br/>in free VRAM?}
    V -- yes --> Q[fast: UD-IQ3_XXS<br/>all in VRAM<br/>up to ~300K tokens]
    V -- no --> U[ultra-fast: UD-IQ2_XXS<br/>8.5 GB, for 12 GB cards]
    C[conversation already<br/>running on fast weights] -.stays.-> Q
```

- The KV cache is compressed before the weights lose precision: the precise mode always uses the compressed KV
  (`--kv`), and only a conversation that does not fit its context (65,536 tokens by default) moves to the fast
  weights.
- A conversation that continues on the fast weights stays there.
- Switching weights frees the VRAM and loads the other file in 15-30 s.
- The model names `inkling-2-mini-fast`, `inkling-2-mini-precise` and `inkling-2-mini-ultra-fast` force a mode.
- **Ultra-fast** runs UD-IQ2_XXS (8.5 GB; experts at about 2 bits). At startup Inkwell checks the free VRAM: if
  the fast weights plus buffers and 32K tokens of KV do not fit, the ultra-fast weights take their place, with the
  largest context that fits (at most 256K; `--ctx-ultra-fast` sets it). On a 16 GB card it is as fast as the fast
  mode (58 tokens/s at 32K) with 3.5 GB less VRAM, but it makes more mistakes (one prediction in 15 differs from the
  8-bit model, against one in 30 for the fast mode), so it is only used when asked for or when nothing else fits.

## Long context: KV cache compression and the disk cache

The KV cache grows only in the 8 global-attention visits per token (layers 5 and 23, and 11 and 17 in each of the
three loop passes); the other 40 visits use a 1024-token sliding window and take a fixed ~250 MB.

| `--kv` | bytes per token | cost in quality (48K tokens, vs f16) |
|---|---|---|
| `f16` | 32 KB | reference |
| `q8` | 17 KB | ΔNLL +0.0004 |
| `mix[:N]` | 9 KB + a fixed ring | ΔNLL +0.0005: the latest N tokens (default 8192) in 8 bit, older ones in 4 bit |
| `q4` | 9 KB | ΔNLL +0.0017 |

Both quantized formats use 32-value groups with an f16 scale. The token-embedding table (one row read per token)
lives in pinned host memory, and when weights + KV + buffers exceed the VRAM, the experts of the layers visited once
per token move to pinned host memory and are read over PCIe (`INKWELL_HOST_GB` forces the amount).

**Disk KV cache.** After every long prompt the server saves its state: the KV rows of the global-attention layers
(shared) and checkpoints at message boundaries (the sliding-window rings, the 8-bit ring of the mixed KV and the
convolution states). A later prompt that starts the same way reloads the longest saved prefix instead of
prefilling it again: 27,600 tokens in 0.27 s instead of 68 s.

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

## Teaching console

Open `http://127.0.0.1:8085/console` (or the **Console** link at the top of the chat) to watch how the engine works
while it answers. It is meant for learning how a mixture-of-experts model runs, not only for monitoring.

![The teaching console: the path of a token, the expert routing map, memory and GPU](docs/console.png)

- **The path of a token.** Each token goes through 48 visits: layers 0-5, layers 6-17 three times (the loop), then
  18-23. Visits with global attention and visits whose experts live in RAM are marked; in token-by-token mode each
  visit lists the 8 experts it chose.
- **Routing map.** One row per visit, one column per expert (128): how often the router chose each expert, for the
  last request or since the last reset, separately for prefill and generation. Each layer has its favourite experts,
  which is why keeping only some of them in VRAM works.
- **Token by token.** Generation is slowed down on purpose (a pause of 0-2 s you choose) so that a person can follow
  it. Click a token to see the experts of every visit and the five next tokens the model was choosing between, with
  their probabilities.
- **Prefill and generation**, with token/s and an estimate of the memory bandwidth used, against the ~420 GB/s
  measured on this card.
- **Memory**: VRAM split into weights, KV cache and other programs; experts in RAM and the PCIe traffic they cause.
- **GPU**: load, power, temperature, clocks and PCIe, read from the driver (NVML, loaded at run time).

**Cost.** The routing kernels are recorded into the CUDA graphs only while a console polls the server (in the last
5 s); the graphs are recorded again between requests, so the routing shows from the request after you open the
page. The five alternatives of each token are computed only in token-by-token mode. After 30 s without mouse or
keyboard input the page goes to standby and stops polling (a Resume button brings it back), so a console left open
costs nothing. With the console closed nothing changes, and the token-by-token pause does not apply either.
Measured on v0.4.1 (fast mode, median of 3 runs, generation in token/s): closed 55.8, cumulative 55.5 (-0.5 %),
token by token with no pause 55.9 on a 1,128-token prompt and 41.3 → 40.9 (-1.1 %) on an 18k-token prompt. All
within run-to-run noise (two closed runs differ by up to 6 %). Prompt reading unchanged.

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
| `--host`, `--port` | `127.0.0.1`, `8085` | listening address |
| `--model` | auto-discovered IQ3_XXS | weights of the fast mode |
| `--model-precise` | auto-discovered official NVFP4, else Q4_K_XL | weights of the precise mode (if missing: fast only) |
| `--model-ultra-fast` | auto-discovered IQ2_XXS | weights of the ultra-fast mode (used when the fast ones do not fit) |
| `--mode` | `auto` | `auto`, `fast`, `precise` or `ultra_fast` |
| `--ctx` | `204800` | context of the fast mode, in tokens |
| `--ctx-precise` | `65536` | context of the precise mode |
| `--ctx-ultra-fast` | what fits, at most 262144 | context of the ultra-fast mode |
| `--kv` | `mix` | KV cache storage: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | default reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `max` or 0-0.99 |
| `--max-tokens` | `32768` | answer length of a request that sets no `max_tokens` (before: the whole context) |
| `--loop-guard` | `30:20` | stops the generation when a run of 30 tokens has come back 20 times in the thinking, or 40 times in the answer (`off` disables it); per request: `inkwell_loop_guard` |
| `--kv-cache-dir` | `kvcache` | directory of the disk KV cache |
| `--kv-cache-gb` | `40` | disk space of the cache (least recently used files go first); `0` disables it |
| `--kv-cache-min` | `8192` | prompts shorter than this are not saved |
| `--profile` | `inkwell-profile.json` | measured profile served to harnesses (see [For harness authors](#for-harness-authors)) |

Options of `chat` and `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1.0;
0 is greedy), `--top-p` (1.0), `--seed`, `--effort` (0.9), `--think` (show the reasoning), `--system TEXT`
(chat), `--prompt TEXT` and `--n` (maximum new tokens, gen).

Development commands (positional arguments, see `src/main.rs`): `ppl` (teacher-forced perplexity on a corpus,
with top-1 agreement against a saved reference), `niah` (needle-in-a-haystack), `matrix` (speed and memory of one
configuration), `bench`, `profile`, `pprof` (per-kernel times of a 512-token prompt chunk), `vbench`, `specbench`, `gpu-check` and `pcheck` (GPU against the CPU
reference), `ref` (CPU reference), `inspect`, `dequant`.

### HTTP endpoints

| endpoint | notes |
|---|---|
| `GET /` | web GUI |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tools, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatic), `inkling-2-mini-fast`, `inkling-2-mini-precise`, `inkling-2-mini-ultra-fast` |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic Messages (for Claude Code): SSE streaming, `thinking`, `tool_use` / `tool_result`; text only |
| `POST /api/chat`, `POST /api/generate` | Ollama: NDJSON streaming, `think`, `tools`, `options.temperature / top_p / seed / num_predict / stop` |
| `GET /api/tags`, `/api/show`, `/api/ps`, `/api/version` | Ollama metadata |
| `GET /v1/inkwell/profile` | measured profile and live state for harnesses |
| `GET /console` | the [teaching console](#teaching-console) |
| `GET /v1/inkwell/telemetry?since=N` | everything the console draws, as JSON; tokens newer than `N` only |
| `POST /v1/inkwell/console` | `{"mode": "cumulative" \| "token", "delay_ms": 400, "reset": true}` |

### Environment variables

| variable | meaning |
|---|---|
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_MODEL_ULTRA_FAST`, `INKWELL_CORPUS` | default paths (see [where Inkwell looks for the weights](#where-inkwell-looks-for-the-weights)) |
| `INKWELL_KV` | KV storage when no `--kv` is given: `f16`, `q8`, `q4`, `mix[:N]` |
| `INKWELL_HOST_GB` | force this many GB of expert weights into host memory |
| `INKWELL_EMBED_GPU` | keep the embedding table in VRAM |
| `INKWELL_CUDA_LIB_DIR` | directory of `nvrtc64_130_0.dll` (Windows) or `libnvrtc.so.13` (Linux) |
| `INKWELL_CTX` | context of the `bench` command |
| `INKWELL_SKIP=k1,k2` | skip these kernels (timing ablations: results become garbage) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disable the decode graph, the small-batch graphs, programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | small-batch GEMV off, expert-row staging off, rows per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | older code paths, kept for comparisons |
| `INKWELL_GEMM_F32`, `INKWELL_NO_SPLITK`, `INKWELL_QBN_E`, `INKWELL_QBN_D` | prompt reading: the float GEMM of v0.3 instead of the int8 tensor cores, no split-K for the small matrices, activation rows per tile (experts, dense) |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | kernel micro-benchmarks in `profile` / `vbench` |

## For harness authors

`GET /v1/inkwell/profile` returns the current mode, the context of every mode, the KV storage, the files of the disk
cache, the measured speeds and costs of every mode on this machine (from `--profile`), and these rules:

1. Put stable content first (system prompt, memory files, the book) and append new turns at the end: the prefix is
   reused from VRAM or from disk.
2. Do not edit or reorder earlier messages: that invalidates the cache from the first change on.
3. Use `inkling-2-mini` and let the server pick the weights; stay under the precise context when precision matters.
4. Follow-up turns are cheap (a 4-token turn costs ~36 ms of prefill); plan compaction from the prefill rates of the
   profile.
5. The model's sampling defaults are temperature 1.0 and top_p 1.0; `reasoning_effort: low` is a good default for
   tool use.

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
- Convert web pages from HTML to Markdown before passing them to the model: the same content takes several times
  fewer tokens, so it is read faster and leaves more room in the context.

**Checkpoints on request.** Inkwell saves a restorable state at the end of a long prompt and at some message
boundaries, but a harness knows better where the conversation will be cut. Put `"cache_control": {"type":
"ephemeral"}` on a message (OpenAI and Ollama APIs), or on a content block or tool (Anthropic API, as Claude Code
already does), and Inkwell keeps the state right after that message, in memory and on disk. The response lists the
positions that have one in `usage.inkwell_checkpoints` (`inkwell_checkpoints` in Ollama responses). At most 4 marks
per request; a mark inside a part that is already cached but has no saved state is read once more to create it (if that
means re-reading at most 8,192 tokens).
Mark the end of what you will keep when compacting: the next prompt that starts the same way resumes from there.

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

### Speed: generating text is a memory problem, not a math problem

To write one word (one token), the model has to read its weights: for Inkling-2-Mini about 2.8 GB per token, even
though only 8 of its 128 experts are used each time. The graphics card can read its memory at about 420 GB/s, so it
could never write more than about 150 tokens per second, however fast its arithmetic is. The arithmetic is cheap; the
reading is what costs. So speed comes from three things:

- **Read less.** The weights are stored in compact formats (2-4 bits per value) and expanded only inside the chip,
  right where they are used. The memory of the conversation (the KV cache) is compressed too.
- **Read once.** Several steps that a general engine runs one after another, each reading and writing memory, are
  merged into a single step (a *fused kernel*): for example mixing the earlier layers, normalizing and projecting.
- **Never wait.** The whole computation of a token is recorded once as a CUDA graph and replayed; the next token
  is picked on the card and stays there. The processor of the PC is not in the loop, so the card never idles
  waiting for it.

Reading a prompt is different: there all its tokens are processed together, so each weight read from memory serves
hundreds of tokens and the limit becomes the arithmetic. Both engines turn the compressed weights into 8-bit numbers
inside the chip and multiply them on the card's tensor cores (Inkwell since v0.4, which doubled its prompt speed;
v0.5 made it faster again, about 1.2 times at 32K and 1.5 times at 128K, and v0.6 by 1.7 times at 32K). Up to v0.5
llama.cpp, with kernels refined over years, was still faster on new prompts up to 128K tokens; since v0.6 Inkwell is
faster at every length measured (31-36% at 32K and 128K, with the memory at the same number of bits), and on the
precise file too. The disk cache hides the difference for text read more than once: a book or a long system
prompt is read once and reloaded in a fraction of a second afterwards.

In generation, where memory is the limit, Inkwell matches llama.cpp on the small files (67 tokens/s on IQ3_XXS for
both, with a short context) and is faster on the precise file, which it reads natively and fits better in the card
(49 against 33 tokens/s, 39 against 32 with 32K tokens in memory). The numbers are in
[docs/benchmark.md](docs/benchmark.md#inkwell-and-llamacpp).

### Accuracy: where the errors come from, and how Inkwell avoids them

A smaller file is faster but makes the model a little less sure of itself: every compression rounds the numbers. We
measure the loss with two numbers, always against the 8-bit file (UD-Q8_K_XL, practically the original):

- **same top-1 token**: how often the compressed model would pick the same next word as the reference;
- **ΔNLL**: how much more "surprised" the compressed model is by the real text, on average, in nats per token.
  +0.001 means about 0.1% more perplexity: invisible in a single answer, but it adds up over long texts.

Inkwell's choices, in order of importance:

1. **Use the format the model was released in.** The experts of Inkling-2-Mini are published in NVFP4, a 4-bit
   format with a scale every 16 values. Inkwell runs NVFP4 natively, so the precise mode uses those experts bit for
   bit, with no second rounding. Result: 98.4% same top-1 token and ΔNLL +0.0009 with UD-Q4_K_XL, against 96.6%
   and +0.0046 for the 3-bit file. The [converted official file](#the-precise-gguf-from-the-official-weights) also
   stores the last four layers in NVFP4 to fit the card better: 97.6% and +0.0008, at twice the speed.
2. **Compress the memory before the weights.** The memory of a conversation can be stored at 8 bits, or mixed
   8/4 bits, with almost no cost (ΔNLL +0.0004 and +0.0005 at 48K tokens), while moving the weights from 4 to 3
   bits costs about ten times more (+0.0046). So the automatic mode keeps the precise weights and compresses the
   KV first; it moves to smaller weights only when the conversation no longer fits.
3. **Keep the recent past sharp.** In the mixed KV the latest 8,192 tokens, which the model looks at the most, stay
   at 8 bits; only older ones go to 4 bits.
4. **Compress only what grows.** Of the 48 layer visits per token, 40 only look at the last 1,024 tokens and take a
   fixed 250 MB. Only 8 visits keep the whole conversation, so 256K tokens of context take about 2.3 GB instead of
   tens.
5. **Exact arithmetic where it matters.** Sums are accumulated in 32-bit floating point; the dense projections keep
   32-bit inputs (8-bit inputs were tried: same speed, more drift). Every kernel is checked against a plain CPU
   implementation of the model (KL divergence about 0.0015 per token).
6. **Same state, not a new one.** The disk cache saves the exact state after a long prompt. Reloading a book gives
   the model the same memory it had, in a fraction of a second, instead of recomputing it.

In short: where Inkwell is faster it is not because it cuts corners on the math, but because it moves fewer bytes
and never waits; and it is more accurate because it keeps the weights in the format the model was released in and spends
its compression budget where it costs the least.

## How it works

```mermaid
flowchart TB
    subgraph host [CPU]
      T[tokenizer<br/>byte-level BPE] --> S[server / chat]
      S --> W[worker thread<br/>one engine at a time]
      D[(disk KV cache)] <--> W
    end
    subgraph gpu [GPU, one CUDA stream]
      W -->|prompt| PF[batched prefill<br/>512-token chunks]
      W -->|each token| G[CUDA graph:<br/>the whole forward pass<br/>~700 kernels]
      PF --> KV[(KV cache<br/>f16 / q8 / q4 / mixed)]
      G --> KV
      G --> SMP[sampling on GPU]
      SMP -->|next token stays on GPU| G
    end
    RAM[(pinned RAM:<br/>embeddings, offloaded experts)] -. PCIe .-> G
```

Design choices, compared with a general engine such as llama.cpp (which Ollama is built on):

| | llama.cpp / Ollama | Inkwell |
|---|---|---|
| scope | hundreds of architectures, CPU/GPU backends | one model family, one GPU generation |
| graph | built per batch by a generic scheduler | the whole token is one CUDA graph; token and position live in device memory, so decoding never waits for the CPU |
| kernels | compiled ahead of time with the CUDA Toolkit | compiled at startup with NVRTC: no toolkit needed |
| MoE decode | generic quantized mat-vec | int8 dp4a dot products with the expert rows staged through shared memory, router + top-k fused |
| prefill | batched mat-mul | tiled GEMM with on-the-fly dequantization, experts grouped so each is read once per chunk, tensor-core FlashAttention-style attention |
| loops, attention residuals, relative bias, convolutions | implemented with generic ops | fused kernels (depth mix + RMS norm, convolution + clip + KV store, SITU inside the down projection, ...) |
| KV cache | f16 / q8 / q4 | f16, q8, q4 and mixed 8/4-bit, only where it grows (the 8 global visits) |
| long prompts | prefix reuse in memory | prefix reuse in memory and on disk, with checkpoints at message boundaries |
| weights larger than VRAM | layers on CPU | experts in pinned RAM read by the GPU over PCIe |

Per token, decoding reads ~2.8 GB of weights. The card reads memory at ~420 GB/s (measured), so the bound is about
150 tokens/s; most of the gap is the expert mat-vecs (5 ms against 3 ms ideal) and a long chain of small kernels.

### Things that did not pay off

- **Speculative decoding.** Verification of k drafted tokens reads the experts of all k tokens, and on a
  bandwidth-bound GPU 4 tokens cost as much as 2.5 single steps; with prompt-lookup drafts (58-71% accepted)
  decoding was not faster. The code (exact acceptance at any temperature, recurrent-state rollback) is kept in
  `src/spec.rs`, disabled.
- **int8 activations for the dense projections.** Same speed as f32 activations, more numerical drift: off by
  default (`INKWELL_Q8_DENSE`).

## Benchmarks

The full results, the method and the meaning of every column are in **[docs/benchmark.md](docs/benchmark.md)**: every
mode, every KV format, contexts from 32K to 256K tokens, quality against the 8-bit model, and a comparison with
llama.cpp on the same files. The essentials, on an RTX 5060 Ti 16 GB with the default mixed KV and 32K tokens of
context:

| mode | weights | VRAM | prompt | generation | same top-1 token | ΔNLL |
|---|---|---|---|---|---|---|
| precise | official NVFP4 | 15.2 GiB | 820 tokens/s | 46.0 tokens/s | 97.5% | +0.0011 |
| fast | IQ3_XXS | 14.3 GiB | 1,864 tokens/s | 70.8 tokens/s | 96.6% | +0.0047 |
| ultra-fast | IQ2_XXS | 11.1 GiB | 1,567 tokens/s | 72.9 tokens/s | 93.3% | +0.0207 |

"Same top-1 token" is how often the model would choose the same next token as the 8-bit reference (UD-Q8_K_XL);
ΔNLL is its extra "surprise" in nats per token (lower is better). The speeds and VRAM were measured with v0.6
(2026-12-05), the quality columns with v0.4 on the previous corpus. Since v0.6 the prompt chunk (up to 2,048 tokens)
is chosen at startup from the free VRAM, so on a 16 GB card each mode takes about 1.3 GiB more than it needs: with
512-token chunks the ultra-fast mode stays under 10 GiB, and on a 12 GB card the engine picks the smaller chunk by
itself. Against
llama.cpp on IQ3_XXS with the memory at the same number of bits, Inkwell 0.6 reads prompts 31-34% faster at 32K
tokens and 24-36% faster at 128K, and writes 19-22% faster at 32K and 24-40% faster at 128K (at 256K, against llama.cpp's numbers of 2026-12-04: 65% faster);
on the precise NVFP4 file Inkwell is faster at both. With v0.6 the fast mode (mixed memory) reads 1,864 and writes
70.8 tokens/s at 32K. What these numbers mean in a working day on a large
codebase is in [When raw speed is not what matters](#when-raw-speed-is-not-what-matters). Which llama.cpp techniques were tried, adopted or set
aside is in [What we tried from llama.cpp](docs/benchmark.md#what-we-tried-from-llamacpp).

## Validation

- `src/model.rs` is a plain f32 CPU implementation of the model, written for readability. It produces the same 32
  greedy tokens as llama.cpp on a test prompt.
- Every dequantizer is checked bit for bit against `gguf-py` (`tools/check_dequant.py`).
- `gpu-check` and `pcheck` compare the GPU with the CPU reference step by step (KL divergence ~0.0015 per token in
  decoding, ~0.0001 in prefill).
- The tokenizer gives the same ids as llama.cpp on the test prompts.
- Long-context recall: needle-in-a-haystack in code and documentation (llama.cpp's sources), depths 10%, 50% and
  90%: 9/9 with 8-bit memory at 32K, 64K and 128K tokens, 12/12 with 4-bit memory up to 256K (and the same for
  llama.cpp on the same texts).

## Limitations

- Kernels target compute capability 12.0 only; other GPUs need at least a different NVRTC target and retuning.
- One request at a time (requests queue).
- Text only: no images.
- Tested on Windows 11 and on Linux under WSL 2 (Ubuntu 24.04); not yet on a native Linux install.

## Acknowledgements

- Inkling-2-Mini by [Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/).
- GGUF quantizations by [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini).
- The architecture was ported from Unsloth's llama.cpp implementation (`src/models/inkling2*.cpp`); the
  quantization lookup tables in `src/tables.rs` come from ggml (MIT license, the ggml authors).

## License

MIT, see [LICENSE](LICENSE). The model weights are not part of this repository and keep their own licenses.
