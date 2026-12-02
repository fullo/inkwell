# Inkwell

**A from-scratch Rust + CUDA inference engine for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) GGUF models on a single consumer GPU.**

*[Leggi in italiano](README.it.md)*

> Inkwell is an independent project. It is not affiliated with or endorsed by Thinking Machines (who built Inkling)
> or Unsloth (who publish the GGUF quantizations it runs). It was built for and measured on one machine:
> AMD Ryzen 5 3600, 48 GB RAM, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, sm_120), Windows 11.

![Inkwell vs llama.cpp on the same IQ3_XXS file](docs/speed_vs_llamacpp.png)

On the same quantized file and the same card, Inkwell:

- generates as fast as llama.cpp and reads prompts about **6x faster**;
- keeps **256K tokens** of context in 16 GB;
- has a precise mode within **0.001 nats per token** of the 8-bit reference;
- speaks the **OpenAI, Ollama and Anthropic** APIs, so it works with chat apps, coding agents and Claude Code.

Full numbers in [Benchmarks](#benchmarks).

## Contents

- [Recommended setup](#recommended-setup) (start here if you are not a developer)
- [Installation](#installation)
- [Troubleshooting](#troubleshooting)
- [Connecting apps](#connecting-apps): web chat, OpenAI and Ollama clients, Claude Code, pi, Unsloth Studio
- [Models](#models)
- [Modes: fast and precise](#modes-fast-and-precise)
- [Long context: KV cache compression and the disk cache](#long-context-kv-cache-compression-and-the-disk-cache)
- [Teaching console](#teaching-console)
- [Reference](#reference): commands, options, HTTP endpoints, environment variables
- [For harness authors](#for-harness-authors)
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

With this file alone Inkwell works in fast mode only. A file already in the Hugging Face cache is found without
copying it (see [where Inkwell looks for the weights](#where-inkwell-looks-for-the-weights)).

**4. Build the precise model** (optional, recommended). Download UD-Q4_K_XL and the official weights, then convert
them as described in [The precise GGUF from the official weights](#the-precise-gguf-from-the-official-weights).

**5. Start the server** from the folder that holds `models`:

```powershell
.\inkwell.exe serve
```

It listens on `http://127.0.0.1:8085`, next to Ollama if you have it (Ollama keeps port 11434). It loads the
precise weights first (about a minute) and prints `inkwell listening on ...` when ready. `--mode fast` or
`--mode precise` fixes the mode; [Modes](#modes-fast-and-precise) explains the automatic choice.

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
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.9 GB | quality reference | no |

Supported tensor types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, NVFP4.
Smaller Unsloth quantizations (IQ1_S, IQ4_XS, MXFP4, ...) are not supported. Fine-tunes exported by Unsloth as
merged GGUFs with these types work. The vision projector (`mmproj`) and the DSpark draft model are not used.

### The precise GGUF from the official weights

The official checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))
ships the experts of layers 0-19 in NVFP4 and those of layers 20-23 in MXFP8. Unsloth's UD-Q4_K_XL already contains
the official NVFP4 experts bit for bit (and Q8_0/BF16/F32 copies of everything else), but keeps layers 20-23 in
Q8_0: 4 GiB that do not fit next to the rest. `tools/convert_official.py` rebuilds the file with those four layers
requantized from MXFP8 to NVFP4:

- 1.9 GiB smaller;
- about twice as fast on a 16 GB card (39.5 against 19.6 tokens/s at 32K with the mixed KV);
- a small quality cost: same top-1 token as UD-Q8_K_XL 97.6% of the time instead of 98.7%, ΔNLL +0.0011 instead
  of +0.0006.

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

1. the `--model` / `--model-precise` options;
2. the `INKWELL_MODEL` / `INKWELL_MODEL_PRECISE` variables;
3. an `inkwell.json` file in the folder you start Inkwell from;
4. the `models/` folder, by file name;
5. the Hugging Face caches (`HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub`).

`model` is the fast mode, `model_precise` the precise one. `inkwell.json` is JSON, so write the paths with `/` or
with doubled `\`:

```json
{
  "model": "D:/llm/Inkling-2-Mini-UD-IQ3_XXS.gguf",
  "model_precise": "D:/llm/Inkling-2-Mini-official-NVFP4.gguf",
  "corpus": "D:/llm/corpus.txt"
}
```

(`corpus` is only used by the development commands `ppl`, `niah` and `matrix`.)

## Modes: fast and precise

Only one set of weights fits in VRAM at a time. With the model name `inkling-2-mini` the server chooses:

```mermaid
flowchart LR
    R[request] --> F{prompt + max_tokens<br/>fits ctx-precise?}
    F -- yes --> P[precise: official NVFP4<br/>experts in NVFP4, part in RAM<br/>KV compressed first]
    F -- no --> Q[fast: UD-IQ3_XXS<br/>all in VRAM<br/>up to ~300K tokens]
    C[conversation already<br/>running on fast weights] -.stays.-> Q
```

- The KV cache is compressed before the weights lose precision: the precise mode always uses the compressed KV
  (`--kv`), and only a conversation that does not fit its context (65,536 tokens by default) moves to the fast
  weights.
- A conversation that continues on the fast weights stays there.
- Switching weights frees the VRAM and loads the other file in 15-30 s.
- The model names `inkling-2-mini-fast` and `inkling-2-mini-precise` force a mode.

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
page. With the console closed nothing changes. Measured with the console open: generation 56.1 → 55.7 token/s
(-0.7 %, within noise), prompt reading unchanged.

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
| `--mode` | `auto` | `auto`, `fast` or `precise` |
| `--ctx` | `204800` | context of the fast mode, in tokens |
| `--ctx-precise` | `65536` | context of the precise mode |
| `--kv` | `mix` | KV cache storage: `f16`, `q8`, `q4`, `mix[:N]` |
| `--effort` | `medium` | default reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `max` or 0-0.99 |
| `--kv-cache-dir` | `kvcache` | directory of the disk KV cache |
| `--kv-cache-gb` | `40` | disk space of the cache (least recently used files go first); `0` disables it |
| `--kv-cache-min` | `8192` | prompts shorter than this are not saved |
| `--profile` | `inkwell-profile.json` | measured profile served to harnesses (see [For harness authors](#for-harness-authors)) |

Options of `chat` and `gen`: `--model`, `--ctx` (default 32768), `--kv` (default `mix`), `--temp` (default 1.0;
0 is greedy), `--top-p` (1.0), `--seed`, `--effort` (0.9), `--think` (show the reasoning), `--system TEXT`
(chat), `--prompt TEXT` and `--n` (maximum new tokens, gen).

Development commands (positional arguments, see `src/main.rs`): `ppl` (teacher-forced perplexity on a corpus,
with top-1 agreement against a saved reference), `niah` (needle-in-a-haystack), `matrix` (speed and memory of one
configuration), `bench`, `profile`, `vbench`, `specbench`, `gpu-check` and `pcheck` (GPU against the CPU
reference), `ref` (CPU reference), `inspect`, `dequant`.

### HTTP endpoints

| endpoint | notes |
|---|---|
| `GET /` | web GUI |
| `POST /v1/chat/completions` | OpenAI Chat Completions: streaming (SSE), tools, `reasoning_effort`, `reasoning_content`, `stop`, `seed`, `stream_options.include_usage` |
| `GET /v1/models` | `inkling-2-mini` (automatic), `inkling-2-mini-fast`, `inkling-2-mini-precise` |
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
| `INKWELL_MODEL`, `INKWELL_MODEL_PRECISE`, `INKWELL_CORPUS` | default paths (see [where Inkwell looks for the weights](#where-inkwell-looks-for-the-weights)) |
| `INKWELL_KV` | KV storage when no `--kv` is given: `f16`, `q8`, `q4`, `mix[:N]` |
| `INKWELL_HOST_GB` | force this many GB of expert weights into host memory |
| `INKWELL_EMBED_GPU` | keep the embedding table in VRAM |
| `INKWELL_CUDA_LIB_DIR` | directory of `nvrtc64_130_0.dll` (Windows) or `libnvrtc.so.13` (Linux) |
| `INKWELL_CTX` | context of the `bench` command |
| `INKWELL_SKIP=k1,k2` | skip these kernels (timing ablations: results become garbage) |
| `INKWELL_NO_GRAPH`, `INKWELL_NO_PGRAPH`, `INKWELL_NO_PDL` | disable the decode graph, the small-batch graphs, programmatic dependent launch |
| `INKWELL_NO_GEMVT`, `INKWELL_NO_STAGE`, `INKWELL_RPC` | small-batch GEMV off, expert-row staging off, rows per CTA |
| `INKWELL_Q8_DENSE`, `INKWELL_ATTN_V1`, `INKWELL_ATTN_NO_TC`, `INKWELL_ATTN_B_OLD`, `INKWELL_SAMPLE_V1`, `INKWELL_V1`, `INKWELL_SEQ_PREFILL` | older code paths, kept for comparisons |
| `INKWELL_KBENCH`, `INKWELL_PPROF` | kernel micro-benchmarks in `profile` / `vbench` |

## For harness authors

`GET /v1/inkwell/profile` returns the current mode, the contexts of both modes, the KV storage, the files of the disk
cache, the measured speeds and costs of every mode on this machine (from `--profile`), and these rules:

1. Put stable content first (system prompt, memory files, the book) and append new turns at the end: the prefix is
   reused from VRAM or from disk.
2. Do not edit or reorder earlier messages: that invalidates the cache from the first change on.
3. Use `inkling-2-mini` and let the server pick the weights; stay under the precise context when precision matters.
4. Follow-up turns are cheap (a 4-token turn costs ~36 ms of prefill); plan compaction from the prefill rates of the
   profile.
5. The model's sampling defaults are temperature 1.0 and top_p 1.0; `reasoning_effort: low` is a good default for
   tool use.

A sample profile, measured on the machine above, is in
[docs/inkwell-profile.example.json](docs/inkwell-profile.example.json): copy it to `inkwell-profile.json` next to the
binary (or pass `--profile`) after measuring your own machine.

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

All numbers from one RTX 5060 Ti 16 GB (Ryzen 5 3600, 48 GB DDR4).

- **Speed**: `inkwell matrix` prefills the context from a code corpus (the llama.cpp sources), then generates 128
  tokens greedily.
- **Quality**: `inkwell ppl`, teacher-forced over the first 32K tokens of the same corpus, compared token by token
  with UD-Q8_K_XL and f16 KV.

**Speed and memory with the context filled** (tokens/s; memory in GiB):

| weights | KV | context | prompt | generation | VRAM | experts in RAM |
|---|---|---|---|---|---|---|
| IQ3_XXS | f16 | 32K | 466 | 49.7 | 14.6 | 0.2 |
| IQ3_XXS | q8 | 32K | 462 | 54.5 | 14.6 | 0.2 |
| IQ3_XXS | mix | 32K | 465 | 55.3 | 13.9 | 0.2 |
| IQ3_XXS | q4 | 32K | 471 | 56.2 | 13.4 | 0.2 |
| IQ3_XXS | q8 | 128K | 381 | 36.5 | 15.1 | 0.2 |
| IQ3_XXS | mix | 128K | 387 | 37.8 | 14.2 | 0.2 |
| IQ3_XXS | q4 | 128K | 388 | 38.5 | 14.1 | 0.2 |
| IQ3_XXS | mix | 256K | 314 | 26.7 | 15.3 | 0.2 |
| IQ3_XXS | q4 | 256K | 310 | 26.9 | 15.2 | 0.2 |
| Q4_K_XL | f16 | 32K | 180 | 17.8 | 15.2 | 4.6 |
| Q4_K_XL | q8 | 32K | 214 | 19.4 | 15.4 | 3.9 |
| Q4_K_XL | mix | 32K | 216 | 19.6 | 15.5 | 3.9 |
| Q4_K_XL | q4 | 32K | 242 | 20.4 | 15.5 | 3.5 |
| Q4_K_XL | mix | 128K | 170 | 15.9 | 15.5 | 4.6 |
| Q4_K_XL | q4 | 128K | 170 | 16.1 | 15.3 | 4.6 |
| official NVFP4 | f16 | 32K | 200 | 33.2 | 15.8 | 2.6 |
| official NVFP4 | q8 | 32K | 256 | 39.3 | 15.6 | 1.9 |
| official NVFP4 | mix | 32K | 256 | 39.5 | 15.5 | 1.9 |
| official NVFP4 | q4 | 32K | 257 | 39.8 | 15.4 | 1.9 |
| official NVFP4 | mix | 128K | 192 | 26.8 | 15.7 | 2.6 |

The official NVFP4 rows are medians of 3 runs with the PC idle (GPU under 5% busy and desktop VRAM steady at
1.4-1.6 GB for 10 minutes before each series; a run was redone when that changed). Ranges: generation 39.2-39.3,
39.5-39.5, 39.8-39.8 and 26.6-26.8 tokens/s, prompt 256, 256-257, 257 and 192 tokens/s; f16 KV 32.0-33.4 and
199-201, measured in a separate session with UD-Q4_K_XL alternated (17.5, range 16.2-17.6). "Experts in RAM"
includes the embedding table, which always stays in RAM (0.46 GiB in the NVFP4 and Q4_K_XL files).

![Speed against context length](docs/context_scaling.png)

Generation slows down with context because every token reads the KV of the 8 global-attention visits: at 256K
that is almost as much data (2.3 GB) as the weights read per token (2.8 GB). Compressing the KV makes long contexts
slightly faster, not slower.

![Fast and precise mode at 32K](docs/modes_32k.png)

The precise weights do not fit in 16 GB: with Q4_K_XL 3.5-4.6 GB of experts stay in RAM and are read over PCIe,
which costs about two thirds of the generation speed; the official NVFP4 file leaves about 2 GB in RAM and generates
almost twice as fast. Compressing the KV leaves more VRAM for experts, so in precise mode q8/mix KV is both faster
and (see below) as accurate as f16.

**Quality against UD-Q8_K_XL** (32K tokens, lower ΔNLL is better):

| weights | KV | same top-1 token | mean ΔNLL |
|---|---|---|---|
| IQ3_XXS | f16 | 96.6% | +0.0046 |
| IQ3_XXS | q8 | 96.6% | +0.0047 |
| IQ3_XXS | mix | 96.6% | +0.0048 |
| IQ3_XXS | q4 | 96.5% | +0.0063 |
| Q4_K_XL | f16 | 98.7% | +0.0006 |
| Q4_K_XL | q8 | 98.6% | +0.0001 |
| Q4_K_XL | mix | 98.6% | +0.0009 |
| Q4_K_XL | q4 | 98.1% | +0.0015 |
| official NVFP4 | f16 | 97.6% | +0.0011 |
| official NVFP4 | q8 | 97.6% | +0.0006 |
| official NVFP4 | mix | 97.7% | +0.0015 |
| official NVFP4 | q4 | 97.2% | +0.0022 |

![Quality of each configuration](docs/quality.png)

- Q4_K_XL is practically the 8-bit model: its experts are the original NVFP4 weights, plus layers 20-23 in Q8_0.
- The official NVFP4 file, which also stores layers 20-23 in NVFP4, costs about 0.0006 nats per token more: a
  quarter of what IQ3_XXS costs.
- IQ3_XXS costs about 0.005 nats per token, and 4-bit KV adds 0.0015 on top.
- 8-bit and mixed KV are within measurement noise of f16.

## Validation

- `src/model.rs` is a plain f32 CPU implementation of the model, written for readability. It produces the same 32
  greedy tokens as llama.cpp on a test prompt.
- Every dequantizer is checked bit for bit against `gguf-py` (`tools/check_dequant.py`).
- `gpu-check` and `pcheck` compare the GPU with the CPU reference step by step (KL divergence ~0.0015 per token in
  decoding, ~0.0001 in prefill).
- The tokenizer gives the same ids as llama.cpp on the test prompts.
- Long-context recall: needle-in-a-haystack in code and documentation (llama.cpp's sources): 3/3 at 32K, 64K and
  128K tokens and 1/1 at 256K with the mixed KV.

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
