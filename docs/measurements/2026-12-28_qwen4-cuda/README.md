# Qwen4-35B-A3B on CUDA (RTX 5060 Ti): first run, checked against the CPU reference

**Status: measured on 2026-12-28 on TELETRAN-1 (RTX 5060 Ti 16 GB, PCIe Gen4 x8, Ryzen 5 3600, 48 GB RAM,
Windows 11, driver 621.47), branch `claude/qwen4-metal` (af663ed + the fix below).** All numbers are ours; raw output
in `runs/`. This is the first time the CUDA path (`src/kernels_qwen4.cu`, `src/qwen4_gpu.rs`) ran on a GPU.

## Result in short

- The GPU logits match the CPU reference (`src/qwen4.rs`, f32): mean KLD **0.000079**, top-1 **93/93** on the
  93-token prompt, far under the pass mark (llama.cpp prefill against llama.cpp decode: KLD 0.0367, top-1 92.8%).
  No kernel needed a correction.
- With every expert in RAM (`INKWELL_Q4_VRAM_EXPERT_LAYERS=0`) the logits are the same to the printed digits
  (mean KLD 0.000079, same per-position values).
- LoRA on: GPU against CPU, both with the adapter: mean KLD **0.000104**, top-1 93/93. The adapter does change the
  output (GPU base against GPU LoRA: mean KLD 0.0725, top-1 82/93), so the check is not trivially passing.
- "The capital of France is", greedy, 128 tokens: the GPU and the CPU reference give the **same 128 tokens**.
- Generation with the default split: **21.0, 23.3, 23.3 tok/s** (three runs); every expert in RAM: 11.8 tok/s.

## The one fix

`inkwell qwen4-ptx` and `inkwell qwen4-gpu` did not call `gpu::setup_cuda_path()`, so on a PC without a CUDA
toolkit NVRTC was not found (`Unable to dynamically load the "nvrtc" shared library`). Both now call it, as the
other GPU commands do (`src/main.rs`). After that, `qwen4-ptx` prints `1112785 bytes of PTX in 5.14s`.

## Setup

Model: `unsloth/Qwen4-35B-A3B-GGUF`, folder `UD-IQ4_XS`, two parts in `models/qwen4/`:
`-00001-of-00002.gguf` 20,516,282,464 bytes, SHA-256 `9ac1d6d2…1832`; `-00002-of-00002.gguf` 11,520,258,240
bytes, SHA-256 `419b9385…b4b4` (both equal to the LFS oids on Hugging Face). LoRA:
`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`, `adapter_model.safetensors` 138,149,168 bytes, SHA-256
`06d3def6…5156` (rank 2, layers 8-33), in `models/lora-uncensored-qwen4/`.

Build: `cargo build --release` (Rust 1.96.1, `target-cpu=znver2`), NVRTC 13 from the Unsloth Studio `torch\lib`
found by `setup_cuda_path`. `cargo test --release`: 120 passed, 1 ignored.

```powershell
$M = "models\qwen4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
$L = "models\lora-uncensored-qwen4\adapter_model.safetensors"
$IDS = first 93 ids of docs\measurements\2026-12-27_qwen4-oracle\prompt-ids.txt
inkwell qwen4-ptx
$env:INKWELL_Q4_CHECK=93;  inkwell qwen4-gpu $M $IDS 8                                   # runs/check93.txt
$env:INKWELL_Q4_VRAM_EXPERT_LAYERS=0; inkwell qwen4-gpu $M $IDS 8                        # runs/check93_ram.txt
(no INKWELL_Q4_VRAM_EXPERT_LAYERS) $env:INKWELL_Q4_LORA=$L; inkwell qwen4-gpu $M $IDS 8  # runs/check93_lora.txt
(no CHECK) INKWELL_DUMP_LOGITS=... qwen4-gpu $M $IDS 1, without and with INKWELL_Q4_LORA # runs/dump_*.txt
runmem.ps1 -ArgLine "qwen4-gpu $M 760,6511,314,9338,369 128"   x3                         # runs/france_{1,2,3}.*
inkwell qwen4-ref $M 760,6511,314,9338,369 128                                           # runs/france_cpu.txt
$env:INKWELL_Q4_VRAM_EXPERT_LAYERS=0; runmem.ps1 ... (same)                              # runs/france_ram.*
python stats.py <runs>                                                                   # the table below
```

`runmem.ps1` starts the command and samples, every 0.5 s, `nvidia-smi` memory.used (whole GPU) and the process
working set and private bytes. `stats.py` reads the per-position KLDs and compares the two logit dumps (the dumps,
2 x 92 MB, are not in the repository). Only one heavy process ran at a time; no other inkwell or llama.cpp was
running, 1.6 GB of VRAM was in use by the desktop before each run.

## Results

**GPU against the CPU reference** (93 tokens; the GPU keeps the KV in f16). Per-position KLDs are printed with six
decimals, so a median of 0.000000 means below 0.0000005.

| run | positions | mean KLD | median | p99 | max | same top-1 | max \|dlogit\| |
|---|---|---|---|---|---|---|---|
| default split (26 layers of experts in VRAM, 14 in RAM) | 93 | 0.000079 | 0.000000 | 0.001027 | 0.005789 | 93/93 | 1.12 |
| `INKWELL_Q4_VRAM_EXPERT_LAYERS=0` (all experts in RAM) | 93 | 0.000079 | 0.000000 | 0.001027 | 0.005789 | 93/93 | 1.12 |
| LoRA on, GPU against CPU with LoRA | 93 | 0.000104 | 0.000000 | 0.001958 | 0.003719 | 93/93 | 1.03 |
| for comparison: GPU base against GPU LoRA | 93 | 0.072495 | | | 0.991144 | 82/93 | |

For reference, the Metal run of 2026-12-27 (UD-IQ3_XXS, a different quantization): 0.000558, 93/93; with LoRA
0.000109.

**Greedy, "The capital of France is"** (ids `760,6511,314,9338,369`, 128 tokens): GPU (three runs, default split),
GPU with every expert in RAM and the CPU reference give the same ids. Text: " Paris. The capital of France is not
London. Therefore, the capital of the UK is not London.\n\nThis is an example of a logical fallacy known as
**denying the antecedent**…" (the base model continues text). On the 93-token prompt the 8 greedy tokens are
" 1500.\n\nThe" in all three checks.

**Speed and memory** (greedy, one token per forward, no CUDA graph, as the first version is meant to be).

| | default split | all experts in RAM |
|---|---|---|
| split printed by the engine | 13.02 GiB in VRAM, 5.69 GiB of experts in RAM (14 of 40 layers) | 2.46 GiB in VRAM, 16.25 GiB in RAM (40 of 40) |
| generation, 127 tokens after the 5-token prompt | 21.0, 23.3, 23.3 tok/s | 11.8 tok/s |
| prompt, 5 tokens one at a time | 15.2, 16.5, 12.8 tok/s | |
| GPU memory.used, peak (whole GPU; 1,629-1,643 MiB before start) | 15,482-15,496 MiB of 16,311 | 4,680 MiB |
| process working set, peak sampled | 25.0-25.1 GB | 35.8 GB |
| process private bytes, peak sampled | 20.0-20.1 GB | 20.0 GB |
| load | 44.07 s cold (first run after the download), 9.13 s warm | 24.86 s |

The private bytes include the CPU model that `qwen4-gpu` always loads (it is the source of the weights and of the
check); the working set also counts the mapped GGUF pages. With the CPU check on, the prompt runs at 2.0-2.4 tok/s,
since the CPU reference does the same 93 forwards.

For comparison, Metal on the M5 Pro gave 51.4-57.3 tok/s with every weight in unified memory. Here 14 of 40
layers read their experts over PCIe Gen4 x8 every token; with all 40 in RAM the speed halves (11.8 tok/s).

## What is next

Speed, now that the logits match: the prompt in chunks instead of one token at a time, a CUDA graph per token, the
expert LRU of Inkling (GPU-managed) so the RAM layers do not cost PCIe on every token, and attention with more than
one CTA per head for long contexts. Not measured here: QSA past 2048 tokens (step 3 of the 2026-12-27 procedure).
