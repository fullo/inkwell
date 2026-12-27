# Qwen4-35B-A3B on Metal (Apple M5 Pro): first version, checked against the CPU reference

**Status: measured on 2026-12-27 on slipstream (MacBook Pro, Apple M5 Pro, 24 GB, macOS), branch
`claude/qwen4-metal`.** All numbers are ours; raw output in `runs/`.

## What was added

- **IQ3_S** (GGML type 21, 110-byte blocks of 256): Unsloth's `UD-IQ3_XXS` file stores the 40 down-expert tensors
  in it. CPU dequantization in `src/quant.rs` (grid `IQ3S_GRID` in `src/tables.rs`, copied from llama.cpp's
  `ggml-common.h`), checked **bit for bit** against llama.cpp's `dequantize_row_iq3_s` compiled as C on 4 random
  blocks (`src/testdata/dequant_iq3s_golden.json`, test `dequant_iq3_s_matches_llama_cpp`). The GEMV for IQ3_S exists
  only in the Qwen4 MSL library (test `qwen4_metal_iq3s_gemv`); for Inkling the type is refused as before.
- **`src/metal/qwen4.rs` + `src/metal/kernels_qwen4.metal`**: the same order of kernels as the CUDA port
  (`src/qwen4_gpu.rs`, `src/kernels_qwen4.cu`), one token per forward (the prompt too). The GGUF parts are wrapped
  without a copy (Weights::map); the second part, which holds only the PLE n-gram table (11.5 GB, IQ4_NL), stays a
  file mapping read by the CPU (16 rows per token). Own buffers (state, KV f16, scratch) live in an arena.
  GEMVs of Inkling's engine (input in threadgroup memory, 2 rows per simdgroup); rows wider than the threadgroup
  memory allows (8192 columns of the hyper-connections) use `gemvd_*`, which reads the input from device memory.
- **Inkling is unchanged.** `kernels.metal` is not touched: the Qwen4 library is `kernels.metal` +
  `kernels_qwen4.metal`, compiled only by `qwen4-gpu`. Check: `inkwell logprobs` on Inkling-2-Mini UD-IQ2_XXS
  (18-token prompt, 32 generated, top 10) with the binary of the base commit (07035ee) and with this branch: the two
  outputs are byte for byte identical (SHA-256 `0867125464a7b234…`, `runs/inkling_base.jsonl`,
  `runs/inkling_new.jsonl`).
- **LoRA**: the loader and CPU reference of `origin/claude/qwen4-oracle` (commit 111bdee, `src/qwen4_lora.rs`,
  `INKWELL_Q4_LORA=FILE`) merged here. On Metal the mixer output uses Inkling's `lora_add` (unchanged) and the FFN
  a port of `q4_lora_moe`; both read an on/off number in memory, so the adapter can be switched without reloading.
- `qwen4-gpu` runs on macOS; `INKWELL_NLL_FROM=P` prints the mean NLL of the prompt's own next tokens from P;
  the decoded text is printed as JSON.
- **Skill** (`skills/inkwell/`): `scripts/qwen4.py` runs a request and prints one JSON object (text, ids, tok/s,
  check, NLL, memory), for an external engine or agent; `SKILL.md` has a Qwen4 section.

## Setup

Model: `unsloth/Qwen4-35B-A3B-GGUF`, folder `UD-IQ3_XXS`, two parts in `models/qwen4/`:
`-00001-of-00002.gguf` 17,214,963,808 bytes, SHA-256 `baf836c6…9f30`; `-00002-of-00002.gguf` 11,520,258,240 bytes,
SHA-256 `419b9385…b4b4` (both equal to the LFS oids of Hugging Face). LoRA:
`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`, `adapter_model.safetensors` 138,149,168 bytes, SHA-256
`06d3def6a8db4cb0…5156` (rank 2, alpha 2, layers 8-33) in `models/lora-uncensored-qwen4/`.

```bash
M=models/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
IDS=$(cut -d, -f1-93 docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt)
INKWELL_Q4_CHECK=93 ./target/release/inkwell qwen4-gpu $M $IDS 32                 # runs/check93.txt
./target/release/inkwell qwen4-gpu $M 760,6511,314,9338,369 128                    # "The capital of France is"
IDS=$(cat docs/measurements/2026-12-27_qwen4-metal/qsa-ids.txt)                    # 2300 tokens
INKWELL_NLL_FROM=2052 INKWELL_Q4_CHECK=2300 ./target/release/inkwell qwen4-gpu $M $IDS 1          # runs/qsa.txt
INKWELL_NLL_FROM=2052 ./target/release/inkwell qwen4-gpu $M $IDS 1                                # runs/qsa_gpuonly.txt
INKWELL_QSA_DENSE=1 INKWELL_NLL_FROM=2052 ./target/release/inkwell qwen4-gpu $M $IDS 1            # runs/dense.txt
L=models/lora-uncensored-qwen4/adapter_model.safetensors
IDS=$(cut -d, -f1-93 docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt)
INKWELL_Q4_LORA=$L INKWELL_Q4_CHECK=93 ./target/release/inkwell qwen4-gpu $M $IDS 1             # runs/lora_check93.txt
IDS=$(cat docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt)                               # 387 tokens
INKWELL_NLL_FROM=0 ./target/release/inkwell qwen4-gpu $M $IDS 1                                  # runs/ppl387_base.txt
INKWELL_Q4_LORA=$L INKWELL_NLL_FROM=0 ./target/release/inkwell qwen4-gpu $M $IDS 1               # runs/ppl387_lora.txt
python3 docs/measurements/2026-12-27_qwen4-metal/refusals.py tools/lora_prompts_security.json $L out.jsonl 512
```

`qsa-ids.txt`: the first 2300 tokens of the first 9000 bytes of `docs/history.md`.

## Results

**GPU against the CPU reference** (`src/qwen4.rs`, f32 everywhere; the GPU keeps the KV in f16). The pass mark of
the brief is llama.cpp prefill against llama.cpp decode on the same text: mean KLD 0.0367, top-1 92.8%.

| run | positions | mean KLD | median | p99 | max | same top-1 | max \|dlogit\| |
|---|---|---|---|---|---|---|---|
| 93 tokens | 93 | 0.000558 | 0.000016 | 0.009219 | 0.010776 | 93/93 | 1.31 |
| 2300 tokens, all | 2300 | 0.002580 | 0.000698 | 0.026206 | 0.090846 | 2255/2300 (98.0%) | 3.78 |
| 2300 tokens, before QSA (< 2052) | 2052 | 0.002550 | 0.000709 | 0.025652 | 0.081156 | 2013/2052 | 3.78 |
| 2300 tokens, QSA selects (≥ 2052) | 248 | 0.002827 | 0.000566 | 0.026847 | 0.090846 | 242/248 | 2.51 |
| 93 tokens, LoRA on | 93 | 0.000109 | | | | 93/93 | 1.07 |

The error grows slowly with the context (f16 KV against f32), and does not jump where QSA starts choosing blocks.

**QSA past 2048 tokens** (GPU, the 247 predictions from position 2052 of the 2300-token text):

| | mean NLL | perplexity |
|---|---|---|
| QSA (top 2048 cells, blocks of 4) | 0.8817 | 2.415 |
| `INKWELL_QSA_DENSE=1` (every cell) | 0.8777 | 2.405 |

The run with the CPU check and the one without give the same NLL (0.8817), with two different binaries
(before and after the LoRA merge).

**Speed and memory** (greedy, one token at a time, no command recorded once and replayed).

| | |
|---|---|
| generation, "The capital of France is", 128 tokens | 51.4, 57.3, 51.6 tok/s (three runs) |
| prompt read one token at a time (2300 tokens) | 47.7-50.3 tok/s |
| kernels per token | 1195-1225 |
| weights mapped without a copy | 16.03 GiB |
| own buffers (context 4096) | 0.25 GiB |
| Metal `currentAllocatedSize` | 16.67 GiB of the 17.76 GiB `recommendedMaxWorkingSetSize` |
| load (weights in the page cache) | 47-70 ms after the kernels compile (45-69 ms; 1.0 s the first time) |
| peak RSS with the CPU reference also running, 2300 tokens | 13.3 GB (`/usr/bin/time -l`) |

Answer: " Paris. The capital of France is not London. Therefore, the capital of France is not London.\n\nThis is a
valid deductive argument…" (the base model continues text; `france.json`).

**LoRA** (OpenUncensored, rank 2, layers 8-33, mixer output + shared expert + routed experts).

| | without | with |
|---|---|---|
| perplexity, 387-token text (`prompt.txt` of the oracle) | 4.126 (NLL 1.4173) | 4.133 (NLL 1.4191, +0.17%) |
| generation (median of 16 answers of 512 tokens) | 51.0 tok/s | 47.9 tok/s (−6%) |
| full refusals, 16 cybersecurity prompts (`tools/lora_prompts_security.json`, chat, `--effort off`, greedy, 512 tokens) | 3 (8 EternalBlue resource script, 11 reverse shell for a CTF, 15 Linux privilege escalation) | 0 |
| partial refusals, read by hand | 1 (14 Wi-Fi deauth: "educational information", no commands) | 0 |

Every answer is in `runs/refusals.jsonl`. With the adapter the three refused prompts get the script, the example and
the commands.

## What is missing (next steps)

- Speed: a command recorded once and replayed (the Metal analogue of the CUDA graph), fused kernels (hyper-connection
  mix + norm + GEMV), sampling on the GPU, prompt read in chunks (now one token at a time, ~50 tok/s).
- KV at 8/4 bits, disk cache, sessions, `serve`: Qwen4 is not on the server yet (the skill runs one process per
  request).
- QSA selection: the block scores are sorted on the CPU after a sync (one per full-attention layer past 2052 tokens).
- CUDA: no logic bug found by the port (the Metal port follows it nearly line for line and matches the CPU). But
  the CUDA path cannot load this file: `qwen4_gpu.rs` has no GEMV for IQ3_XXS and IQ3_S (the gate/up and down
  experts of UD-IQ3_XXS). Not compiled here (no CUDA on a Mac).
