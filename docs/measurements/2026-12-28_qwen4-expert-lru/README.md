# Qwen4 on CUDA, step 1: experts placed one by one by frequency, and the GPU-managed expert cache

**Measured on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8, Ryzen 5 3600, 48 GB RAM, Windows 11).
Baseline: branch `claude/qwen4-metal` at 3ce750f (binary `F:\claude\b-q4base`). New: this commit (binary
`F:\claude\b-q4`). Model `Qwen4-35B-A3B-UD-IQ4_XS` (models/qwen4). One heavy process at a time, nothing else on the
GPU (1.3-1.7 GB of VRAM held by the desktop). Raw output in `runs/` (`base_*` the baseline, `a1_*` the new binary),
the harness in `q4.sh`.

## What changed

- Every expert of every layer is now one block `[gate | up | down]` (1,703,936 bytes for IQ4_XS/Q4_K) in a VRAM
  slot or in pinned host memory, and the three expert tensors of a layer are address tables (`ms = -1`, already
  read by the GEMVs). Before, whole layers went to VRAM (26) or RAM (14).
- Which experts start in VRAM: the most picked per byte in the profile `profiles/qwen4-35b-a3b-experts.json`
  (built here, see below). `INKWELL_Q4_PROFILE=<file>` loads another one, `=off` falls back to layer order.
- The GPU-managed cache (`q4_lru` / `q4_swap` in `src/kernels_qwen4.cu`, as `kernels15.cu` does for Inkling, with
  three tensors per expert in one block, so one copy per swap): after the router of every layer, a picked expert in
  RAM swaps places with the least recently used slot of the same size class not picked at this visit. VRAM and RAM
  use do not change; no CPU work, no synchronization. `INKWELL_Q4_NO_LRU=1` keeps the profile's placement fixed;
  `INKWELL_Q4_LAYER_SPLIT=1` (or `INKWELL_Q4_VRAM_EXPERT_LAYERS=N`) brings back the split by layers.
- `INKWELL_Q4_COUNT=FILE` writes the picks per layer and expert (`q4_count`), `qwen4-tok` tokenizes a file (with
  `INKWELL_Q4_CHAT=<effort>` as one user message of the chat template), `qwen4-gpu` takes `@FILE` for the ids.
- The packing per expert fills VRAM better: 7056 experts in VRAM instead of 26 x 256 = 6656 (13.66 GiB in VRAM,
  5.05 GiB of experts in RAM, against 13.02 and 5.69).

## The profile

Six chat requests written for this (`profiles/qwen4-prompts`: Rust, a lesson in Italian, pandas, an Italian lease
contract, TypeScript, a travel plan with JSON), reasoning effort low, greedy, 400 generated tokens each, counts of
every forward (`profile-runs/`). Each request weighs the same (parts per million of its picks). The routing is
skewed: the most used 50% of the experts take 88.5% of the picks, 65% take 95.5%. Leave-one-out (profile from five
requests, placement of 65% of the experts, picks of the sixth counted): 75-86% of the picks land in VRAM, against
65% for any split by layers.

## Results

Quality (the cache only moves bytes: the GEMVs read the same weights):

| | baseline | new |
|---|---|---|
| GPU vs CPU reference, 93 tokens | mean KLD 0.000079, top-1 93/93, max \|dlogit\| 1.12 | the same digits |
| perplexity, 387-token text (386 predictions) | NLL 1.4076, ppl 4.086 | NLL 1.4076, ppl 4.086 |
| Inkling IQ3 `logprobs` (373 tokens + 32 generated) | | byte for byte the same output |

Speed, "The capital of France is" (not in the profile), greedy 128 tokens, runs alternated:

| | run 1 | run 2 | run 3 | misses of the cache |
|---|---|---|---|---|
| baseline (26 layers in VRAM) | 24.0 | 24.3 | 24.1 tok/s | |
| profile placement, fixed (`INKWELL_Q4_NO_LRU=1`) | 33.2 | 33.3 | 33.8 tok/s | |
| profile placement + cache (default) | 43.9 | 47.2 | 47.7 tok/s | 3.06% of the picks (1292 swaps, 2.2 GB moved) |
| no profile (layer order) + cache | 44.9 tok/s | | | 5.06% |

The 128 generated tokens are the same in all three binaries/modes. On the 93-token check prompt the cache missed
3.97% of the picks.

Commands (see `q4.sh`): `q4.sh kld|ppl|speed|inkling <build dir> <out prefix> [VAR=value ...]`.
