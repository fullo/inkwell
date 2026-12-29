# Qwen4 on CUDA: the same logits at every run

**Measured on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8, Ryzen 5 3600, 48 GB RAM, Windows 11).
Baseline: branch `claude/qwen4-metal` at 25e32da (binary `F:\claude\b-det0`). New: this branch (binary
`F:\claude\b-det`). Model `Qwen4-35B-A3B-UD-IQ4_XS` (models/qwen4), Mistral 5 Nano MXFP4 (models/mistral5-nano).
One heavy process at a time, no other compute process on the GPU. Harness: `det.sh` (Qwen4 prompt logits, n runs,
sha256 of each dump), `ndet.sh` (the same for the Nano), `q4.sh` and `verify.sh` (speed, KLD, perplexity,
Inkling). Raw output in `runs/`.

## The symptom

`INKWELL_Q4_CHECK=93` usually gave mean KLD 0.000079 and 93/93 against the CPU reference, but once in four runs
0.000354 and 92/93 (see `2026-12-28_nano-gpu`). The 387-token perplexity moved between runs of the same binary
(4.070 to 4.084).

## Which path was not repeatable

The prompt logits of the 93-token check prompt (`INKWELL_DUMP_LOGITS`, one token at a time), sha256 per run,
baseline binary:

| mode | 3 runs |
|---|---|
| default (cache, graph, fused kernels) | 3 different |
| `INKWELL_Q4_NO_LRU=1` (fixed placement) | 3 different |
| `INKWELL_NO_GRAPH=1` | 3 different |
| all experts in RAM (`INKWELL_Q4_LAYER_SPLIT=1 INKWELL_Q4_VRAM_EXPERT_LAYERS=0`) | 3 different |
| `INKWELL_Q4_HC_FUSED=0` (hc_mix kernel by kernel) | **3 identical** |

So the expert cache was not the cause: the fused `q4_hc_down` kernel of A4 (1c44b1d) was. Its CTAs add the dot
of each warp into a shared accumulator with a float `atomicAdd`, so the order of the additions, and the last bits
of the result, follow the order in which the warps arrive. Those bits are enough to flip a near tie in the router
now and then, which picks another expert: the outlier position of the check.

compute-sanitizer was not available (no CUDA toolkit on this machine, the kernels are compiled with NVRTC), so
racecheck/synccheck were not run. The A/B above isolates the kernel without it.

## The change (src/kernels_qwen4.cu)

- `q4_hc_down`: each warp keeps its own partial per row and stream in shared memory (lane 0 adds its iterations in
  order), and they are summed in warp order at the end. Same work, no atomics.
- `q4_lru`: the misses of a visit are taken in pick order (`__ballot_sync` + `__popc`) instead of `atomicAdd`
  order, so the swaps, and which experts sit in VRAM, are the same at every run too. The logits did not depend
  on it (the GEMVs read the same bytes wherever they are), the placement and the speed do.

## Results, new binary

Prompt logits (`runs/hashes/`, sha256 of every dump in `sha256.txt`):

| model, mode | runs | sha256 |
|---|---|---|
| Qwen4, default | 10 | all c2b496ef… |
| Qwen4, `INKWELL_NO_GRAPH=1` | 3 | all c2b496ef… |
| Qwen4, `INKWELL_Q4_NO_LRU=1` | 3 | all c2b496ef… |
| Qwen4, all experts in RAM | 3 | all c2b496ef… |
| Qwen4, prompt in chunks (`INKWELL_Q4_PREFILL=1`) | 3 | all 433643de… (other kernels, other sums) |
| Nano, 371 tokens, chunks of 512 (default) | 10 | all 919cd4d0… |
| Nano, `INKWELL_NO_GRAPH=1` | 3 | all 919cd4d0… |
| Nano, one token at a time (`INKWELL_N5_CHUNK=0`) | 3 | all f508b453… |

Graph or not, cache or not, experts in VRAM or in RAM: the decode gives the same bits. The Nano's expert cache
(`src/mistral5_gpu.rs`) is managed by the CPU after a synchronization at every MoE layer (`route`), so no copy
can overlap a read of the same slot or of the pinned staging; it was already repeatable and is not changed.

Quality (`runs/verify/`):

| | baseline | new |
|---|---|---|
| GPU vs CPU, 93 tokens | mean KLD 0.000079, 93/93, max \|dlogit\| 1.1200 (1 run) | the same, 3 runs of 3 |
| perplexity, 387 tokens | 4.071 (NLL 1.4040, 1 run) | 4.070 (NLL 1.4036), 3 runs of 3 |
| Inkling IQ3 `logprobs` (373 + 32 tokens) | sha256 cdd03caf… | byte for byte the same |

Speed, "The capital of France is", greedy 128 tokens, A/B alternated ×3:

| | run 1 | run 2 | run 3 | median |
|---|---|---|---|---|
| baseline | 37.7 | 43.7 | 43.0 | 43.0 tok/s |
| new | 42.6 | 43.1 | 43.1 | 43.1 tok/s |

Same placement and the same swaps in both (3.60% misses, 1521 swaps, 2591.7 MB). The two binaries are level. Both
are well below the 65.7 tok/s of A4 because the machine was not in the same state: the desktop held 1.4 GB of
VRAM (370 MiB in A4) and a browser was busy; the first baseline run was also the first load from disk (80 s).
A second A/B right after (`runs/verify2/`) was noisier still (baseline 38.9, 42.4, 30.0; new 41.3, 49.8, 29.8
tok/s, the desktop between 1.36 and 1.88 GB of VRAM). `quiet_ab.sh` waited for the desktop to drop below 900 MiB;
it stayed at 2.3-2.7 GB until past midnight, then the PC was freed and I ran the A/B by hand.

Speed on the freed PC (29/12 around 01:00, desktop 0.6-0.9 GB of VRAM), A/B alternated ×3, three rounds:

| round | baseline | new |
|---|---|---|
| `runs/quiet-v3` (desktop still freeing: 1.6 -> 0.6 GB) | 57.0, 56.6, 64.4 | 58.9, 63.5, 65.2 tok/s |
| `runs/quiet-v4` | 64.9, 66.2, 66.3 | 61.7, 66.7, 66.1 tok/s |
| `runs/quiet-v5` (new binary first in each pair) | 66.4, 66.2, 66.4 | 66.3, 66.2, 66.2 tok/s |

Last round, medians: **66.4 before, 66.2 after** (-0.3%, inside the spread of the runs), above the 65.7 of A4.
The per-warp sums do not cost measurable speed.

## Commands

```
det.sh <bin dir> <tag> <runs> 93 [VAR=val ...]   # Qwen4 prompt logits, sha256 per run
ndet.sh <bin dir> <tag> <runs> [VAR=val ...]      # Nano prompt logits, sha256 per run
verify.sh                                         # speed A/B x3, KLD x3, perplexity x3, Inkling
```
