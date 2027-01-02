# Qwen4-35B-A3B: UD-Q3_K_XL and UD-Q4_K_XL against UD-IQ4_XS on CUDA

**Measured on 2027-01-02 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8, 48 GB of RAM), one heavy process at a
time, desktop idle, about 1.3-2.2 GB of VRAM held by the desktop before each run (`runs/*.gpu0`). Binary: local
`cargo build --release` of main `3fdff8635b686fdc96ce5cacf6b1f2553dae470b` (tag v0.10.0). Harness `q4.sh`,
`abcde.sh` (the 93-token checks), `all.sh` (the rest), `mem.sh` (memory sampler), `kldsum.sh`; raw output in
`runs/`.

## Files

From `unsloth/Qwen4-35B-A3B-GGUF`, revision main; the sha256 of each local file equals the LFS oid on Hugging Face.

| file | part 1 | sha256 of part 1 | routed experts (gate/up, down) |
|---|---|---|---|
| UD-IQ4_XS (baseline, downloaded 2026-12-28) | 20.52 GB | `9ac1d6d2…bd1832` | IQ4_XS (40 layers), Q4_K; one layer Q5_K |
| UD-Q3_K_XL | 19.36 GB | `00a6fed8…a9b5be` | IQ3_S (layers 0-23), IQ4_XS (24-39), Q4_K; one layer Q4_K |
| UD-Q4_K_XL | 25.10 GB | `a890a0e1…0fd9ce` | Q4_K (24 layers), Q5_K (17); down Q6_K / Q5_K |

Part 2 (11.52 GB, the PLE tables) has the same LFS oid, `419b9385…08dc4b4`, in all three folders, so it was not
downloaded again: the UD-Q3_K_XL and UD-Q4_K_XL folder names are NTFS hard links to the UD-IQ4_XS file.
UD-Q3_K_XL is the first file whose experts use IQ3_S, a type whose GPU kernels had never run before this check.
Its token embedding is IQ4_NL (Q5_K and Q8_0 in the other two), dequantized on the CPU by both engines.

## Quality

GPU against the CPU reference of `qwen4.rs` (`INKWELL_Q4_CHECK`, prompt read in chunks), the perplexity of the
387-token text (NLL from position 0) and the NLL from position 2052 of the 2300-token text (QSA selecting blocks),
as in `../2026-12-28_qwen4-prefill`:

| | UD-IQ4_XS | UD-Q3_K_XL | UD-Q4_K_XL |
|---|---|---|---|
| 93 tokens: mean KLD | 0.000079 | 0.001291 | 0.000000 |
| 93 tokens: mean KLD without the 3 highest | 0.000007 | 0.000495 | 0.000000 |
| 93 tokens: first position that diverges (KLD ≥ 1e-6) | 69 | 39 | none |
| 93 tokens: max \|dlogit\|, top-1 | 1.1200, 93/93 | 2.7162, 93/93 | 0.0035, 93/93 |
| 387 tokens: mean KLD | 0.000976 | 0.000555 | 0.000112 |
| 387 tokens: max \|dlogit\|, top-1 | 4.5852, 384/387 | 2.7162, 387/387 | 3.6986, 387/387 |
| perplexity, 387 tokens | 4.073 (NLL 1.4044) | 4.165 (NLL 1.4266) | 4.180 (NLL 1.4304) |
| NLL from 2052, 2300 tokens | 0.8841 (ppl 2.421) | 0.9025 (ppl 2.466) | 0.8666 (ppl 2.379) |

The UD-IQ4_XS numbers are those of 2026-12-28 to the last digit (same 93-token and 387-token KLD, perplexity and
long-text NLL).

### The 93-token check of UD-Q3_K_XL

The first run gave a mean KLD of 0.001291. That is 16 times the UD-IQ4_XS value, so we looked for its cause before
going on (`abcde.sh`). KLD at the positions where it is highest (runs `q3kxl_kld*`, `iq4xs_kld`, `q4kxl_kld`):

| run | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 65 | 81 | mean | without top 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UD-Q3_K_XL, chunks | 0 | 0.048730 | 0.007507 | 0.004845 | 0.000283 | 0.000008 | 0.001334 | 0.017851 | 0.004841 | 0.007372 | 0.008948 | 0.001291 | 0.000495 |
| UD-Q3_K_XL, token by token (no chunks) | 0 | 0.048730 | 0.007512 | 0.004847 | 0.000283 | 0.000008 | 0.001334 | 0.017852 | 0.004842 | 0.007367 | 0.008945 | 0.001291 | 0.000495 |
| UD-Q3_K_XL, `INKWELL_Q4_NO_LRU=1 INKWELL_NO_GRAPH=1` | 0 | 0.048730 | 0.007507 | 0.004845 | 0.000283 | 0.000008 | 0.001334 | 0.017851 | 0.004841 | 0.007372 | 0.008948 | 0.001291 | 0.000495 |
| UD-IQ4_XS | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000026 | 0.000079 | 0.000007 |
| UD-Q4_K_XL | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 | 0.000000 |

- Three runs of UD-Q3_K_XL with the same command give the same bytes (`q3kxl_kld.out`, `_r2`, `_r3`: sha256
  `6eeeea87…`).
- The chunked and token-by-token GPU paths agree with each other to the fourth digit. The expert cache and the CUDA
  graphs change nothing.
- Up to position 38 the GPU matches the CPU on UD-Q3_K_XL to |dlogit| ≤ 0.0011 (KLD 0.000000). A fault in the
  IQ3_S dequantization or products would show from the first position. At 39 the distance jumps (|dlogit| 2.72)
  and never returns to zero. UD-IQ4_XS does the same from position 69, with a smaller jump.

The router print of the diagnostic branch `claude/project-thread-aukvv2-router`
(`docs/measurements/2027-01-02_qwen4-router-at` there; `INKWELL_Q4_ROUTER_AT=P`, not merged) shows what happens at
those positions:

| file, position | first layer with a different top-8 | 8th − 9th router logit there (CPU / GPU) | expert (CPU → GPU) | largest CPU-GPU difference among the top-9 router logits, layers up to it |
|---|---|---|---|---|
| UD-Q3_K_XL, 39 | 24 | 0.000013 / 0.000051 | 134 → 72 | 0.00027 |
| UD-IQ4_XS, 69 | 33 | 0.000002 / 0.000045 | 147 → 154 | 0.00014 |

Rounding noise from a different summation order (≤ 0.00027 on the router logits) swaps two experts whose logits
are 1.3e-5 apart. The different expert then changes the layers below it and the recurrent and KV state, so the
distance persists. Layer 24 is the first IQ4_XS layer of UD-Q3_K_XL: the swap happens downstream of the IQ3_S
layers, not inside one. The mean over 93 positions mostly says where the first near-tie falls in this sample. On
the 387-token text, a larger sample, UD-Q3_K_XL is closer to the CPU than UD-IQ4_XS (0.000555 against 0.000976,
387/387 against 384/387).

**Reading:** on these checks the IQ3_S kernels agree with the CPU reference, whose IQ3_S dequantization is tested
against llama.cpp (`quant::tests::dequant_iq3_s_matches_llama_cpp`). The three files differ from the CPU only
through router near-ties. UD-Q3_K_XL costs a little in perplexity and long-text NLL (+2.3% and +2.1% over
UD-IQ4_XS). UD-Q4_K_XL is the best on the long text (−2.0%) but worse on the short one (+2.6% perplexity). These differences are
of the size of the noise of texts this short; neither text is a benchmark.

## Speed

Generation of "The capital of France is", greedy, 128 tokens (`speed`), three rounds alternating between the
files; the same text in the three runs of each file (identical `.out`):

| | round 1 | round 2 | round 3 | expert cache misses | MB brought into VRAM |
|---|---|---|---|---|---|
| UD-IQ4_XS | 59.1 | 58.5 | 58.6 tok/s | 3.60% | 2591.7 |
| UD-Q3_K_XL | 62.2 | 61.6 | 61.4 tok/s | 2.87% | 1892.4 |
| UD-Q4_K_XL | 54.8 | 54.9 | 55.0 tok/s | 3.76% | 3358.9 |

Prompt read of the 2300-token text in chunks (`pre2300`, only the last row through the output), same alternation:

| | round 1 | round 2 | round 3 |
|---|---|---|---|
| UD-IQ4_XS | 181.8 | 434.9 | 441.4 tok/s |
| UD-Q3_K_XL | 480.0 | 483.3 | 474.9 tok/s |
| UD-Q4_K_XL | 355.4 | 352.4 | 353.1 tok/s |

The first UD-IQ4_XS read is slow, probably because its experts in RAM had to be read again from the disk: it
followed the 37 GB of UD-Q4_K_XL and 48 GB of RAM do not keep all three files cached. The same happened to the
first `qsa` run of UD-IQ4_XS (139 tok/s). Rounds 2 and 3 match 2026-12-28 (441.5 tok/s). Load time: 82-85 s for
UD-IQ4_XS and UD-Q3_K_XL, 100-101 s for UD-Q4_K_XL (compiling the kernels included).

## Memory

From the engine's load line, and from `mem.sh` during a `speed` run (every 2-3 s: `nvidia-smi` memory in use; the
process's working set and private bytes; the system's free RAM):

| | VRAM, weights + buffers | experts in RAM | expert slots in VRAM | GPU memory in use, peak (desktop 1.3 GB) | process working set, peak | private bytes, peak | system free RAM, lowest (35.8 GiB free before) |
|---|---|---|---|---|---|---|---|
| UD-IQ4_XS | 13.65 GiB | 5.55 GiB (3498 of 10240 experts) | 6742 | 15833 MiB | 24.3 GiB | 20.1 GiB | 11.6 GiB |
| UD-Q3_K_XL | 13.56 GiB | 4.67 GiB (3176) | 7064 | 15899 MiB | 22.5 GiB | 19.3 GiB | 13.4 GiB |
| UD-Q4_K_XL | 13.56 GiB | 9.98 GiB (5100) | 5140 | 15901 MiB | 33.1 GiB | 24.6 GiB | 2.9 GiB |

Raw samples in `runs/*_mem.mem.csv`. The working set includes the pages of the memory-mapped file. With
UD-Q4_K_XL the free RAM of this 48 GB PC went down to 2.9 GB: other programs open at the same time would push it
into paging.

## In short

- **UD-Q3_K_XL:** the fastest of the three on this card (61.7 tok/s of generation, 480 tok/s of prompt), because
  its experts are smaller, so more of them fit in VRAM and fewer are copied in. It needs the least RAM. Quality
  is a little lower than UD-IQ4_XS on these two short texts. The new IQ3_S kernels agree with the CPU reference.
- **UD-Q4_K_XL:** the closest to the CPU reference (KLD 0.000112 on 387 tokens) and the best long-text NLL, but
  6% slower in generation than UD-IQ4_XS, 19% slower in prompt reading, and it takes almost all of the PC's RAM.
- **UD-IQ4_XS:** the same numbers as on 2026-12-28.

## Commands

```
bash abcde.sh                                  # the 93-token checks: a-e of the investigation
bash all.sh                                    # kld387, ppl, qsa, speed x3, pre2300 x3, mem for the three files
bash q4.sh <kld|kldtok|kld387|ppl|qsa|pre2300|speed> <inkwell.exe> <part 1 .gguf> <out prefix> [VAR=val ...]
bash kldsum.sh runs/*kld*.out
```
