# Prompt reading: experts in RAM copied to VRAM once per layer (measure I), 2026-12-09

Measured binaries: measure I on commit dbb4aec, measure I2 on commit d7736bc. The later commit d78aac1 makes 128 MB the default of INKWELL_STAGE_MB (Francesco's choice of 2026-12-09, after I2); it changes nothing else.

## Conditions
- **Code:** branch `perf/stage-experts`, commit dbb4aec, on top of main bf8039f (which holds v0.7, #38).
  - In prompt chunks of 64 tokens or more, the experts in RAM of each layer visit are copied by DMA into one of two VRAM buffers, while the previous visit computes. The DMA is `cuMemcpyHtoDAsync` on a second stream.
  - The kernels then read a second address table.
  - Generation still reads RAM directly.
  - The two buffers are counted in the VRAM budget before the experts are chosen, so a little more goes to RAM.
  - `INKWELL_NO_STAGE_EXPERTS=1` gives the behaviour of main.
- **Binary:** detached worktree `F:\claude\wt-stage`, `cargo build --release` with `CARGO_TARGET_DIR=F:\claude\b-stage`, md5 654a40cee8b4dabfe2c7594c321c3520.
- **Mode:** precise, official NVFP4, KV q8.
- **Commands:** the same as measures H/H2 (`scripts/i_lib.sh` = `h_lib.sh` with this binary), run from `F:\GitHub\Inference-bench`.
  - Each run has a `*.cmd` (command, VRAM before, exit code), `*.out` and `*.err` in `raw/`.
  - Every matrix, ppl and profile run ended with exit=0. I stopped the two servers myself after their requests.
- **VRAM held by the desktop before the runs:** 1,330–1,501 MiB. The engine saw 14.81 GiB free in every run.
- **Other programs:** no Fortnite, Epic, Ollama or other engine was running, so I closed nothing.
- **Standby:** the keepawake of the earlier measures (SetThreadExecutionState). powercfg was not touched.
- **Repository:** nothing committed or pushed by this measurement.

## 1. Bandwidth (`inkwell profile`, INKWELL_KBENCH=1, INKWELL_KV=q8; `raw/bw/`)
- The test reads the largest block of experts in RAM (137 MB).
- **Read directly by a kernel:** 13.0 GB/s with 144 CTAs and 13.0 GB/s with 576 CTAs.
- **Host to VRAM copy (DMA):** 14.1 GB/s.
- **Placement:** profile allocates a 4K context, so it places less in RAM than matrix does: 310 experts (32 in the looped layers), 1.29 GiB, and 2 × 206 MB of staging buffers.
- **Reading:** raw bandwidth is almost the same both ways (DMA +8%). So the gain below does not come from a faster link. It comes from reading every byte once per visit into VRAM, instead of the expert GEMM reading host memory with its own access pattern.

## 2. Correctness: ppl with INKWELL_NO_SPLITK=1 (`raw/ppl/`)

| setting | weights in RAM in ppl | top-1 | ΔNLL | per-segment agreement |
|---|---|---|---|---|
| copy, f16 KV | 582 experts (91 in loops), 2.43 GiB | 0.9732 | +0.00125 | 0.9731 0.9775 0.9802 0.9795 0.9910 0.9133 0.9834 0.9873 |
| copy, q8 KV | 454 (61 in loops), 1.89 GiB | 0.9720 | +0.00103 | 0.9690 0.9768 0.9783 0.9800 0.9902 0.9138 0.9800 0.9880 |
| no copy (`INKWELL_NO_STAGE_EXPERTS=1`), q8 KV | 334 (35 in loops), 1.39 GiB | 0.9720 | +0.00103 | identical to the line above |

- **f16:** identical, digit for digit, to v0.6, H and H2 (97.32%, +0.00125). That reference value was measured with f16 KV.
- **q8:** the brief asked for a q8 run. q8 with NO_SPLITK had not been measured before, so I added the run without the copy as its reference. The two q8 runs are identical, digit for digit, including the segments.
- **The copy does not change the computation.**

## 3. Matrix q8 32K, 3 runs each (`raw/matrix/`)

| setting | log lines | prompt tok/s (runs) | mean | generation tok/s (runs) | mean |
|---|---|---|---|---|---|
| (a) copy (default) | 454 least used experts (61 in the looped layers), 1.89 GiB; "prompt reading: experts in RAM copied to VRAM once per layer, 2 x 269 MB of staging buffers"; prefill chunk 512 | 1297.0 / 1296.9 / 1296.3 | **1296.8** | 47.26 / 42.48 / 42.91 | **44.22** |
| (b) `INKWELL_NO_STAGE_EXPERTS=1` | 334 (35 in loops), 1.39 GiB; prefill chunk 512 | 841.3 / 840.1 / 840.1 | **840.5** | 47.22 / 49.96 / 46.57 | **47.92** |
| H2 reference (b5c8537, weight 4) | 334 (35 in loops), 1.39 GiB | | 846.9 | | 47.36 |
| v0.6 | 4 expert tensors, 1.42 GiB | | 812.0 | | 44.91 |
| hybrid A of measure G (all weights in VRAM, other weights) | none | | 1447.0 | | 66.80 |

- **Prompt reading: +54%** with the copy (1297 against 840).
- **Generation:** the copy puts 0.5 GiB more in RAM (the two buffers), so generation should drop a little. Here the runs scatter widely in both settings (42.5–47.3 and 46.6–50.0), more than in H/H2. The mean difference (−8%) is not much larger than that scatter, and the real requests below measure it better.
- `host_weights_gib` in the JSON: 2.35 GiB with the copy, 1.85 without (experts plus the token embedding).

## 4. Real requests (server `serve --mode precise --kv q8 --ctx-precise 33792`, rust-1 and corso-1 of measure F, Ollama `/api/chat`, temperature 0, 500 tokens, 2 runs each; `raw/serve/`)

| setting | rust-1: prompt / gen tok/s | corso-1: prompt / gen tok/s | share of generation picks on experts in RAM: matrix prompt / rust-1 / corso-1 |
|---|---|---|---|
| (a) copy (454 experts, 1.89 GiB) | 1222.1 / 58.58, 1217.6 / 59.62 | 1225.3 / 61.90, 1221.8 / 61.37 | 6.53% / 2.47% / 1.94% |
| (b) no copy (334 experts, 1.39 GiB) | 857.1 / 67.74, 860.0 / 63.94 | 765.6 / 65.49, 766.9 / 65.37 | 5.10% / 0.74% / 1.43% |
| H2 (weight 4, same placement as b) | 860.7 / 68.16, 862.7 / 68.77 | 769.4 / 64.83, 770.1 / 64.58 | 3.48% / 1.97% / 1.28% |
| v0.6 placement (measure H, profile off) | 803.3 / 48.10 | 771.8 / 48.23 | 8.33% always |

- **With the copy:**
  - Prompt reading: +42% on rust-1 and +60% on corso-1.
  - Generation: −12% on rust-1 (59.1 against 65.8) and −6% on corso-1 (61.6 against 65.4).
  - The cause is the larger share of picks in RAM: 454 experts instead of 334, because the two buffers take 538 MB of VRAM.
  - Against v0.6, generation is still +23% and +28%.
- **Anomaly, as already noted in H2:** the share in RAM for the same placement moves between runs. For (b), rust-1 got 0.74% here and 1.97% in H2, and the matrix prompt 5.10% here and 3.48% in H2. The generated text is not saved, so I cannot say how much it differed.

## 5. More weights in RAM and larger chunks (matrix q8 32K; `raw/hostgb/`, `raw/pt/`)

| setting | log lines | prompt (runs) | mean | generation (runs) | mean |
|---|---|---|---|---|---|
| (a) copy, `INKWELL_HOST_GB=3.20` | 926 experts (179 in loops), **3.86 GiB**; 2 x 354 MB of staging buffers | 1011.9 / 1012.2 / 1011.1 | **1011.8** | 29.50 / 29.16 / 29.00 | **29.22** |
| (b) no copy, `INKWELL_HOST_GB=3.20` | 768 experts (136 in loops), 3.20 GiB | 480.5 / 480.1 / 479.3 | **480.0** | 36.74 / 33.60 / 33.64 | **34.66** |
| H2, `INKWELL_HOST_GB=3.20` | 768 experts, 3.20 GiB | | 481.7 | | 33.42 |
| v0.6, `INKWELL_HOST_GB=3.20` | | | 522.4 | | 32.0 |
| (a) copy, `INKWELL_PT=1024`, 1 run | 560 experts (120 in loops), 2.34 GiB; 2 x 287 MB; prefill chunk 1024 | 1705.8 | | 38.51 | |

- **INKWELL_HOST_GB counts the buffers on top.** With the copy it puts 3.86 GiB in RAM, not 3.20, because the two buffers are added to the forced amount. So (a) and (b) do not have the same weights in RAM. That explains part of the drop in generation (29.2 against 34.7).
- **At 3.2 GiB, prompt reading doubles** (1012 against 480) and is +94% over v0.6.
- **INKWELL_PT=1024 with the copy:** 1706 tok/s of prompt reading, faster than the all-VRAM hybrid A (1447). Generation drops to 38.5 because 2.34 GiB end up in RAM.

## Reading
- **The copy makes prompt reading much faster:**
  - +54% at 32K in matrix;
  - +42–60% on real requests;
  - ×2.1 with 3.2 GiB in RAM;
  - 1706 tok/s with 1024-token chunks.
  - The weights and the computation do not change: NO_SPLITK is identical.
- **The price is generation.** The 2 × 269 MB of buffers push 120 more experts into RAM. On real requests generation falls from about 65 to about 60 tok/s, still +23–28% over v0.6.
- **Possible ways to recover generation (not measured):**
  - smaller buffers, for example copying in pieces of a fixed size instead of a whole layer;
  - allocating the buffers only while a prompt is read;
  - counting the buffers so that `INKWELL_HOST_GB` keeps its meaning.
- **Generation scattered more in this session than in H/H2** (up to ±6% within a setting). The desktop held 1.3–1.5 GB of VRAM.

## Files
- `raw/`:
  - `bw/` (profile);
  - `ppl/`, `matrix/`, `hostgb/`, `pt/` (`*.cmd`, `*.out`, `*.err`);
  - `serve/` (server logs, `speed_*.json`, `share_*.json` without the answer texts);
  - `run1.log`;
  - nvidia-smi before and after.
- `scripts/`: i_lib.sh, i_run.sh, diag_speed.py, diag_share.py, matrix_text.py (paths of the measuring machine).

## I2: smaller copy buffers (`INKWELL_STAGE_MB`, commit d7736bc), 2026-12-09
- **What changes:** commit d7736bc caps each of the two copy buffers at N MB. For each layer only the first cold experts that fit are copied; the others are still read over PCIe. This leaves more VRAM for the experts.
- **Binary:** rebuilt in `F:\claude\b-stage`, md5 d93d4d1413d7096a64994721ad31ac15.
- **Commands:** the same as in I.
- **VRAM held by the desktop:** 1,317–1,496 MiB before the runs. No games or other engines were running.
- **Exit codes:** all matrix and ppl runs ended with exit=0. Raw files are in `raw/i2/`.

### Matrix q8 32K (3 runs; the default 1 run)

| INKWELL_STAGE_MB | log lines | prompt (runs) | mean | generation (runs) | mean |
|---|---|---|---|---|---|
| 32 | 348 experts (39 in loops), 1.45 GiB; 2 x 31 MB | 981.4 / 983.9 / 983.6 | 983.0 | 46.60 / 46.26 / 46.46 | 46.44 |
| 64 | 362 (41), 1.51 GiB; 2 x 63 MB | 1086.5 / 1085.5 / 1085.7 | 1085.9 | 46.46 / 46.30 / 46.30 | 46.35 |
| **128** | 392 (52), 1.64 GiB; 2 x 130 MB | 1256.4 / 1258.7 / 1258.8 | **1258.0** | 44.99 / 45.02 / 49.40 | 46.47 |
| no cap (default, 1 run) | 454 (61), 1.89 GiB; 2 x 269 MB | 1297.7 | | 41.92 | |
| I: no cap (3 runs) | 454, 1.89 GiB | | 1296.8 | | 44.22 |
| I: no copy (3 runs) | 334, 1.39 GiB | | 840.5 | | 47.92 |

### Real requests (server 32K q8, 2 runs each; `raw/i2/serve/`)

| setting | rust-1: prompt / gen | corso-1: prompt / gen | share in RAM: matrix prompt / rust-1 / corso-1 |
|---|---|---|---|
| STAGE_MB 64 | 1061.7 / 65.86, 1061.1 / 62.69 | 1044.1 / 63.66, 1042.3 / 64.53 | 5.16% / 1.79% / 1.40% |
| **STAGE_MB 128** | **1219.6 / 67.24, 1219.9 / 62.17** | **1214.3 / 62.91, 1215.1 / 62.46** | 5.52% / 1.01% / 1.70% |
| I: no cap | 1222.1 / 58.58, 1217.6 / 59.62 | 1225.3 / 61.90, 1221.8 / 61.37 | 6.53% / 2.47% / 1.94% |
| I: no copy | 857.1 / 67.74, 860.0 / 63.94 | 765.6 / 65.49, 766.9 / 65.37 | 5.10% / 0.74% / 1.43% |

- **With 128 MB, prompt reading is the same as with no cap** (1214–1220 against 1218–1225): +42% on rust-1 and +59% on corso-1 against no copy.
- **Generation with 128 MB:**
  - rust-1: 64.7 on average, against 65.8 with no copy (−2%) and 59.1 with no cap.
  - corso-1: 62.7, against 65.4 with no copy (−4%) and 61.6 with no cap.
  - The two runs of rust-1 differ by 5 tok/s (67.2 / 62.2), so the gap from no copy is within the scatter.
- **64 MB** reads 13–15% slower than 128 MB and does not generate faster.

### STAGE_MB 128: quality and larger chunks
- **ppl, INKWELL_NO_SPLITK=1, q8:** top-1 0.9720, ΔNLL +0.00103, per-segment agreement 0.9690 0.9768 0.9783 0.9800 0.9902 0.9138 0.9800 0.9880. That is identical to I, with and without the copy.
- **INKWELL_PT=1024, 1 run:**
  - Placement: 490 experts (106 in loops), 2.04 GiB, 2 x 130 MB.
  - Speed: **1528.6** prompt and 40.69 generation.
  - With no cap it was 1705.8 / 38.51 (I).

### Reading (I2)
- **128 MB per buffer is the best compromise measured.**
  - Prompt reading keeps almost all of the gain of the copy: 97% in matrix (1258 against 1297), and equal on real requests.
  - It moves 0.25 GiB less to RAM than no cap.
  - On real requests generation loses 2–4% against no copy, instead of 6–12%.
- I would make 128 the default. Values between 128 and no cap (e.g. 192) were not measured.

## How to reproduce
Model files and revisions: `../2026-12-09_v0.7-release/models.md`. Corpus: `bench/bench.ps1 corpus`. Quality reference, once:
`bench/bench.ps1 ref -ModelRef <UD-Q8_K_XL.gguf>`. Build Inkwell at the commit named in each section.

```bash
export INKWELL_CORPUS=bench/corpus/llama.cpp
inkwell matrix <NVFP4.gguf> q8 32768 bench
INKWELL_NO_SPLITK=1 inkwell ppl --model <NVFP4.gguf> --corpus bench/corpus/llama.cpp --n 32768 --kv q8 --ref bench/corpus/ref_q8xl_32k.bin
inkwell serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python ../2026-12-09_v0.7-release/public/scripts/replay.py http://127.0.0.1:8099 inkwell out.jsonl 2 "../2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl#rust-1"
```
The variants are the same commands with the variables given in the tables in front (`INKWELL_NO_STAGE_EXPERTS`,
`INKWELL_STAGE_MB`, `INKWELL_HOST_GB`, `INKWELL_PT`). corso-1 is a private text and
cannot be repeated by others. The measurements here asked for 500 answer tokens through `/api/chat`; `replay.py` asks for 512
through `/v1/chat/completions`.

The scripts in `scripts/` are the record of what ran on the measurement PC and keep its fixed paths. To run them elsewhere
replace: `F:/claude/b-*/release/inkwell.exe` (the binary), `F:/GitHub/Inference/models/...` and `F:/Claude/Unsloth/hub/...`
(the model files), `F:/GitHub/Inference-bench` (a clone of this repository where `bench/bench.ps1 corpus` has been run),
`F:/claude/v07pre/...` (a working folder) and the Python path. The commands below need none of them.
