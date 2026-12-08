# Experts in RAM chosen by frequency (v0.7 candidate), 2026-12-08

Measured binary: commit 4341100 of `perf/hot-experts-vram` plus the profile committed here (the binary embeds it). The later commits 14a5648 and 5f1533d only change the `host_weights_gib` count of `matrix` and the telemetry of whole tensors. In the text, "measure F" and "measure G" are the earlier v0.7 preparation measurements: F counted the experts used by 48 real requests, G tried hybrid NVFP4/IQ3 files.

## Conditions
- **Code:** branch `perf/hot-experts-vram`, commit 4341100 ("Experts in RAM chosen by how often they are picked"), checked out as a detached worktree in `F:\claude\wt-hot`. The checkout in `F:\GitHub\Inference` (perf/attention) was not touched.
- **Profile:** I replaced only `profiles/inkling-2-mini-experts.json` in the worktree (uncommitted change; the same file is committed with this folder as `profiles/inkling-2-mini-experts.json`).
- **Binary:** `cargo build --release` with `CARGO_TARGET_DIR=F:\claude\b-hot`, giving `F:\claude\b-hot\release\inkwell.exe`.
  - md5 a0a60eaa357206335cc6d59b4985df84.
  - Version 0.6.0 in Cargo.toml.
  - The profile is embedded in it (`include_str!`).
  - The v0.6 binary (`F:\claude\v06doc\target\release\inkwell.exe`) was not overwritten.
- **Profile used:** all 48 requests of measure F, 8 tasks × 6: rust, cuda, typescript, corso, analisi-documento, dati-finanza, inglese-tecnico, strumenti. The data is from Inkwell v0.6.0 in precise mode (NVFP4) at temperature 0.
  - **Counts:** generation only (`total_decode`, after − before, 48 visits × 128).
  - **Conversion:** `scripts/f_to_snapshots.py` turns each F request into a telemetry-shaped snapshot (not published: 48 files, 1.3 MB, rebuilt by the script). It takes `model.visits` from measure E's telemetry and puts the request's counts in `routing.request_decode`.
  - **Build:** then the branch tool, `python tools/expert_profile.py --key request_decode -o profiles/inkling-2-mini-experts.json <snapshots>/*.json`. It adds the 3 visits of the looped layers and scales each request to the same total.
  - **Result:** 24 × 128 values summing to 1,000,000 ppm, with one expert at 0.
- **Mode:** precise, official NVFP4, KV q8, 32K. The commands and files are the same as in measure G (`scripts/h_lib.sh` is `g_lib.sh` of measure G with only the binary and the output folder changed).
  - **Speed:** `INKWELL_CORPUS=bench/corpus/llama.cpp [env] inkwell.exe matrix <NVFP4> q8 32768 bench`, run from `F:\GitHub\Inference-bench`.
  - **Quality:** `inkwell.exe ppl --model <NVFP4> --corpus bench/corpus/llama.cpp --n 32768 --kv <f16|q8> --ref bench/corpus/ref_q8xl_32k.bin`.
  - Each run has a `*.cmd` file (exact command, VRAM before, exit code), plus `*.out` and `*.err`. All runs ended with exit=0.
- **VRAM used by the desktop before the runs:** 1,447 MiB at the start (`nvidia_smi_before.txt`), 1,383–1,447 MiB during runs a–e.
  - Later it dropped to 535–633 MiB, for the runs `off/prof_host0.36`, `0.72`, `reversed`, `prof_host0.36_run2` and the server diagnostics.
  - The engine saw 14.81 GiB of free VRAM in every run.
- **Other programs:** I found no Fortnite or Epic process and no other inkwell, llama-server or Ollama process, so I closed nothing. One process ran at a time (`waitfree`).
- **Standby:** the keepawake script of measure G (SetThreadExecutionState) ran for the whole session. powercfg was not touched.
- **Repository:** no commit, push, merge or tag.

## a) and b) Speed: profile off and built-in profile (matrix q8 32K, 3 runs)

| binary / setting | "weights in RAM (PCIe)" line | prompt tok/s (runs) | mean | generation tok/s (runs) | mean |
|---|---|---|---|---|---|
| v0.6.0 (measure G, step 4) | 4 expert tensors, 1.42 GiB | 816.7 / 818.0 / 819.3 | 818.0 | 44.96 / 45.00 / 45.00 | 45.0 |
| **a)** new binary, `INKWELL_EXPERT_PROFILE=off` | 4 expert tensors, 1.42 GiB | 809.3 / 814.4 / 812.4 | **812.0** | 44.88 / 44.93 / 44.93 | **44.91** |
| **b)** new binary, built-in profile | **334 least used experts (profile: built-in), 1.39 GiB** | 768.5 / 767.9 / 768.7 | **768.4** | 48.20 / 48.42 / 48.29 | **48.30** |

- **a)** reproduces v0.6 (−0.7% prompt, −0.2% generation).
- **b)**, against a):
  - Generation +7.5%, far below the ~62 tok/s estimate.
  - Prompt reading −5.4%.

## c) Quality with INKWELL_NO_SPLITK=1 (f16, 1 run each)

| setting | weights in RAM in `ppl` | top-1 | ΔNLL | per-segment agreement |
|---|---|---|---|---|
| v0.6.0 (measure G, step 0, 2 runs) | 4 tensors | 0.9732 | +0.00125 | 0.9731 0.9775 0.9802 0.9795 0.9910 0.9133 0.9834 0.9873 |
| a) profile off | 6 expert tensors, 2.14 GiB | 0.9732 | +0.00125 | identical |
| b) profile | 450 least used experts, 1.88 GiB | 0.9732 | +0.00125 | identical |

- The whole stdout of both runs equals v0.6's, digit for digit, except the speed lines: ppl 2.7241, mean nll 1.00215, ppl per segment, agreement per segment.
- So the split experts and the address table do not change the computation.

## d) Quality, normal ppl (without NO_SPLITK), built-in profile, 3 runs

| KV | top-1 (runs) | ΔNLL (runs) | v0.6 for comparison (measure G, step 0) |
|---|---|---|---|
| f16 | 0.9732 / 0.9732 / 0.9725 | +0.00151 / +0.00109 / +0.00116 | 0.9728–0.9734, +0.00178 to +0.00208 |
| q8 | 0.9733 / 0.9728 / 0.9724 | +0.00118 / +0.00127 / +0.00142 | 0.9728–0.9736, +0.00049 to +0.00155 |

- Within the noise of v0.6.
- In ppl the profile places 450 experts (1.88 GiB) with f16 and 334 (1.39 GiB) with q8.

## e) Speed with more weights in RAM (INKWELL_HOST_GB), matrix q8 32K

| INKWELL_HOST_GB | profile: line | profile: prompt / gen (runs) | profile off (new binary, 1 run) | v0.6 line (from the brief) |
|---|---|---|---|---|
| 2.14 | 514 experts, 2.14 GiB | 591.4/39.59, 591.9/39.54, 591.5/39.53, **mean 591.6 / 39.55** | 7 tensors, 2.49 GiB: 603.9 / 36.16 | 663.1 / 38.7 |
| 3.20 | 768 experts, 3.20 GiB | 441.3/31.91, 441.1/31.97, 442.0/31.70, **mean 441.5 / 31.86** | 9 tensors, 3.20 GiB: 517.5 / 32.00 | 522.4 / 32.0 |

- **At 2.14 GiB:** profile-off placed 2.49 GiB, not 2.14, because of whole-tensor granularity. The v0.6 line (663.1/38.7) is from v0.6 with its own placement. Against it, the profile gains +2% in generation and loses −11% in prompt reading.
- **At 3.20 GiB:** the generation gain disappears and prompt reading is −15%.

### Extra points (1 run each; outside the brief)

| INKWELL_HOST_GB | profile | profile off |
|---|---|---|
| 0.36 | 87 experts, 0.36 GiB: run 1 356.4 / 56.37 (desktop 1,407 MiB); run 2 **1254.2 / 63.45** (desktop 633 MiB) | 2 tensors, 0.71 GiB: 1044.1 / 53.54 |
| 0.72 | 173 experts, 0.72 GiB: **1055.7 / 58.17** | 3 tensors, 1.07 GiB: 920.1 / 48.91 |

- At 0.36 GiB the engine reports 0.49 GiB of VRAM left free. With the desktop at 1.4 GB, run 1 was much slower in prompt reading (356 tok/s), most likely because VRAM was overcommitted. Run 2 had the desktop at 633 MiB. This point depends on the desktop's VRAM, so I do not count it.

## Diagnostics (outside the brief, asked by the coordinator after the first numbers)

### Profile in reverse (most used experts in RAM), matrix q8 32K, 2 runs
- `INKWELL_EXPERT_PROFILE=raw/reversed-profile.json` gives 334 experts, 1.39 GiB, the same bytes as b).
- Result: **365.4 / 23.45 and 365.2 / 23.97** (prompt / generation), against 768 / 48.3 for b).
- **The choice by frequency does work.** Speed depends on which experts are in RAM, not only on how many bytes.

### Share of the generation picks that fall on experts in RAM (server, telemetry)
- **Server:** the new binary, `serve --mode precise --kv q8 --ctx-precise 33792`, with the same placement as matrix:
  - with the profile, "334 least used experts, 1.39 GiB";
  - with off, "4 expert tensors, 1.42 GiB".
- **Script:** `scripts/diag_share.py`. Before each request it resets the console. After it, it reads `routing.request_decode`, `model.visits`, `model.host_experts` and `model.expert_bytes`. Output in `raw/g_diag/serve/share_*.json` (the first 300 characters of each answer are left out here).
- **Prompt of matrix:** rebuilt with `scripts/matrix_text.py` (same walk and headers as `eval::corpus`).
  - It is the first 32,768 tokens of `bench/corpus/llama.cpp`, as plain text with no chat template: AGENTS.md, CLAUDE.md, CONTRIBUTING.md, README.md, SECURITY.md, then convert_hf_to_gguf.py, convert_hf_to_gguf_update.py, convert_llama_ggml_to_gguf.py and part of convert_lora_to_gguf.py.
  - That is 97,453 characters, cut to 32,768 tokens with count_tokens.
  - matrix then generates 128 greedy tokens that **continue Python code** (no thinking, no chat).
  - On the server I sent it with `/api/generate` `raw:true`, temperature 0, 129 tokens.
- **Real requests:** rust-1 and corso-1 of measure F (same messages, temperature 0, 500 tokens).

| request | share in RAM, profile | PCIe per token, profile (MiB) | share in RAM, whole layers (0.6) |
|---|---|---|---|
| matrix prompt (continuing Python code) | **4.42%** | 72.5 | 8.33% (layers 0, 1, 18, 19); about 90.9 MiB/token real (gate_up only, see note) |
| rust-1 (F) | **0.56%** | 9.2 | 8.33%, about 90.9 MiB/token |
| corso-1 (F) | **1.21%** | 19.8 | 8.33%, about 90.9 MiB/token |

- **Expected:** the profile expects about 1% (measure F: 1.01% on average for all requests but the request itself).
- **On matrix the share is 4×:** generation that continues raw source code routes differently from chat requests, and PCIe traffic per token falls only 20% (72.5 against ~91 MiB). That explains the +7.5%.
- **On real requests the traffic is 5–10× lower.**
- **Note on off mode:** the 4 tensors in RAM are in layers 0, 1, 18 and 19. By size they are the 4 `ffn_gate_up_exps` (1.42 GiB / 4 = 0.355 GiB = 2.85 MiB per expert = 2/3 of the 4,478,976 bytes of one expert); only that combination adds up to 1.42 GiB. But telemetry marks the **whole** layer in `host_experts` and counts gate+up+down (4.27 MiB) in its pcie_bytes. It reports 136.7 MiB/token where the real figure is about 90.9. This is a second telemetry bug, besides `host_weights_gib`.

### Speed on real requests (server, Ollama `/api/chat`, eval_count / eval_duration, 2 runs)
- Script `scripts/diag_speed.py`, output in `raw/g_diag/serve/speed_*.json`. Context 2–4K, KV q8, server with 32K.

| request | profile: prompt / gen tok/s (run 1, run 2) | off (0.6 placement): prompt / gen | generation gain |
|---|---|---|---|
| rust-1 (3,640 prompt tokens) | 809.7 / **69.52**, 809.5 / **66.02** | 803.3 / 48.10, 803.3 / 48.10 | **+37 to +45%** |
| corso-1 (2,124) | 677.7 / **65.36**, 680.2 / **65.68** | 771.8 / 48.23, 770.8 / 48.23 | **+36%** |

- **On real requests the profile gives what F predicted:** 65–70 tok/s in generation, near the 66.8 of the fully-in-VRAM hybrid A, against 48 for the 0.6 placement.
- **Prompt reading:** equal on rust-1 and −12% on corso-1.

## Reading
- **The weights are the same.** ppl with NO_SPLITK is identical to v0.6, and normal ppl is within the noise.
- **matrix underestimates the gain.** Its generation continues raw Python code, which puts 4.4% of the picks on the cold experts (against ~1% expected). On F's real requests, the cold share is 0.56–1.21% and generation goes from 48 to 65–70 tok/s.
- **The benchmark for v0.7 needs another prompt.** The 818/45.0 of the README (matrix) and the speed of real use no longer move together. matrix shows +7.5% where real requests show +36–45%.
  - Option 1: a chat-style generation test.
  - Option 2: a second profile built from matrix-like text, if code continuation matters.
- **Prompt reading gets worse with the profile:**
  - −5% at 1.39 GiB;
  - −11% against v0.6 at 2.14 GiB;
  - −15% at 3.20 GiB;
  - −12% on corso-1.
  - In prefill almost every expert is used in every chunk, so the PCIe volume stays the same. The extra cost probably comes from the scattered host blocks (one per tensor in all 24 layers, instead of 4 contiguous tensors) or from the address table. I did not profile this per kernel: the share diagnostic explained generation, which was the question to settle.
- **With a lot in RAM (3.2 GiB, long contexts) the profile no longer helps generation** (31.9 against 32.0) and costs 15% in prompt reading. For the 128K+ contexts a mixed rule may be better: profile up to about 1.5–2 GiB, whole layers beyond that. This is a hypothesis, not measured.

## Bugs found during the measurement
1. **`matrix` JSON `host_weights_gib`** (`gpu.rs:1311`, `host_weight_bytes`) counts only whole tensors plus the token embedding. With the profile it gives 0.458 GiB instead of about 1.85 GiB. Fixed afterwards in 14a5648 (not part of the measured binary).
2. **Telemetry with whole tensors** (profile off, `gpu.rs` `host_experts`): when only `ffn_gate_up_exps` of a layer is in RAM, the whole layer is marked, and `pcie_bytes` / `pcie_per_token_expected` count the full expert size (+50%). Fixed afterwards in 5f1533d (not part of the measured binary).

## Files
- `raw/`: one folder per step (`a_off`, `b_prof`, `c_nosplitk`, `d_ppl`, `e_hostgb`, `g_diag`, `g_diag/serve`). Each run has `*.cmd` (exact command, VRAM before, exit code), `*.out` and `*.err`. Also `run1.log`, `run2.log`, nvidia-smi before and after, and `reversed-profile.json`.
- `scripts/`: f_to_snapshots.py (F counts to telemetry snapshots), h_lib.sh, h_run.sh, h_run2.sh, matrix_text.py, diag_share.py, diag_speed.py. Paths are those of the measuring machine.
- Not published: the per-request data of measure F (prompts from local files) and the rebuilt matrix prompt (llama.cpp sources, rebuilt by `matrix_text.py`).
