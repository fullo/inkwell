# Measure G: "hybrid" file (official NVFP4 + some UD-IQ3_XXS expert layers) against today's precise mode, 2026-12-08

## Conditions
- **Programs closed at the start** (authorized by Francesco): Fortnite (FortniteClient-Win64-Shipping, 6.8 GB of RAM, plus FortniteBootstrapper, FortniteLauncher, the EAC_EOS helper) and the Epic Games Launcher (EpicGamesLauncher, EpicWebHelper ×2, EpicOnlineServicesUserHelper ×2). List in `closed_processes_G.txt`.
  - Each got a window close first, then a forced stop.
  - The Claude app and system programs were not touched.
- **VRAM held by other programs:** 6,587 MiB with Fortnite open, 1,620 MiB after closing it. During the runs, before each run: 1,415–1,689 MiB, so slightly above 1.5 GB at times (desktop apps: Claude, WhatsApp, NVIDIA Overlay, Stream Deck and others). The free VRAM that the engine saw was 14.81 GiB in every run, the same as in the earlier measurements.
- **Other engines:** no other inkwell, inkling, llama-server or Ollama process ran. Each run waited until none was running.
- **Standby:** the same keepawake (SetThreadExecutionState) ran for the whole measurement, then closed. powercfg was not touched.
- **Binary:** Inkwell v0.6.0, `F:\claude\v06doc\target\release\inkwell.exe`, md5 50231bb042a0fbedf54ded0495cfea33.
- **Files:**
  - Precise: `F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf`.
  - Fast: UD-IQ3_XXS of the Unsloth cache.
  - Hybrids: `F:\GitHub\Inference\models\hybrid\`. `models/` is in `.gitignore` (`/models/`, checked with `git check-ignore`); `git status` shows nothing new.
- **Disk:** 777 GB free on F: at the start.
- **Repository:** untouched; no commit, push, merge or tag.
- **Commands** (exact command, VRAM before and exit code are in each `*.cmd`; full stdout/stderr in `*.out` and `*.err`). All run from `F:\GitHub\Inference-bench`.
  - **Quality:** `inkwell.exe ppl --model <gguf> --corpus bench/corpus/llama.cpp --n 32768 --kv <f16|q8> --ref bench/corpus/ref_q8xl_32k.bin [INKWELL_NO_SPLITK=1]`. Same as measurement 1 of v0.6 (reference UD-Q8_K_XL, f16 KV, first 32,768 tokens of the fixed corpus).
  - **Speed:** `INKWELL_CORPUS=bench/corpus/llama.cpp [INKWELL_PT=1024] inkwell.exe matrix <gguf> q8 <32768|131072> bench`, as in measurement A.
- **Scripts:**
  - `scripts\make_hybrid.py` builds a hybrid.
  - `scripts\hybrid_table.py` prints the tensor table (`tensor_table.md`).
  - `scripts\g_lib.sh`, `g_step0.sh`, `g_step34.sh` and `g_step3b.sh` run the measurements.
  - `scripts\g_summary.py` builds the tables (`summary_tables.md`, `all_runs.json`).

## Step 1: construction
- **What `make_hybrid.py` copies:**
  - From the NVFP4 file: the metadata verbatim and all tensors in the same order, byte for byte.
  - From the UD-IQ3_XXS file: the `*_exps.weight` tensors of the chosen layers, byte for byte, with their type.
  - Offsets are recomputed with the same alignment (32).
- **Check:** with no layer chosen, the output is **byte-identical** to the NVFP4 file (`cmp`).
- **Names and shapes** match for all 48 expert tensors.
- **Facts the table shows (`tensor_table.md`):**
  - **Layers 0–19:** in the UD-IQ3_XXS file `ffn_down_exps` is NVFP4 and byte-identical to the official one (md5 checked on layers 0, 9 and 19). Only `ffn_gate_up_exps` changes (IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS depending on the layer). The per-expert `.scale` tensors are equal in the two files, so they stay.
  - **Layers 20–23:** gate_up is IQ3_XXS and down is IQ4_NL (same size as NVFP4, so no saving on down). The UD-IQ3_XXS file has **no** `.scale` tensors for these layers, and the engine multiplies by a `.scale` tensor only when it exists (`gpu.rs`, `opt(... "ffn_gate_up_exps.scale")`). So for layers 20–23 the hybrid **drops** the NVFP4 `.scale` tensors. This goes beyond "copy only the _exps.weight", and is needed for the IQ3 weights to be read correctly.
  - **Saving per layer:** 197.4 MiB (layer 0, IQ2_XXS), 177.2 (layer 4, IQ2_XS), 156.9 (IQ2_S layers: 1–3, 5–8, 12, 18), 116.4 (IQ3_XXS layers: 9–11, 13–17, 19–23). All 24 layers: 3.22 GiB.

## Step 0: noise of the quality measurement (NVFP4)

| run | KV | top-1 | ΔNLL |
|---|---|---|---|
| 1 | f16 | 0.9734 | +0.00207 |
| 2 | f16 | 0.9728 | +0.00178 |
| 3 | f16 | 0.9734 | +0.00208 |
| 1 | q8 | 0.9733 | +0.00112 |
| 2 | q8 | 0.9736 | +0.00049 |
| 3 | q8 | 0.9728 | +0.00155 |
| 1 | f16, INKWELL_NO_SPLITK=1 | 0.9732 | +0.00125 |
| 2 | f16, INKWELL_NO_SPLITK=1 | 0.9732 | +0.00125 |

- These are all the digits that `ppl` prints.
- **Noise:** ΔNLL moves by up to 0.0011 between identical runs (q8: +0.00049 to +0.00155); top-1 moves by up to 0.08 points.
- **INKWELL_NO_SPLITK=1 makes the measurement repeatable.** The two runs are identical, the whole stdout too (ppl, mean nll 1.00215, per-segment values), except the speed. So each variant got one extra f16 run with NO_SPLITK.

## Step 2: minimum N (variant A, matrix KV q8 32K)

| N | layers | saving | "weights in RAM (PCIe)" line | prompt tok/s | gen tok/s |
|---|---|---|---|---|---|
| 0 (NVFP4) | – | – | 4 expert tensors, 1.42 GiB | 818.0 | 45.00 |
| 7 | 0-5, 18 | 1.132 GiB | 1 expert tensors, 0.36 GiB | 1206.8 | 59.20 |
| 8 | + 19 | 1.246 GiB | 1 expert tensors, 0.36 GiB | 1214.3 | 59.66 |
| 9 | + 20 | 1.360 GiB | 1 expert tensors, 0.36 GiB | 1209.4 | 59.66 |
| **10** | **+ 21** | **1.473 GiB** | **none** (all in VRAM, chunk 512) | **1448.1** | **66.82** |

- **N = 10.**
- **Failure:** my first N=7/N=8 build failed because of a path-quoting error in my shell line. Both outputs went to `models\hybrid$n.gguf`, and the probe said "Error: open ...A_N7.gguf ... The system cannot find the file specified." I deleted that file and rebuilt with correct paths. The table shows the correct runs.

## Step 3 and 4: the three variants with N = 10 and the references

- **A** "outside the loop": layers 0-5, 18-21. Saving 1.473 GiB.
- **B** "inside the loop": layers 6-15. Saving **1.295 GiB**: the loop layers are mostly IQ3_XXS with a smaller saving, so at the same N it does **not** fit.
- **C** "from the end": layers 23-18, 5-2. Saving **1.355 GiB**: it does not fit either.

### Quality (3 runs, median and range; + 1 run with NO_SPLITK)

| file | top-1 f16 | ΔNLL f16 | top-1 q8 | ΔNLL q8 | f16 NO_SPLITK (top-1 / ΔNLL) |
|---|---|---|---|---|---|
| NVFP4 (precise, today) | 97.34% (97.28-97.34) | +0.00207 (+0.00178 to +0.00208) | 97.33% (97.28-97.36) | +0.00112 (+0.00049 to +0.00155) | 97.32% / +0.00125 |
| hybrid A (0-5, 18-21) | 96.71% (96.64-96.75) | +0.00404 (+0.00345 to +0.00411) | 96.68% (96.63-96.69) | +0.00390 (+0.00303 to +0.00391) | 96.61% / +0.00414 |
| hybrid B (6-15, in the loop) | 96.47% (96.47-96.49) | **+0.00198** (+0.00182 to +0.00209) | 96.43% (96.38-96.48) | **+0.00214** (+0.00206 to +0.00241) | 96.50% / **+0.00185** |
| hybrid C (23-18, 5-2) | 96.70% (96.67-96.73) | +0.00401 (+0.00343 to +0.00498) | 96.68% (96.68-96.71) | +0.00401 (+0.00366 to +0.00436) | 96.65% / +0.00457 |
| UD-IQ3_XXS (fast) | 95.89% (95.83-95.98) | +0.00634 (+0.00587 to +0.00637) | 95.91% (95.89-95.98) | +0.00591 (+0.00588 to +0.00595) | 96.05% / +0.00588 |

### Speed (matrix KV q8, 3 runs, tokens/s, median and range)

| file | context / chunk | "weights in RAM (PCIe)" line | prompt | generation | VRAM (JSON) |
|---|---|---|---|---|---|
| NVFP4 (step 4) | 32K / 512 | 4 expert tensors, 1.42 GiB | 818.0 (816.7-819.3) | 45.00 (44.96-45.00) | 15.38 GiB |
| hybrid A | 32K / 512 | **none** | **1447.0** (1446.9-1448.9) | **66.80** (66.77-66.80) | 15.35 GiB |
| hybrid B | 32K / 512 | 1 expert tensors, 0.36 GiB | 1224.1 (1223.3-1225.2) | 60.25 (60.23-60.25) | 15.16 GiB |
| hybrid C | 32K / 512 | 1 expert tensors, 0.36 GiB | 1213.1 (1212.0-1213.2) | 59.68 (59.67-59.68) | 15.10 GiB |
| UD-IQ3_XXS (step 4) | 32K / 2048 | none | 1863.9 (1863.3-1865.6) | 68.57 (68.55-68.57) | 14.63 GiB |
| hybrid B, INKWELL_PT=1024 | 32K / 1024 | 2 expert tensors, 0.71 GiB | 1312.3 (1311.8-1313.5) | 54.36 (54.36-54.37) | |
| hybrid B | 128K / 512 | 5 expert tensors, 1.78 GiB (KV+buffers 3.74 GiB) | 658.4 (658.2-659.0) | 35.58 (35.58-35.58) | |
| hybrid A, INKWELL_PT=1024 | 32K / 1024 | 1 expert tensors, 0.36 GiB | 1486.9 (1485.7-1489.0) | 59.72 (59.65-59.73) | |
| hybrid A | 128K / 512 | 6 expert tensors, 1.64 GiB (KV+buffers 3.74 GiB) | 571.9 (571.6-572.2) | 36.43 (36.43-36.44) | |

- **Best quality:** I took variant **B**, which has the best ΔNLL. Its runs with INKWELL_PT=1024 and at 128K are in the table above.
- **Extra runs for A:** I also ran them for **A**, the fastest variant, the best on top-1, and the only one that fits at 32K. The brief asked only for the best; these are extra.
- **For comparison (v0.6, measurement 4-speed-modes):** NVFP4 KV q8 at 128K ran at 485 prompt and 28.0 generation.

## Reading
- **The hybrid does not keep the quality of the precise mode on both metrics.**
  - **A and C** sit about halfway between precise and fast on ΔNLL (+0.0040 against +0.0012–0.0021 and +0.0059–0.0063). On top-1 they lose 0.6 points against precise and gain 0.8 over fast.
  - **B** (experts of the loop layers) keeps the ΔNLL of the precise mode (+0.0019–0.0021, within the noise band of NVFP4) but loses the most on top-1 (96.47%, −0.85 points).
  - The two metrics disagree on B, and I cannot tell from these runs which one matters more. A second quality measure (for example measurement 2 of v0.6, or KL against the reference) would settle it.
- **Speed:**
  - **A** is fully in VRAM at 32K: 66.8 generation and 1,447 prompt (+48% and +77% over today's precise mode). That is almost the fast mode (68.6), at a quality between the two.
  - **B and C** keep one tensor in RAM: 60.2 and 59.7 generation.
  - **At 128K** A and B both go back to RAM (1.6–1.8 GiB): 36.4 and 35.6 generation.
  - **INKWELL_PT=1024** is not worth it: one or two more tensors go to RAM and generation drops (A 59.7, B 54.4) for +3–7% prompt speed.
- **My decision for v0.7: start from the experts in RAM chosen by frequency, not from the hybrid file.**
  - The frequency route leaves the weights of the precise mode untouched: measure F says only about 1% of the choices would fall on the experts in RAM. Its estimated speed (about 62 tok/s, a calculation, not a measurement) is close to hybrid B and C.
  - The fastest hybrid (A) mostly turns the precise mode into a slightly better fast mode. B is the only hybrid that keeps ΔNLL, but it does not fit in VRAM at 32K and its top-1 drops.
  - **Keep the hybrid as a second track:** B (the file kept) to test further with a second quality metric, or combined with the frequency choice.

## Anomalies and limits
- **The noise band of ΔNLL** (about 0.001) is large compared with the differences between A and C. A and C are equal within noise.
- **Different free VRAM in ppl:** the quality runs (`ppl`) reserve more memory and some keep 1–2 tensors in RAM. Quality does not depend on where the weights are; the speed numbers come only from `matrix`.
- **Same N, different saving:** B and C at N=10 have smaller savings than A, so they do not fit at 32K. Their speed includes 0.36 GiB in RAM.
- **One corpus, one prompt length:** quality is measured only at 32K tokens on the code corpus (llama.cpp sources). Text tasks may behave differently, especially for B (the loop layers are used by every token three times).

## Files kept and removed
- **Kept:** `F:\GitHub\Inference\models\hybrid\B_N10.gguf` (14,200,528,576 bytes, md5 37c8b537c3742da46fcb67716b1104b6, layers 6-15 from UD-IQ3_XXS). It is the variant with the best ΔNLL.
- **Deleted:** A_N7, A_N8, A_N9, A_N10 and C_N10. Any of them can be rebuilt in about a minute: `python scripts\make_hybrid.py <NVFP4> <UD-IQ3_XXS> <out> <layers>`; the layer lists are in `G\build\*.txt`.
- **Final state:** no inkwell process is running and the keepawake is closed. VRAM is 1,443 MiB (desktop).


## All runs (from summary_tables.md)


| run | exit | VRAM others before (MiB) | weights in RAM line | chunk | top-1 | ΔNLL | prompt tok/s | gen tok/s | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|
| step0/nv_f16_nosplitk_run1 | 0 | 1415 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9732 | +0.00125 | | | |
| step0/nv_f16_nosplitk_run2 | 0 | 1415 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9732 | +0.00125 | | | |
| step0/nv_f16_run1 | 0 | 1689 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9734 | +0.00207 | | | |
| step0/nv_f16_run2 | 0 | 1562 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9728 | +0.00178 | | | |
| step0/nv_f16_run3 | 0 | 1562 | 6 expert tensors, 2.14 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9734 | +0.00208 | | | |
| step0/nv_q8_run1 | 0 | 1562 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9733 | +0.00112 | | | |
| step0/nv_q8_run2 | 0 | 1415 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9736 | +0.00049 | | | |
| step0/nv_q8_run3 | 0 | 1415 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9728 | +0.00155 | | | |
| step2/A_N10_probe | 0 | 1415 | none | 512 | | | 1448.1 | 66.82 | 15.31 |
| step2/A_N7_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1206.8 | 59.20 | 15.28 |
| step2/A_N8_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1214.3 | 59.66 | 15.19 |
| step2/A_N9_probe | 0 | 1415 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1209.4 | 59.66 | 15.06 |
| step3/A_N10/matrix_q8_128k_run1 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 571.9 | 36.44 | 15.28 |
| step3/A_N10/matrix_q8_128k_run2 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 571.6 | 36.43 | 15.28 |
| step3/A_N10/matrix_q8_128k_run3 | 0 | 1447 | 6 expert tensors, 1.64 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 572.2 | 36.43 | 15.28 |
| step3/A_N10/matrix_q8_32k_pt1024_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1489.0 | 59.65 | 15.41 |
| step3/A_N10/matrix_q8_32k_pt1024_run2 | 0 | 1447 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1485.7 | 59.72 | 15.41 |
| step3/A_N10/matrix_q8_32k_pt1024_run3 | 0 | 1447 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1486.9 | 59.73 | 15.41 |
| step3/A_N10/matrix_q8_32k_run1 | 0 | 1479 | none | 512 | | | 1448.9 | 66.77 | 15.35 |
| step3/A_N10/matrix_q8_32k_run2 | 0 | 1479 | none | 512 | | | 1446.9 | 66.80 | 15.35 |
| step3/A_N10/matrix_q8_32k_run3 | 0 | 1479 | none | 512 | | | 1447.0 | 66.80 | 15.35 |
| step3/A_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9661 | +0.00414 | | | |
| step3/A_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9675 | +0.00404 | | | |
| step3/A_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9664 | +0.00411 | | | |
| step3/A_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9671 | +0.00345 | | | |
| step3/A_N10/ppl_q8_run1 | 0 | 1479 | none | 512 | 0.9668 | +0.00303 | | | |
| step3/A_N10/ppl_q8_run2 | 0 | 1479 | none | 512 | 0.9663 | +0.00390 | | | |
| step3/A_N10/ppl_q8_run3 | 0 | 1479 | none | 512 | 0.9669 | +0.00391 | | | |
| step3/B_N10/matrix_q8_128k_run1 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 659.0 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_128k_run2 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 658.4 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_128k_run3 | 0 | 1479 | 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 3.74 GiB) | 512 | | | 658.2 | 35.58 | 15.31 |
| step3/B_N10/matrix_q8_32k_pt1024_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1313.5 | 54.36 | 15.22 |
| step3/B_N10/matrix_q8_32k_pt1024_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1312.3 | 54.36 | 15.22 |
| step3/B_N10/matrix_q8_32k_pt1024_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.56 GiB) | 1024 | | | 1311.8 | 54.37 | 15.22 |
| step3/B_N10/matrix_q8_32k_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1223.3 | 60.23 | 15.16 |
| step3/B_N10/matrix_q8_32k_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1224.1 | 60.25 | 15.16 |
| step3/B_N10/matrix_q8_32k_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1225.2 | 60.25 | 15.16 |
| step3/B_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9650 | +0.00185 | | | |
| step3/B_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9649 | +0.00198 | | | |
| step3/B_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9647 | +0.00182 | | | |
| step3/B_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9647 | +0.00209 | | | |
| step3/B_N10/ppl_q8_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9648 | +0.00241 | | | |
| step3/B_N10/ppl_q8_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9643 | +0.00206 | | | |
| step3/B_N10/ppl_q8_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9638 | +0.00214 | | | |
| step3/C_N10/matrix_q8_32k_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1212.0 | 59.67 | 15.10 |
| step3/C_N10/matrix_q8_32k_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1213.1 | 59.68 | 15.10 |
| step3/C_N10/matrix_q8_32k_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 1213.2 | 59.68 | 15.10 |
| step3/C_N10/ppl_f16_nosplitk_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9665 | +0.00457 | | | |
| step3/C_N10/ppl_f16_run1 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9670 | +0.00498 | | | |
| step3/C_N10/ppl_f16_run2 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9667 | +0.00401 | | | |
| step3/C_N10/ppl_f16_run3 | 0 | 1479 | 2 expert tensors, 0.71 GiB (free VRAM 14.81 GiB, KV+buffers 2.63 GiB) | 512 | 0.9673 | +0.00343 | | | |
| step3/C_N10/ppl_q8_run1 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9668 | +0.00401 | | | |
| step3/C_N10/ppl_q8_run2 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9668 | +0.00366 | | | |
| step3/C_N10/ppl_q8_run3 | 0 | 1479 | 1 expert tensors, 0.36 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | 0.9671 | +0.00436 | | | |
| step4/iq3_matrix_q8_32k_run1 | 0 | 1479 | none | 2048 | | | 1865.6 | 68.55 | 14.63 |
| step4/iq3_matrix_q8_32k_run2 | 0 | 1479 | none | 2048 | | | 1863.3 | 68.57 | 14.63 |
| step4/iq3_matrix_q8_32k_run3 | 0 | 1479 | none | 2048 | | | 1863.9 | 68.57 | 14.63 |
| step4/iq3_ppl_f16_nosplitk_run1 | 0 | 1479 | none | 2048 | 0.9605 | +0.00588 | | | |
| step4/iq3_ppl_f16_run1 | 0 | 1479 | none | 2048 | 0.9583 | +0.00634 | | | |
| step4/iq3_ppl_f16_run2 | 0 | 1479 | none | 2048 | 0.9589 | +0.00587 | | | |
| step4/iq3_ppl_f16_run3 | 0 | 1479 | none | 2048 | 0.9598 | +0.00637 | | | |
| step4/iq3_ppl_q8_run1 | 0 | 1479 | none | 2048 | 0.9589 | +0.00588 | | | |
| step4/iq3_ppl_q8_run2 | 0 | 1479 | none | 2048 | 0.9598 | +0.00595 | | | |
| step4/iq3_ppl_q8_run3 | 0 | 1479 | none | 2048 | 0.9591 | +0.00591 | | | |
| step4/nvfp4_matrix_q8_32k_run1 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 819.3 | 44.96 | 15.38 |
| step4/nvfp4_matrix_q8_32k_run2 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 816.7 | 45.00 | 15.38 |
| step4/nvfp4_matrix_q8_32k_run3 | 0 | 1479 | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | | | 818.0 | 45.00 | 15.38 |

