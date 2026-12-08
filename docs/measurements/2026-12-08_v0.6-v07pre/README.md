# Preliminary measurements for v0.7, made with Inkwell v0.6.0 (2026-12-08)

These measurements were made to decide where the v0.7 work starts. They measure the released engine; no engine code
changed. Each folder has `results.md` (median and range of the repeats, anomalies), the exact commands (`*.cmd`: command,
VRAM held by other programs before the run, exit code), the full logs (`*.out`, `*.err`) and `env.json`.

## Common conditions
- **Machine:** AMD Ryzen 5 3600, 48 GB RAM, RTX 5060 Ti 16 GB (driver 621.47), Windows 11 Pro.
- **Binary:** Inkwell v0.6.0 (tag v0.6.0 = commit f6434e10e0406f792929f3336e4bfe6f78a13b3a, engine 20d3f0e), built from the tag, md5 50231bb042a0fbedf54ded0495cfea33. It is the same binary as `2026-12-05_v0.6`.
- **One heavy GPU process at a time:** before each run no other inkwell, inkling, llama-server or Ollama ran. Ollama was not running.
- **VRAM held by other programs** (desktop apps), recorded before every run: 1,415–1,865 MiB, above the 1.5 GB target. For G, Fortnite and the Epic Games Launcher were closed first (6.6 GB of VRAM with the game open). In every run the engine saw 14.81 GiB of free VRAM.
- **Standby:** the PC was kept awake by a process calling `SetThreadExecutionState`. The power settings were not changed.
- **Weights:**
  - Precise mode: `Inkling-2-Mini-official-NVFP4.gguf`.
  - Fast mode: Unsloth `Inkling-2-Mini-UD-IQ3_XXS.gguf`.
- **Corpus** (A, B, G): the llama.cpp v1.1.0 sources (`bench/`). Quality reference: UD-Q8_K_XL with f16 KV (`bench/corpus/ref_q8xl_32k.bin`).

| | measurement | folder |
|---|---|---|
| A | ceiling of the precise mode: speed with 1.42, 2.14, 3.20, 4.27 GiB of experts in RAM (`INKWELL_HOST_GB`) | [A-host-gb](A-host-gb/results.md) |
| B | prefill chunk of the precise mode (`INKWELL_PT` 1024, 2048) | [B-prefill-chunk](B-prefill-chunk/results.md) |
| C | prompt lookup decoding (`specbench`) on two source files, fast mode | [C-specbench](C-specbench/results.md) |
| D | special tokens (token_type 3/4) of the UD-IQ3_XXS file | [D-special-tokens](D-special-tokens/results.md) |
| E | expert usage of one request from the console telemetry, and the tail shares | [E-expert-usage](E-expert-usage/results.md), [tail_summary.md](E-expert-usage/tail_summary.md) |
| F | expert usage over 8 tasks, 48 requests: is one profile of "cold" experts enough? | [F-tasks](F-tasks/results.md) |
| G | "hybrid" file: NVFP4 with the experts of some layers taken from UD-IQ3_XXS, three variants, quality and speed | [G-hybrid](G-hybrid/results.md) |

The scripts are in [scripts/](scripts/):
- `run_ab.sh`, `run_c.sh`, `run_e.py`, `run_f.py` and `g_*.sh` run the measurements.
- `tokentypes.py` counts the special tokens; `tail_share.py`, `analyze_f.py` and `g_summary.py` do the analysis.
- `make_hybrid.py` and `hybrid_table.py` build the hybrid file.
- `build_prompts.py` builds the prompts of F.

## Estimates (calculations, not measurements)
- **Ceiling with 0 GiB in RAM, about 66.8 tok/s** (precise mode, KV q8, 32K).
  - **Inputs:** the four generation speeds of A (45.1, 38.7, 32.0 and 27.3 tok/s with 1.42, 2.14, 3.20 and 4.27 GiB in RAM).
  - **Fit:** least squares on the time per token, `t(h) = a + b·h`, with a = 14.98 ms and b = 5.08 ms per GiB. The residuals are under 0.04 ms.
  - **Result:** 1/a = 66.8 tok/s. G later measured hybrid A, with every weight in VRAM, at 66.80 tok/s (fewer expert bytes, not the same weights).
- **About 61 tok/s with the experts in RAM chosen by frequency** (precise mode, KV q8, 32K, same RAM as today).
  - **Model:** the PCIe cost per token is proportional to the expert bytes read over PCIe per token: `t = a + (t0 − a)·s/(s0·f)`.
  - **Inputs:**
    - t0 = 1/45.1 s is today's time per token (4 expert tensors in RAM).
    - s0 = 4/48 is today's share of expert choices on weights in RAM. Assumption: the 4 tensors are the gate_up tensors of 4 layers outside the loop, each visited once out of 48 visits.
    - f = 0.67: today a choice on those layers reads only the gate_up tensor over PCIe, 364.5 of 546.7 MiB per layer (`G-hybrid/tensor_table.md`). In whole-expert units today's share is s0·f = 5.6%.
    - s = 1.01% is the share measured in F for a cold set of 338 whole experts (11%, ≈1.41 GiB), reference "all other requests", generation. Each of these choices reads the whole expert.
  - **Result:** 61.4 tok/s. With the reading share (1.18%) it is 60.6; with the worst request (2.52%) it is 54.8.
  - **Not in the model:** the cost of reading single experts instead of whole tensors over PCIe, and any change in the engine's kernels.

## Limits of measurement F
- **The sample is small:** 8 categories × 6 requests. Claude chose the requests from local repositories to stand for everyday use; they are not a log of real use.
- **One run per request:** temperature 0, 500 tokens. The tool-call requests generated only 54–121 tokens.
- **One file only:** routing was measured on the NVFP4 file alone. The UD-IQ3_XXS file may route differently.
- **Private material:** two categories ("corso", "dati-finanza") used private course material. That material is not in this repository:
  - **Prompts:** `F-tasks/prompts_index.jsonl` keeps category, id, instruction and size, and the source file and lines only for the public sources (Inkwell v0.6.0, Inkpen).
  - **Requests:** `F-tasks/req/*.json` keep only the expert counts, usage and checks, with no prompt or answer text for any category.
  - **Script:** `scripts/build_prompts.py` has the private file lists removed, so it does not run as is.

## Not included (they stay on the measuring PC, `F:\claude\v07pre\`)
- **The GGUF files:** the hybrid `B_N10.gguf` (14.2 GB) is in `F:\GitHub\Inference\models\hybrid\`. The other hybrids can be rebuilt with `make_hybrid.py` and the layer lists in `G-hybrid/build/`.
- **`E/e_telemetry_final.json` (3.6 MB):** reduced here to `e_telemetry_routing.json`, which keeps model, memory, requests and routing and leaves out the per-token data and GPU sensors.
- **F:** `prompts.jsonl` (full prompts, which contain the private material), the answers, and `polls.json` (telemetry polled every second).
- **Failed attempts:** the first attempt of C failed on a wrong input path in my script; the error text is in its results.md. The pre-packaging assembly script is not included either.
