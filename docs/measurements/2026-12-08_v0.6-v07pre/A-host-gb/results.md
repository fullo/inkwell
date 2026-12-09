# Inkwell v0.7: preliminary measurements on the RTX 5060 Ti 16 GB, 2026-12-08

**Binary:** Inkwell v0.6.0, `F:\claude\v06doc\target\release\inkwell.exe`.
- md5 `50231bb042a0fbedf54ded0495cfea33`, the same as in the v0.6 measurements.
- Tag v0.6.0 = commit `f6434e10e0406f792929f3336e4bfe6f78a13b3a` (engine 20d3f0e).

**GPU:** RTX 5060 Ti, driver 621.47, 16,311 MiB.

**VRAM held by other programs before each run:** 1,594–1,865 MiB. That is **more than 1.5 GB** (desktop apps: Claude, WhatsApp, NVIDIA Overlay, Stream Deck, Armoury Crate and others). v0.6 had 1,254–1,264 MiB.

**Other engines:** before every run I checked that no other inkwell, inkling, llama-server or Ollama process was running. None was, and Ollama was not running.

**One heavy process at a time:** all runs were sequential.

**Models:**
- Precise mode: `F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf`.
- Fast mode: UD-IQ3_XXS. It is **not** in `models\` (that folder has only IQ2_XXS, Q4_K_XL and Q8_K_XL). I used `F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd72…\Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,663,309,504 bytes). It is the same file that `inkwell.json` in the repository points to.

**Input files for C and E:** I extracted them from the v0.6.0 tag into `inputs\`.
- `src\loopguard.rs` does not exist on the current branch `perf/attention`.
- `src\kvdisk.rs` is identical to the copy in the working tree.
- md5: kvdisk.rs `42edbb38…`, loopguard.rs `76966283…`.

**Standby:** I kept the PC awake with a background PowerShell process that called `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED)` (`scripts\keepawake.ps1`). No power setting was changed:
- The AC standby timeout was 900 s (0x384) before and is still 0x384 after (`powercfg_standby_before.txt`).
- At the end I removed the flag file. The process released the state and exited, and I checked that it no longer runs.

I did not change any code in the repository and made no commit, push, merge or tag. All raw files are in `F:\claude\v07pre\`: `env.json`, `scripts\`, and per run `*.cmd` (exact command, VRAM before, exit code), `*.out` and `*.err` (full stderr, UTF-8).

## A. Ceiling of precise mode (NVFP4, KV q8, 32K context, `matrix`)

**Command:** run from `F:\GitHub\Inference-bench`, the same as `bench.ps1 speed`:

```
INKWELL_CORPUS=bench/corpus/llama.cpp [INKWELL_HOST_GB=n] inkwell.exe matrix F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf q8 32768 bench
```

- Corpus: llama.cpp v1.1.0 at 1715275, clean.
- 3 runs each; values are median (min–max) in tokens/s.

| INKWELL_HOST_GB | "weights in RAM (PCIe)" line | chunk | prompt tok/s | generation tok/s | VRAM (JSON) |
|---|---|---|---|---|---|
| (none) | 4 expert tensors, 1.42 GiB (free VRAM 14.81 GiB, KV+buffers 2.15 GiB) | 512 | **809.8** (807.1–810.2) | **45.1** (45.0–45.3) | 15.25–15.49 GiB |
| 2 | 6 expert tensors, 2.14 GiB (free 14.81, KV+buf 2.15) | 512 | **663.1** (658.2–663.4) | **38.7** (38.7–38.7) | 14.64 GiB |
| 3 | 9 expert tensors, 3.20 GiB (free 14.81, KV+buf 2.15) | 512 | **522.4** (522.3–523.5) | **32.0** (32.0–32.1) | 13.54 GiB |
| 4 | 12 expert tensors, 4.27 GiB (free 14.81, KV+buf 2.15) | 512 | **429.6** (428.3–430.4) | **27.3** (27.3–27.4) | 12.68–12.77 GiB |

- **Reference:** the run without overrides matches v0.6, which measured 811 (811–812) prompt and 44.8 generation on the same line "4 expert tensors, 1.42 GiB".
- **Granularity:** INKWELL_HOST_GB=n puts *at least* n GiB in RAM, rounded up to whole tensors of about 0.36 GiB each (2 → 2.14, 3 → 3.20, 4 → 4.27).
- **Generation:** each extra GiB in RAM costs about 6–7 tok/s.
  - 1.42 → 2.14 GiB: −6.4
  - 2.14 → 3.20 GiB: −6.7
  - 3.20 → 4.27 GiB: −4.7
- **Prompt:** each extra GiB in RAM costs about 100–150 tok/s.

## Final state

- **Processes:** no inkwell, inkling, llama-server or Ollama process is running. VRAM is back to 1,752 MiB (desktop).
- **Standby:** the keep-awake process is closed and the power settings are unchanged (AC standby 900 s).
