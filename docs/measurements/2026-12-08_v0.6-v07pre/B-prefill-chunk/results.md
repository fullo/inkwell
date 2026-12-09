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

## B. Prefill chunks in precise mode (same command, no INKWELL_HOST_GB)

| INKWELL_PT | "prefill chunk" line | "weights in RAM (PCIe)" line | prompt tok/s | generation tok/s | VRAM (JSON) |
|---|---|---|---|---|---|
| (default, from A) | 512 tokens | 4 tensors, 1.42 GiB (KV+buf 2.15 GiB) | **809.8** (807.1–810.2) | **45.1** (45.0–45.3) | 15.25–15.49 GiB |
| 1024 | 1024 tokens | 6 expert tensors, 2.14 GiB (free 14.81, KV+buffers 2.56 GiB) | **860.8** (860.0–862.8) | **38.7** (38.7–38.7) | 15.05 GiB |
| 2048 | 2048 tokens | 8 expert tensors, 2.85 GiB (free 14.81, KV+buffers 3.39 GiB) | **856.0** (855.8–856.7) | **34.0** (34.0–34.0) | 15.17 GiB |

- On its own the default engine picks chunk 512, because 1024 or 2048 does not fit with every expert in VRAM. Forcing a larger chunk pushes more experts into RAM.
- **Same RAM, different chunk.** PT=1024 has the same RAM as HOST_GB=2 (2.14 GiB, 6 tensors) and the same generation (38.7). Its prompt speed is 860.8 against 663.1: chunk 1024 is +30% in prefill at equal RAM.
- **2048 against 1024:** no prefill gain (856 vs 861), because the 0.7 GiB more in RAM eats the gain. Generation drops to 34.0.
- **Against the default:** PT=1024 gives prefill +6% (861 vs 810) and generation −14% (38.7 vs 45.1).

## Final state

- **Processes:** no inkwell, inkling, llama-server or Ollama process is running. VRAM is back to 1,752 MiB (desktop).
- **Standby:** the keep-awake process is closed and the power settings are unchanged (AC standby 900 s).
