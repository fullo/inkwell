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

## C. Prompt lookup (speculative decoding), `specbench`, fast mode UD-IQ3_XXS

**Command:** run from `F:\claude\v07pre`:

```
inkwell.exe specbench <UD-IQ3_XXS.gguf> inputs/<file>.rs 0
```

- Temperature 0, max_draft 8 (default), 1,500 tokens.
- The prompt is built into specbench: "Riscrivi questo file sostituendo ogni commento con la sua traduzione in italiano…".
- Startup: KV F16, context 16384, prefill chunk 2048.

Full lines:

| file | run | line |
|---|---|---|
| kvdisk.rs | 1 | `max_draft 0: 1500 token in 19.95s = 75.2 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| kvdisk.rs | 1 | `max_draft 8: 1500 token in 38.91s = 38.5 tok/s \| verify 248 drafted 1958 accepted 921 (47%) steps 331` |
| kvdisk.rs | 2 | `max_draft 0: 1500 token in 19.93s = 75.2 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| kvdisk.rs | 2 | `max_draft 8: 1500 token in 43.55s = 34.4 tok/s \| verify 268 drafted 2134 accepted 747 (35%) steps 484` |
| kvdisk.rs | 3 | `max_draft 0: 1500 token in 19.94s = 75.2 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| kvdisk.rs | 3 | `max_draft 8: 1500 token in 44.13s = 34.0 tok/s \| verify 273 drafted 2175 accepted 766 (35%) steps 461` |
| loopguard.rs | 1 | `max_draft 0: 1500 token in 19.74s = 76.0 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| loopguard.rs | 1 | `max_draft 8: 1500 token in 34.77s = 43.1 tok/s \| verify 219 drafted 1744 accepted 956 (55%) steps 325` |
| loopguard.rs | 2 | `max_draft 0: 1500 token in 19.73s = 76.0 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| loopguard.rs | 2 | `max_draft 8: 1500 token in 38.44s = 39.0 tok/s \| verify 244 drafted 1934 accepted 890 (46%) steps 366` |
| loopguard.rs | 3 | `max_draft 0: 1500 token in 19.74s = 76.0 tok/s \| verify 0 drafted 0 accepted 0 (0%) steps 1499` |
| loopguard.rs | 3 | `max_draft 8: 1500 token in 35.14s = 42.7 tok/s \| verify 217 drafted 1726 accepted 894 (52%) steps 389` |

| file | max_draft 0 tok/s | max_draft 8 tok/s | accepted % (8) | "identical prefix" |
|---|---|---|---|---|
| kvdisk.rs | **75.2** (75.2–75.2) | **34.4** (34.0–38.5) | 35–47% | 10, 10, 29 / 1500 |
| loopguard.rs | **76.0** (76.0–76.0) | **42.7** (39.0–43.1) | 46–55% | 23, 33, 33 / 1500 |

**Anomalies:**
- Speculative decoding is **about 2× slower** than plain decoding on both files.
- At temperature 0 the speculative output diverges from the plain one after 10–33 tokens.
- The 3 speculative runs are not identical to each other: drafted and accepted change between runs, while the plain run is stable.
- All runs reach the 1,500-token cap. The output starts with the thinking block (`<|content_thinking|>` …), so most of the tokens are reasoning, not the copied file.

**First attempt failed:** the input path was wrong in my script ("The system cannot find the file specified", exit 1). I fixed it and reran. The failed logs are in `C\attempt0_failed\`.

## Final state

- **Processes:** no inkwell, inkling, llama-server or Ollama process is running. VRAM is back to 1,752 MiB (desktop).
- **Standby:** the keep-awake process is closed and the power settings are unchanged (AC standby 900 s).
