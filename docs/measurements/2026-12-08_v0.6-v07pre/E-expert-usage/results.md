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

## E. Expert usage (telemetry), precise mode

**Server command:** run from `F:\claude\v07pre\E`, port 8099 (8085 was free, I used 8099 anyway):

```
inkwell.exe serve --mode precise --port 8099 --model <UD-IQ3_XXS> --model-precise <NVFP4>
```

- The first attempt without `--model` failed: `Error: no model found: models/Inkling-2-Mini-UD-IQ3_XXS.gguf`. The server looks for the fast model even with `--mode precise`.
- Startup lines:
  - `weights in RAM (PCIe): 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 2.30 GiB)`
  - `KV … Mix(8192)`
  - `prefill chunk: 512 tokens`
  - `VRAM: 0.76 GiB free of 15.90 GiB`
  - `Precise mode ready in 36.8s (context 65536)`
- Defaults: KV mix, context 64K.

**Client:** `scripts\run_e.py`.
1. GET telemetry first, because routing is recorded only from the next request after the console opens.
2. POST `/v1/inkwell/console` `{"mode":"cumulative","reset":true}` → `{'delay_ms': 400, 'mode': 'cumulative'}`.
3. POST `/v1/chat/completions`: "Riscrivi questo file Rust aggiungendo commenti…" + kvdisk.rs, temperature 0, max_tokens 800, not streamed.
4. GET telemetry every second during generation (`E\e_polls.json`).
5. Final JSON in `E\e_telemetry_final.json`. Afterwards I closed the server.

**Request:**
- 3,629 prompt tokens, 800 generated (finish `length`).
- Prefill 696 tok/s, decode 43.98 tok/s, `traced: true`.

**The telemetry exposes the per-expert, per-layer counts:**
- `routing.total_prefill` and `total_decode`: 48 visits × 128 experts. The 48 visits are 24 layers, with the loop 6–17 run 3 times.
- k = 8. The totals check out:
  - prefill 3,629 × 48 × 8 = 1,393,536
  - decode 800 × 48 × 8 = 307,200
- Layers with experts in RAM (`host_expert_bytes` ≠ 0): 0, 1, 2, 18, 19.

**Summary per visit:** in `E\e_summary.txt`.

| | distinct experts used (out of 128), median (min–max) | share of top 8 | top 16 | top 32 |
|---|---|---|---|---|
| decode (800 tokens) | 120 (72–128) | 29.4% | 45.3% | 66.8% |
| prefill (3,629 tokens) | 124.5 (82–128) | 32.0% | 50.5% | 72.8% |

- **Most concentrated:** layer 17 (global attention, end of the loop).
  - Pass 0: decode uses 72 experts, top 8 = 72.9%, top 32 = 97.1%.
  - Pass 1: 88 experts, top 8 = 66.8%.
  - Pass 2: it spreads out again (118 experts, top 8 = 31.1%).
- **Least concentrated:** the early layers 0–5 use almost all 128 (top 8 = 16–30%).

**Anomaly (my script):** the `host_GiB` column of `e_summary.txt` shows 0.00 because `host_expert_bytes` is in bytes per single expert, not per layer. The "layers with experts in RAM" list is correct.

## Final state

- **Processes:** no inkwell, inkling, llama-server or Ollama process is running. VRAM is back to 1,752 MiB (desktop).
- **Standby:** the keep-awake process is closed and the power settings are unchanged (AC standby 900 s).
