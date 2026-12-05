# llama.cpp comparison data, 2026-12-02 to 2026-12-04

These are the raw files behind the llama.cpp numbers that the README and `docs/benchmark*.md` still quote and that
were **not measured again** for v0.6.0 (see `../2026-12-05_v0.6/`). They are copied here unchanged from the working
folders of those days. Nothing in this folder was re-run.

- **Model:** UD-IQ3_XXS, the same GGUF for both engines.
- **llama.cpp:** the Unsloth Studio build b12858 (35002c6ef), CUDA, flash attention on, all layers on the GPU.
- **Inkwell:** v0.5-era main (f71419f plus the bench corpus fix, merged as cb8b195) for the 2026-12-04 runs.
- **Machine:** Ryzen 5 3600, 48 GB RAM, RTX 5060 Ti 16 GB, driver 621.47, Windows 11.
- **Text:** the llama.cpp v1.1.0 sources (the fixed corpus of `bench/`), cut to length by `niah_both.py`.

## `2026-12-04/` — same-bit comparison (from `F:\claude\perf\samebit\`)

`results-2026-12-04.md` is the summary written on the day. The numbers the docs quote come from these files:

| quoted in the docs | value | file and line |
|---|---|---|
| llama.cpp q4_0, 256K, prompt / generation | 693 / 30.7 tokens/s | `niah_ll_q4_0.log`: the three `print_timing` lines of the 256K requests give 692.86 / 30.05, 364.66 / 30.66 and 201.30 / 30.71 tokens/s (`693 → 365 → 201`). The 30.7 is the generation of the third request; `llama-bench` (`speed_llama.jsonl`) gives 797 / 30.4 |
| llama.cpp 32K / 128K speed (`llama-bench`) | see the summary | `speed_llama.jsonl` (one JSON line per `llama-bench` run, with the full parameters) |
| resume after a restart, q8_0 / q4_0 | 16.1 / 16.5 s | `resume.jsonl`: server start 11.00 + restore 2.11 + answer 2.98 s (q8_0); 11.03 + 1.66 + 3.83 s (q4_0). Logs: `resume_ll_*.{1,2,3}.log` |
| full re-read without restore, q8_0 / q4_0 | 139.9 / 139.6 s | `resume.jsonl`, `restart_reread`: start 11.05 + 128.93 s; 11.02 + 128.59 s |
| first request, q8_0 / q4_0 | 131.5 / 130.6 s | `resume.jsonl`, `first` |
| slot save on disk, q8_0 / q4_0 | 2.66 / 1.42 GB | `resume.jsonl`, `save` |
| needle in a haystack, llama.cpp | q8_0 9/9 (32K-128K); q4_0 12/12 (32K-256K, 256K at 384 / 734 / 1311 s) | `niah.jsonl`, server logs `niah_ll_*.log`, run log `niah_run.log` |
| largest context, llama.cpp q8_0 | starts at 262,144 and 327,680, but "failed to fit params to free device memory", 5.9 tokens/s | `maxctx.jsonl`, `max_ll_q8_0_*.log` |

The Inkwell side of the same day (`speed_inkwell.jsonl`, `niah_ink_*.log`, `resume_ink_*.log`, `max_ink_*.log`) is
kept too, because the summary compares the two. Those Inkwell numbers are v0.5 and are superseded by
`../2026-12-05_v0.6/`.

Scripts: `run.sh` (first pass), `run2.sh` (second pass for llama.cpp, after the first one sent requests while
llama-server was still loading and answering 503), `niah_both.py`, `resume_req.py`. `run.log` and `run.out` are the
timestamps and output of both passes. `*_try1.jsonl` are the discarded results of the first pass.

## `2026-12-02-03/` — earlier runs (from `F:\Claude-Data\F--GitHub-Inference\`)

| quoted in the docs | value | file |
|---|---|---|
| llama.cpp q8_0, 256K, `llama-bench` (2026-12-02) | 60 / 3.8 tokens/s (59.84 / 3.75) | `ctx_llama.jsonl`, written by `run_ctx_llama.sh`. The same file has q8_0 and q4_0 at 32K and 128K and q4_0 at 256K (836 / 31.7) |
| llama.cpp q4_0, largest context (2026-12-03) | 327,680 starts; 393,216 refused | `llmax_327680.log` (model loaded, listening); `llmax_393216.log` and `llmax_458752.log` ("failed to fit params to free device memory ... abort") |
| needle in a haystack, first attempt (2026-12-03) | llama.cpp q4_0 missed 128K at depth 0.5 | `niah_both.jsonl`, `niah_llama.log`. This run used a different text cut and was replaced by the 2026-12-04 run |

## What is missing

- **`llama-bench` raw output for the 2026-12-02 runs.** `run_ctx_llama.sh` wrote each run to a temporary
  `pp.jsonl` / `tg.jsonl` and kept only the two averages in `ctx_llama.jsonl`, so there are no per-sample values,
  no parameters line, and no peak VRAM (the `peak_mib` fields are `null`). The 3.8 tokens/s is one run (`-r 1`).
- **The 2026-12-03 maximum-context runs have no generation speed and no VRAM figure**: only the startup logs.
- **The haystack texts** (`hay_*.txt`, 1.4 MB in all) are not copied. `niah_both.py` rebuilds them from the
  `bench/` corpus.
- **The binary state files** are not copied: Inkwell's `.inkv` caches (2.0-3.0 GB) and llama.cpp's slot saves
  (`hay.bin`, 1.4-2.7 GB). Their sizes are in `resume.jsonl`.
- **The cause of the three slower 256K requests on llama.cpp q4_0** (693 → 365 → 201 tokens/s on the same server)
  was not investigated.
- **The `llama-bench` / `llama-server` disagreement at 128K with q8_0** (807 against 1,050 tokens/s) was not
  investigated.
- The paths inside the scripts and logs are the ones of the machine of the day (`F:\claude\...`,
  `C:\Users\...\.unsloth\...`); they are left as they were.
