# 0. Inkwell v0.6 and llama.cpp at the same bits, UD-IQ3_XXS, 32K and 128K (2026-12-05, morning)

The measurements behind the same-bit table of the v0.6.0 release (CHANGELOG, README), taken before the tag with the
same engine (main 20d3f0e; the tag f6434e1 only changes the version number and the console text).

- `results.md`: the summary table (Inkwell and llama.cpp, prompt and generation, ratios).
- `inkwell-bench/`: `bench.ps1 speed`, 3 runs per configuration (`speed_runs.jsonl`), median and range
  (`summary.md`), environment (`env.json`: driver 621.47; its `inkwell_commit` 9a82cca is the commit of the bench
  folder, the binary was main 20d3f0e).
- `llamacpp/`: llama-server b12858 (`-fa on -ngl 999 -np 1`, KV `q8_0` / `q4_0`), 3 requests per configuration with a
  32,768 or 131,072-token prompt from the same corpus, timings from the server (`llama.jsonl`); `run.sh` and
  `ll_speed.py` are the exact scripts.
- `inkwell-matrix/`: single `inkwell matrix` runs used for `docs/inkwell-profile.example.json` (one run each; the
  README uses the 3-run measurements 3 and 4 instead).

VRAM held by other programs during the runs: 1.1-1.2 GB (the desktop); no other engine running.
