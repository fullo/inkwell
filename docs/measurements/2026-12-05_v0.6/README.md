# Measurements of Inkwell v0.6.0 (2026-12-05)

Every number the README takes from v0.4/v0.5 measured again with v0.6.0 (tag f6434e1, the same engine as 20d3f0e),
one measurement per folder. Each folder has `env.json` (commit, binary, driver, VRAM held by other programs), the
raw logs, the exact commands and `results.md` (median and range of the repeats, anomalies).

Machine: AMD Ryzen 5 3600, 48 GB RAM, RTX 5060 Ti 16 GB (driver 621.47), Windows 11. One heavy GPU process at a
time; before each run no other inkwell, llama-server or Ollama, and the VRAM held by other programs is recorded.
Corpus: the llama.cpp v1.1.0 sources (bench/), quality reference UD-Q8_K_XL with f16 KV.

| # | measurement | folder |
|---|---|---|
| 0 | same-bit speed against llama.cpp at 32K and 128K (the release table, morning of the same day) | [0-same-bit-iq3](0-same-bit-iq3/README.md) |
| 1 | quality of every set of weights and KV format, noise band | [1-quality](1-quality/results.md) |
| 2 | cost of the compressed KV at 49K tokens (IQ3_XXS, against its own f16) | [2-kvcost](2-kvcost/results.md) |
| 3 | speed at 256K tokens (IQ3_XXS, q8/mix/q4) | [3-speed256k](3-speed256k/results.md) |
| 4 | speed of the precise (NVFP4) and ultra-fast (IQ2_XXS) modes, 32K and 128K | [4-speed-modes](4-speed-modes/results.md) |
| 5 | precise mode against llama.cpp at the same bits (NVFP4, q8, 32K) | [5-llama-nvfp4](5-llama-nvfp4/results.md) |
| 6 | resume after a restart at 128K (q8, q4) | [6-resume](6-resume/results.md) |
| 7 | needle in a haystack, 32K-256K (21 tests) | [7-niah](7-niah/results.md) |
| 8 | largest context with every layer on the GPU (327,680 and 393,216 tokens) | [8-maxctx](8-maxctx/results.md) |
| 9 | memory bandwidth, gpu-check and pcheck (GPU against CPU) | [9-checks](9-checks/results.md) |
| 10 | cost of an open teaching console | [10-console](10-console/results.md) |
| 5b | appendix to 5: llama.cpp with -ncmoe 3, 2, 0 | [5b-llama-ncmoe](5b-llama-ncmoe/results.md) |
