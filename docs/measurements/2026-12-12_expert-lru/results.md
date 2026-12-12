# The expert cache managed by the GPU, against Inkwell 0.7.2 (2026-12-12)

What changes: in precise mode (and in any mode that leaves single experts in RAM), the VRAM places of the experts are
the slots of one LRU cache over all layers, updated by the GPU after every router of generation, inside the CUDA
graph. A picked expert in RAM is swapped with the least recently used expert in VRAM of the same size. Design and
simulation: `F:\Claude-Data\F--GitHub-Inference\unsloth-spunti\lru-simulazione.md` (traces of 2026-12-12, not in the
repository).

## Setup

- RTX 5060 Ti 16 GB (driver 621.47, PCIe Gen4 x8), Ryzen 5 3600, 48 GB RAM, Windows 11. Before every run: no other
  inkwell, llama-server or Ollama; other programs held 1,286-1,318 MiB of VRAM (`raw/sessions/queue.log`).
- Model: `Inkling-2-Mini-official-NVFP4.gguf` (precise), 15,591,333,568 bytes, SHA-256 `aab292a2...be6d`, checked today, the same file as in
  `../2026-12-09_v0.7-release/models.md`.
- **Reference**: Inkwell 0.7.2, `F:\claude\b\release\inkwell.exe` (built from tag `v0.7.2`, 8e76ec7). The CUDA engine of
  `main` at 8f2f972 is the same code: since 0.7.2 only `src/main.rs` (Mac context sizing) and `src/metal` changed.
- **This change**: branch `claude/project-thread-ray02v`, built in `F:\claude\b-lru`. `off` = the same binary with
  `INKWELL_NO_EXPERT_LRU=1` (the 0.7 fixed placement).
- One heavy GPU process at a time; builds alternated, the order reversed every other repeat (`scripts/queue.sh`).
- The scripts use the absolute paths of this PC (`F:\Claude-Data\F--GitHub-Inference\...`, corpus llama.cpp v1.1.0 of
  `bench/`, reference `ref_q8xl_32k.bin` of `bench.ps1 ref`).

## 1. Quality

### Perplexity, 32,768 tokens of the corpus, against UD-Q8_K_XL with f16 KV (`scripts/ppl.sh`)

`ppl` only reads a prompt, so the cache does not move anything during it. To check the prompt reading on a placement
the cache has changed, `INKWELL_LRU_WARM=600` first generates 600 tokens of an off-profile request (ragù and the fall
of Rome): 872-1,139 experts moved into VRAM before `ppl` started.

| KV | build | same top-1 token | dNLL |
|---|---|---|---|
| q8 | 0.7.2, 3 runs | 0.9738, 0.9720, 0.9727 | +0.00117, +0.00165, +0.00134 |
| q8 | cache | 0.9716 | +0.00103 |
| q8 | cache after 600 generated tokens, 3 runs | 0.9731, 0.9730, 0.9736 | +0.00171, +0.00135, +0.00075 |
| q8 | cache off | 0.9728 | +0.00159 |
| mix | 0.7.2 | 0.9718 | +0.00170 |
| mix | cache | 0.9716 | +0.00191 |
| mix | cache after 600 generated tokens | 0.9728 | +0.00113 |
| mix | cache off, 2 runs | 0.9728, 0.9727 | +0.00162, +0.00151 |

Every row is inside the spread of the 0.7.2 runs themselves (the engine is not deterministic: see 3). The second `off
mix` run was not planned: I edited `ppl.sh` while it was running and bash ran its last line again.

### Needle in a haystack, precise mode, 64K server, KV q8 (`scripts/niah.py`)

Same texts, needles and question as `../2026-12-09_v0.7-release/suite/7b-niah32k/niah_repeat.py`, temperature 0,
`reasoning_effort` low; depths 0.1, 0.5, 0.9 at 32K and at 64K (31,984-31,986 and 63,769-63,770 prompt tokens). The
requests run one after the other on one server, so from the second one on the prompt is read with the placement the
previous answers left.

| build | found | writing tok/s 32K | writing tok/s 64K | prompt tok/s 32K | prompt tok/s 64K |
|---|---|---|---|---|---|
| 0.7.2 | 6/6 | 57.2-58.2 | 53.9-54.1 | 1,092-1,093 | 1,030-1,051 |
| cache | 6/6 | 62.1-62.7 | 56.7-57.3 | 1,110-1,274 | 1,121-1,172 |

With the cache 0.34-0.45% of the picks came from RAM (5.8-7.7 MB/token, server log).

### Greedy text (`scripts/greedy.sh`, `scripts/cmp.py`)

`gen --ctx 65536 --temp 0 --n 300 --effort none --think`, 3 runs per build, a Rust request (p1) and the ragù (p2).
Inkwell is not deterministic even in greedy mode (two runs of 0.7.2 parted after 17-31 tokens on 2026-12-11; here the
first test of the day parted at the first token in two 0.7.2 runs, `raw/first-run`). Common prefix of the texts, in
characters:

| prompt | within 0.7.2 | within the cache | 0.7.2 against the cache |
|---|---|---|---|
| p1 | 355-367 | 307-459 | 307-401 |
| p2 | 73-385 | 162-480 | 73-925 (one pair identical for all 300 tokens) |

The texts part in the same way within a build and across builds. The cache does not change any number the GPU
computes: it moves the same bytes, and the GEMVs read them from VRAM instead of RAM.

## 2. Speed

### `matrix`, 32,768 corpus tokens then 128 generated, 3 runs (`raw/matrix`)

| KV | build | prompt tok/s | writing tok/s | VRAM GiB | experts brought from RAM |
|---|---|---|---|---|---|
| q8 | 0.7.2 | 1,267 (1,267-1,268) | 45.4 (44.9-49.3) | 15.41-15.44 | |
| q8 | cache off | 1,267 (1,266-1,268) | 45.1 (44.9-45.2) | 15.41 | |
| q8 | **cache** | 1,268 (1,267-1,269) | **59.8 (58.9-60.3)** | 15.41 | 344-455 (0.70-0.93% of the picks) |
| mix | 0.7.2 | 1,308 (1,308-1,309) | 47.2 (46.5-50.9) | 15.41 | |
| mix | cache off | 1,308 (1,308-1,309) | 47.2 (47.2-51.7) | 15.41 | |
| mix | **cache** | 1,307 (1,307-1,308) | **62.1 (62.1-62.2)** | 15.41 | 339-351 (0.69-0.71%) |

Median (range). 392 experts in RAM (1.64 GiB), the same set in every build at load. +32% in writing, prompt reading
unchanged (the cache starts from the same placement and does not move during the prompt), same VRAM.

### Chat sessions at 64K, 3 runs each (`scripts/session2.py`, `raw/sessions`)

The two sessions of the simulation, same prompts: `serve --mode precise --kv q8 --kv-cache-gb 0` (context 65,536,
515 experts in RAM, 2.15 GiB), 6 turns, `max_tokens` 900, the server's default sampling. **A**: the same project all
along (source files of Inkwell 0.7.2: `experts.rs`, `vram.rs`, `loopguard.rs`, `kvdisk.rs` at 8e76ec7). **B**: turns
1-3 as A, then the ragù, the fall of Rome, a trains problem with Python. Writing tokens/s per turn, median (range):

| turn | A 0.7.2 | A cache | B 0.7.2 | B cache |
|---|---|---|---|---|
| 1 | 62.6 (62.0-64.3) | 66.4 (66.3-66.5) | 62.3 (62.0-63.3) | 66.8 (66.6-66.8) |
| 2 | 61.1 (61.0-63.6) | 66.8 (66.0-66.8) | 62.9 (62.0-63.4) | 67.3 (67.0-67.3) |
| 3 | 63.2 (62.7-64.0) | 67.7 (66.3-67.8) | 64.1 (63.8-64.5) | 67.0 (67.0-67.6) |
| 4 | 62.5 (62.4-63.2) | 66.1 (64.8-66.6) | 35.4 (35.1-36.9) | 66.3 (66.1-66.6) |
| 5 | 60.3 (55.4-62.5) | 65.6 (65.1-66.7) | 42.7 (41.2-43.2) | 67.8 (67.6-68.1) |
| 6 | 62.5 (61.6-62.6) | 66.4 (65.7-66.6) | 48.9 (47.8-49.2) | 66.4 (65.8-66.6) |
| **session** | **62.2 (61.6-62.3)** | **66.3 (66.1-66.6)** | **50.3 (50.0-50.7)** | **66.9 (66.7-67.1)** |

Session = all generated tokens over all decoding time. Prompt reading over the session (tokens not in the cache /
time): A 984 → 1,039, B 962 → 1,018 tokens/s. With the cache 0.22-0.60% of the picks came from RAM in each turn,
3.8-10.4 MB per token (server log); the simulation predicted 0.42% (A) and 0.44% (B) for the cache, and 1.5% (A) and
4.5% (B) for the fixed placement of 0.7.2.

The simulation estimated +9% for A and +34% for B: measured +7% and +33%. The writing speed with the cache no longer
depends on the topic (66-68 tokens/s in every turn of both sessions).

Prompt reading is about 5% faster with the cache. Not investigated: the cache pushes to RAM the experts generation does not use;
a guess is that fewer of them are in the looped layers, which prompt reading pays three times.

### Copy before the GEMV, or read from RAM now and copy for the next token?

The cache copies a missing expert before the GEMV (`expert_swap`) and the GEMV then reads VRAM. The alternative, a GEMV
reading RAM as 0.7 does with the copy in parallel for the next token, reads the expert twice over PCIe and must join
before the next MoE (the expert that leaves can belong to any layer). Over the 36 turns of the cache sessions
(`scripts/fit_lru.py`): **ms/token = 14.34 + 0.0892 × MB brought from RAM** (r = 0.82), against 14.61 + 0.0742 × MB
read from RAM for 0.7.2 (simulation fit). A swap costs about 20% more per byte than a direct read (11.2 against 13.5 GB/s);
at 7 MB/token that is 0.1 ms per token, under 1%. That is the most the parallel copy could save, and only if its
second read and the join were free. So it was not built.
No fixed cost of the two kernels per visit shows (intercept 14.34 against 14.61 ms).

## 3. VRAM, context, console

- VRAM in use after loading: 15.41 GiB in both builds (`matrix`). The cache's own state on the GPU (places, ages,
  tables) is about 0.1 MB; the swap needs no spare place, because the expert that leaves takes the RAM place of the
  one that enters. RAM in use does not change either.
- Context: `--ctx auto` and the chunk choice come from `vram.rs`, which this change does not touch; the startup lines
  (`weights in RAM`, `KV+buffers`, `prefill chunk`) are the same in both builds (`raw/*/`).
- Console (`scripts/console.py`, `raw/console`): two requests with the console open. PCIe per token now comes from the
  cache's counter (14.2 and 9.6 MB/token, against 14.6 and 10.0 in the server log, which also counts the first token);
  the map of experts in RAM is read again after each request: still 515, 338 and 365 of them not in RAM at load.

## How to repeat

```
bash scripts/ppl.sh                                  # KVS="q8 mix"; REP=.2 KVS=q8 for the repeats
python scripts/niah.py v072 <0.7.2 inkwell.exe> niah.jsonl 1
python scripts/niah.py lru  <this inkwell.exe> niah.jsonl 1
bash scripts/queue.sh all                            # matrix 32K x3, then sessions A and B x3, alternated
python scripts/analyze.py; python scripts/fit_lru.py
bash scripts/greedy.sh; python scripts/cmp.py
python scripts/console.py <this inkwell.exe>
```
