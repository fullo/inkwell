# Inkwell benchmarks

*[Leggi in italiano](benchmark.it.md) · [back to the README](../README.md)*

Every number on this page was measured with **Inkwell v0.7.0** (the engine of branch `perf/stage-experts` at f4d8d76) on
one machine: AMD Ryzen 5 3600, 48 GB DDR4, **NVIDIA RTX 5060 Ti 16 GB** (Blackwell, driver 621.47), Windows 11, with
0.9-1.8 GB of VRAM held by the desktop and no other engine running. Each measurement has a folder with the raw output,
the exact commands and the environment: [measurements/2026-12-09_v0.7-release](measurements/2026-12-09_v0.7-release/suite/results.md). The
llama.cpp numbers come from two public builds measured on 2026-12-10 on the same PC: the official release v1.1.1 and
Unsloth's build b13075 ([data](measurements/2026-12-09_v0.7-release/llamacpp/results.md)). Every file, text and command
needed to repeat them is listed in [Reproducing](#reproducing). The benchmark tables of earlier versions are in the
history ([appendix](history.md#appendix-the-benchmark-page-before-v06)) and, for v0.6, in
[measurements/2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md).

## How to read this page

- **tokens/s** is words per second, roughly: a token is about three quarters of an English word.
- **Prompt** (prefill) is how fast Inkwell reads what you send: the conversation, a document, a book.
- **Generation** (decode) is how fast it writes the answer.
- **Context** is how much text is already in the model's memory when the measure is taken. Reading and writing slow
  down as the context grows, because every new token looks back at all of it.
- **KV** is how that memory is stored: `f16` (16 bits, the reference), `q8` (8 bits), `q4` (4 bits) or `mix`
  (the latest 8,192 tokens at 8 bits, older ones at 4 bits, the default).
- **VRAM** is the graphics memory used; **in system memory** is the part of the model that did not fit on the card
  and stays in the PC's memory. In this page it includes the token-embedding table (0.23-0.24 GiB), which always
  stays there.
- **Same top-1 token** is how often the model, given the same text, would choose the same next token as the
  reference. Higher is better.
- **ΔNLL** is how much more "surprised" the model is by the real text than the reference, in nats per token. Lower
  is better; +0.001 means about 0.1% more perplexity (e^0.001 ≈ 1.001).

## Method

- **Corpus**: the llama.cpp sources at tag `v1.1.0` (commit `1715275226`), cloned into `bench/corpus/`; see
  [Reproducing](#reproducing).
- **Speed**: `bench/bench.ps1 speed` or `inkwell matrix <model> <kv> <context>`: read <context> tokens of the corpus,
  then generate 128 tokens greedily. 3 runs per configuration, median and range.
- **Quality**: `inkwell ppl --n 32768 --ref ref_q8xl_32k.bin`: the first 32,768 tokens of the corpus are fed to the
  model (teacher forcing), and at every position its prediction is compared with the one UD-Q8_K_XL made with f16
  KV. One run per row; the noise band below says how far one run can move.
- **Requests like real use**: five public requests of 2-5K tokens and an opening of *I promessi sposi* (Project
  Gutenberg), sent to each server's chat API with temperature 0 and 512 answer tokens, two runs, timings from the
  server's answer.
- **llama.cpp**: llama-server (`-ngl 999 -fa on -np 1`, everything else at its default), the same files, corpus and
  client scripts, no prompt cache, 128 generated tokens on the corpus, 3 requests, timings from the server.
  `llama-bench` is not used for prompt speed: at 128K tokens with 8-bit memory it gave 807 tokens/s where
  llama-server read 1,051 (Unsloth build b12858, 2026-12-04).

## The modes

| mode | file | size | for |
|---|---|---|---|
| precise | `Inkling-2-Mini-official-NVFP4.gguf` (built from the official weights) | 15.6 GB | normal conversations, up to 65,536 tokens by default |
| precise (fallback) | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | used when the file above is missing (not measured with v0.7) |
| fast | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | long conversations on a 16 GB card |
| ultra-fast | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | meant for 12 GB cards (not tested on one), or when nothing else fits |

The UD-IQ3_XXS file was replaced on Hugging Face on 2026-11-23 by one with the same weights in a new layout; the
measurements here use the current one (revision 8078d14). Both files, their checksums and the differences are in
[models.md](measurements/2026-12-09_v0.7-release/models.md).

## Speed

Tokens/s, median of 3 runs ([fast 32K/128K](measurements/2026-12-09_v0.7-release/suite/results.md#0-fast-mode-ud-iq3_xxs-3-runs),
[fast 256K](measurements/2026-12-09_v0.7-release/suite/results.md#3-fast-mode-with-256k-tokens-3-runs),
[precise and ultra-fast](measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs)).
VRAM and system memory are the values the engine reported in each run (`*/speed_runs.jsonl`).

| weights | KV | context | prompt | generation | VRAM | in system memory |
|---|---|---|---|---|---|---|
| official NVFP4 | mix | 32K | 1,310 | 46.6 | 15.5 GiB | 1.97 GiB |
| official NVFP4 | q8 | 32K | 1,269 | 45.1 | 15.5 GiB | 2.09 GiB |
| official NVFP4 | mix | 128K | 915 | 35.9 | 15.5 GiB | 2.81 GiB |
| official NVFP4 | q8 | 128K | 725 | 28.3 | 15.5 GiB | 3.69 GiB |
| UD-IQ3_XXS | q8 | 32K | 1,888 | 68.1 | 14.7 GiB | 0.24 GiB |
| UD-IQ3_XXS | mix | 32K | 1,890 | 70.3 | 14.6 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 32K | 1,894 | 71.1 | 14.5 GiB | 0.24 GiB |
| UD-IQ3_XXS | q8 | 128K | 1,335 | 52.5 | 15.5 GiB | 0.24 GiB |
| UD-IQ3_XXS | mix | 128K | 1,474 | 58.7 | 15.4 GiB | 0.24 GiB |
| UD-IQ3_XXS | q4 | 128K | 1,477 | 59.9 | 15.3 GiB | 0.24 GiB |
| UD-IQ3_XXS | q8 | 256K | 777 | 31.0 | | 1.93 GiB of experts |
| UD-IQ3_XXS | mix | 256K | 935 | 48.7 | | no experts |
| UD-IQ3_XXS | q4 | 256K | 937 | 50.5 | | no experts |
| UD-IQ3_XXS | q4 | 393,216 | 758 | 36.9 | | 1.04 GiB of experts |
| UD-IQ2_XXS | mix | 32K | 1,580 | 72.5 | 11.1 GiB | 0.23 GiB |
| UD-IQ2_XXS | q8 | 32K | 1,575 | 69.9 | 11.2 GiB | 0.23 GiB |
| UD-IQ2_XXS | mix | 128K | 1,277 | 60.1 | 12.5 GiB | 0.23 GiB |
| UD-IQ2_XXS | q8 | 128K | 1,251 | 53.6 | 13.4 GiB | 0.23 GiB |

- **Precise mode does not fit in 16 GB.** v0.7 chooses which experts stay in system memory by how often they are
  used, and copies them to the card in bulk while a prompt is read
  ([the README explains how](../README.md#which-experts-go-to-system-memory)). Against v0.6 the precise prompt reading
  is 1.5-1.6 times as fast on this corpus; generation on this corpus gains 1-2%. On other texts generation gains more:
  see [Requests like real use](#requests-like-real-use).
- With 8-bit memory at 256K the fast weights no longer fit either: 1.93 GiB of experts go to system memory, and the
  bulk copy makes the prompt reading 1.9 times as fast as with v0.6 (777 against 409).
- When everything fits on the card (fast and ultra-fast up to 128K), v0.7 is within 2% of v0.6.
- The first precise mix 32K run generated at 51.6 and the other two at 46.4 and 46.6; the cause is not known.
- Since v0.6 the prompt chunk (512, 1,024 or 2,048 tokens) is the largest that fits in the free VRAM at startup
  (`INKWELL_PT` forces it), so the VRAM column is close to 16 GiB.

## Requests like real use

Precise file, KV q8, context 33,792 tokens, 512 answer tokens, temperature 0, no prompt cache, two runs each.
Five public requests written before any engine was started (a review of a Python script, a C function from a
specification, a translation from Italian to English, reasoning on a CSV table, several turns with tools;
[measurement K](measurements/2026-12-09_v0.7-release/K/results.md)), and an opening of chapter I of *I promessi sposi*
([public](measurements/2026-12-09_v0.7-release/public/results.md)). Prompt / generation in tokens/s.

| | Inkwell 0.7 | llama.cpp Unsloth b13075, `-ncmoe 2` | llama.cpp official v1.1.1, `-ncmoe 2` |
|---|---|---|---|
| mean of the five public requests (1.9K-4.8K tokens) | 1,278 / 63.1 | 1,121 / 52.3 | 1,052 / 51.0 |
| opening of *I promessi sposi* (4,348 tokens) | 1,323 / 52.9 | 1,210 / 52.1 | 1,103 / 50.6 |

- On the five requests Inkwell generates 21% faster than Unsloth's build; on the opening of the novel 2% faster.
  The advantage in generation depends on the text. 1.84% of the expert picks of the five requests went to experts in
  system memory; for the novel this share was not recorded.
- **Every answer reached the 512-token limit. Only speed was measured, not the quality of the answers.**
- With the whole first part of the novel (Introduction and chapters I-IX, 99,206 tokens, context 131,072) Inkwell
  read the prompt at 771 tokens/s with the bulk copy and at 420 without it (`INKWELL_NO_STAGE_EXPERTS=1`); the whole
  request took 144 s instead of 252 s. llama.cpp was not measured on this request.

## Quality

Against UD-Q8_K_XL with f16 KV, 32,768 tokens ([measurement 1](measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)):

| weights | mode | KV | same top-1 token | ΔNLL (nats/token) |
|---|---|---|---|---|
| official NVFP4 | precise | f16 | 97.34% | +0.0015 |
| official NVFP4 | precise | q8 | 97.38% | +0.0018 |
| official NVFP4 | precise | mix | 97.21% | +0.0018 |
| official NVFP4 | precise | q4 | 96.97% | +0.0027 |
| UD-IQ3_XXS | fast | f16 | 95.94% | +0.0058 |
| UD-IQ3_XXS | fast | q8 | 95.84% | +0.0063 |
| UD-IQ3_XXS | fast | mix | 95.97% | +0.0060 |
| UD-IQ3_XXS | fast | q4 | 95.81% | +0.0062 |
| UD-IQ2_XXS | ultra-fast | f16 | 92.16% | +0.0259 |
| UD-IQ2_XXS | ultra-fast | q8 | 92.20% | +0.0257 |
| UD-IQ2_XXS | ultra-fast | mix | 92.24% | +0.0261 |
| UD-IQ2_XXS | ultra-fast | q4 | 92.14% | +0.0271 |

- **Noise band**: the same run repeated 3 times (UD-IQ3_XXS, q4) gave ΔNLL +0.0056, +0.0067 and +0.0066. The GPU does
  not add numbers in a fixed order, so differences below about 0.001 are noise: for UD-IQ3_XXS the four KV formats
  cannot be told apart at 32K tokens. Every difference from v0.6 (at most 0.0007) is inside this band.
- **v0.7 does not change the numbers the model computes**: it moves weights between system memory and the card. With
  `INKWELL_NO_SPLITK=1`, which fixes the order of the sums, the precise ppl of v0.7 is identical to v0.6 digit for
  digit, with the experts chosen by use ([measurement H](measurements/2026-12-08_v0.7-hot-experts/results.md#c-quality-with-inkwell_no_splitk1-f16-1-run-each))
  and with the bulk copy turned on or off ([measurement I](measurements/2026-12-09_v0.7-stage-experts/results.md#2-correctness-ppl-with-inkwell_no_splitk1-rawppl)).
- **The KV format alone**, at 49,152 tokens against f16 KV with the same weights (UD-IQ3_XXS,
  [measurement 2](measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens)):
  q8 98.51% same top-1 token and ΔNLL −0.0001, mix 98.35% and −0.0000 (both within noise of zero); q4 97.88% and
  +0.0009 (+0.0008 to +0.0014 in 3 runs).
- The precise file is the closest to the reference (+0.0015 with f16 KV, about a quarter of UD-IQ3_XXS); UD-IQ2_XXS
  costs 4.5 times UD-IQ3_XXS (0.0259 / 0.0058): about one prediction in 13 differs from the reference.

## Inkwell and llama.cpp, same bits

Same card, same file, Inkwell's `q8` against llama.cpp's `q8_0` and `q4` against `q4_0` (the same format: groups of
32 values with a 16-bit scale). Two llama.cpp builds, because they read prompts at very different speeds: the
official release v1.1.1 (b12977, commit 1579b02) and Unsloth's build b13075 (b13075-mix-55ce265), which is upstream
b13075 with Unsloth's additions. The cause of the difference was not looked into. Prompt / generation in tokens/s,
median of 3 ([data](measurements/2026-12-09_v0.7-release/llamacpp/results.md)).

**Fast file (UD-IQ3_XXS).**

| memory | context | Inkwell 0.7 | llama.cpp Unsloth | llama.cpp official | Inkwell against Unsloth (prompt / generation) |
|---|---|---|---|---|---|
| 8 bits | 32K | 1,888 / 68.1 | 1,344 / 59.9 | 1,072 / 57.2 | 1.40× / 1.14× |
| 8 bits | 128K | 1,335 / 52.5 | 1,036 / 43.9 | 600 / 42.6 | 1.29× / 1.20× |
| 4 bits | 32K | 1,894 / 71.1 | 1,366 / 59.1 | 1,071 / 57.4 | 1.39× / 1.20× |
| 4 bits | 128K | 1,477 / 59.9 | 1,064 / 43.4 | 603 / 42.3 | 1.39× / 1.38× |
| 4 bits | 256K | 937 / 50.5 | 800 / 31.3 | 379 / 31.2 | 1.17× / 1.61× |
| 8 bits | 256K | 777 / 31.0 (1.93 GiB of experts in system memory) | not measured | not measured | |

**Precise file (official NVFP4), 8-bit memory, 32K tokens of source code.** Neither engine fits this file in 16 GB.
llama.cpp keeps the experts of N layers on the CPU (`-ncmoe N`; 2 is the fastest that fits); Inkwell keeps the least
used experts in system memory and copies them in bulk while reading a prompt.

| engine | setting | prompt | generation |
|---|---|---|---|
| Inkwell 0.7 | `--kv q8` | **1,269** | 45.1 |
| llama.cpp Unsloth | `-ncmoe 2` | 1,225 | **47.8** |
| llama.cpp Unsloth | `-ncmoe 3` | 1,096 | 45.0 |
| llama.cpp official | `-ncmoe 2` | 986 | 46.9 |
| llama.cpp official | `-ncmoe 3` | 901 | 43.7 |
| llama.cpp official | `-ncmoe 0` | 21 | 9.7 (does not fit, runs from system memory) |

On this text Inkwell reads the prompt 4% faster than Unsloth's build and 29% faster than the official one, and
**both llama.cpp builds generate faster** (6% and 4%). On the shorter requests of the previous section Inkwell is
ahead in both. `-ncmoe 1` was not tried. The older Unsloth build used for the v0.6 comparison (b12858) did 1,336 /
49.2 here, faster than Inkwell 0.7 in both.

## Long context

- **Resume after a restart** ([measurement 6](measurements/2026-12-09_v0.7-release/suite/results.md#6-resume-after-a-restart-130676-tokens-one-run);
  llama.cpp: official build only): a 130,676-token conversation and a question, then the server is stopped and started
  again and the same conversation comes with a second question.

  | | Inkwell, 8-bit | llama.cpp, 8-bit | Inkwell, 4-bit | llama.cpp, 4-bit |
  |---|---|---|---|---|
  | first request | 123.7 s | 220.3 s | 97.9 s | 219.8 s |
  | state saved to disk | automatic, 3.04 GB | by hand (`/slots/0?action=save`): 6.7 s | automatic, 2.73 GB | by hand: 3.6 s |
  | **from start to answer** | **9.2 s** (restore 0.77 s inside the request) | **13.0 s**, with the slot restored by hand | **9.2 s** (restore 0.62 s) | **12.6 s**, with the slot restored by hand |
  | without the manual save and restore | the same | 229.1 s (reads everything again) | the same | 229.3 s |

  The restart takes 1.3 s longer than with v0.6 (7.9 s), mostly in the server start; the cause was not measured. With
  4-bit memory the cache file is larger than needed: each checkpoint saves the sliding-window ring sized for 1,024
  positions plus a prompt chunk, where 1,024 would be enough to resume.
- **Needle in a haystack** ([measurement 7](measurements/2026-12-09_v0.7-release/suite/results.md#7-needle-in-a-haystack-ud-iq3_xxs-19-of-21-06-21-of-21)):
  a 5-digit code hidden at 10%, 50% and 90% of the corpus, asked for at the end (`reasoning_effort: low`, 600 answer
  tokens), the same texts for both engines. Times are the whole request.

  | | 32K | 64K | 128K | 256K |
  |---|---|---|---|---|
  | Inkwell 0.7, 8-bit | **2/3** (26-31 s) | 3/3 (53-55 s) | 3/3 (116-120 s) | - |
  | llama.cpp official, 8-bit | 3/3 (34-39 s) | 3/3 (83-84 s) | 3/3 (224-229 s) | - |
  | Inkwell 0.7, 4-bit | **2/3** (27-31 s) | 3/3 (54 s) | 3/3 (113-114 s) | 3/3 (283-289 s) |
  | llama.cpp official, 4-bit | 3/3 (34-36 s) | 3/3 (80-83 s) | 3/3 (222-225 s) | 3/3 (698-708 s) |

  Inkwell 19 of 21, llama.cpp 21 of 21. The 32K tests were then repeated 5 times each, saving the reason for stopping
  ([7b](measurements/2026-12-09_v0.7-release/suite/results.md#7b-the-32k-needle-tests-repeated-5-runs-each)):
  v0.6 found 29 of 30, v0.7 28 of 30. All 6 misses stopped at the 600-token limit with the right code already in the
  reasoning and the visible answer not yet started. These counts are too close to show a difference between the two
  versions; they do not prove that there is none.
- **Largest context with every layer on the GPU** ([measurement 8](measurements/2026-12-09_v0.7-release/suite/results.md#8-largest-contexts-ud-iq3_xxs-one-short-request-one-run)),
  a short request after the start:

  | | context | starts | experts in system memory | generation, short prompt |
  |---|---|---|---|---|
  | Inkwell 0.7, 4-bit | 327,680 | yes | 0.39 GiB | 73.1 tokens/s |
  | Inkwell 0.7, 4-bit | 393,216 | yes | 1.02 GiB | 58.0 tokens/s |
  | Inkwell 0.7, 8-bit | 327,680 | yes | 2.98 GiB | 36.6 tokens/s |
  | Inkwell 0.7, 8-bit | 393,216 | yes | 4.05 GiB | 31.7 tokens/s |
  | llama.cpp official, 4-bit | 327,680 | yes | - | 61.1 tokens/s |
  | llama.cpp official, 4-bit | 393,216 | yes | - | 60.2 tokens/s |
  | llama.cpp official, 8-bit | 262,144 | yes | - | 64.1 tokens/s |
  | llama.cpp official, 8-bit | 327,680 | yes | - | 10.1 tokens/s |

  With the 393,216-token context full and 4-bit memory, Inkwell reads at 758 tokens/s and generates at 36.9
  ([measurement 11](measurements/2026-12-09_v0.7-release/suite/results.md#11-fast-mode-with-393216-tokens-q4-3-runs)).
  llama.cpp was not measured with these contexts full.

## Checks

[Measurement 9](measurements/2026-12-05_v0.6/9-checks/results.md), with v0.6.0 and not repeated with v0.7: the card reads
its memory at 423-429 GB/s (`INKWELL_KBENCH=1 inkwell profile`, the specification says 448 GB/s). Against the CPU
reference on a 25-token prompt: median KL 0.0012 per token when generating one token at a time (`gpu-check`), 0.014 at
the end of a batched prompt read (`pcheck`); the greedy token differs at 2 of 41 positions, both near-ties.

[Measurement 10](measurements/2026-12-09_v0.7-release/suite/results.md#10-cost-of-an-open-console-929-token-prompt-256-generated-3-runs):
with a 929-token prompt and 256 generated tokens, an open console costs 1.5% of the generation speed in cumulative
mode and 4.4% in token-by-token mode with no pause.

## Reproducing

Everything on this page can be repeated by anyone with the same kind of card: the model files are public, the texts
are public (the llama.cpp sources, five requests written for this release, a novel from Project Gutenberg) and every
command is in the repository. What you need:

1. **The engine.** `cargo build --release` at tag `v0.7.0`.
2. **The model files**, at the exact revisions and with their SHA-256:
   [models.md](measurements/2026-12-09_v0.7-release/models.md). It has the `hf download` commands and the command
   that builds the precise file from the official weights.
3. **llama.cpp**, if you want the comparison: the two builds, with links and the SHA-256 of the archives, are in the
   same [models.md](measurements/2026-12-09_v0.7-release/models.md).
4. **The texts.** `bench/bench.ps1 corpus` (or `bench/bench.sh corpus`) downloads the corpus and checks its commit.
   The requests of K are in [K/requests](measurements/2026-12-09_v0.7-release/K/requests/) with their SHA-256;
   `public/scripts/prepare_promessi.py` downloads *I promessi sposi* and checks its SHA-256.

Which command gives which number:

| measurement | what | command |
|---|---|---|
| 0, 4 | speed of the three modes at 32K and 128K | `bench/bench.ps1 speed` ([commands](measurements/2026-12-09_v0.7-release/suite/results.md#how-to-reproduce)) |
| 1 | quality against UD-Q8_K_XL | `bench/bench.ps1 ref`, then `quality` and `noise` |
| 2, 3, 6, 7, 8, 10 | KV cost, 256K, resume, needle, largest contexts, console | the scripts in the same folders of [2026-12-05_v0.6](measurements/2026-12-05_v0.6/README.md), unchanged |
| 7b | the 32K needle tests, 5 runs each | `suite/7b-niah32k/niah_repeat.py` |
| 11 | 393,216 tokens with 4-bit memory | the command of 3 with `q4 393216` |
| K | five public requests, Inkwell and llama.cpp | `public/scripts/replay.py` ([commands](measurements/2026-12-09_v0.7-release/K/results.md#how-to-reproduce)) |
| public | *I promessi sposi*, chapter I and the first nine chapters | `public/scripts/public_requests.py` ([commands](measurements/2026-12-09_v0.7-release/public/results.md#how-to-reproduce)) |
| llama.cpp | the same speed, needle, resume and largest-context tests | `llamacpp/scripts/ll_speed.py` and the scripts above ([commands](measurements/2026-12-09_v0.7-release/llamacpp/results.md#how-to-reproduce)) |

`bench/bench.sh` (Linux, macOS, Git Bash) and `bench\bench.ps1` (Windows PowerShell) run the engine measurements the
same way on any machine and write the results to `bench/results/<date>_<commit>/`:

```powershell
cargo build --release
.\bench\bench.ps1 speed -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # prompt and generation speed
.\bench\bench.ps1 ref -ModelRef models\Inkling-2-Mini-UD-Q8_K_XL.gguf               # once: the quality reference
.\bench\bench.ps1 quality -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf              # same top-1 token and ΔNLL
.\bench\bench.ps1 noise -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                # how much ppl moves between runs
.\bench\bench.ps1 niah -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                 # needle in a haystack at 128K
.\bench\bench.ps1 all -Model models\Inkling-2-Mini-UD-IQ3_XXS.gguf                  # everything above but ref
```

```bash
cargo build --release
MODEL=models/Inkling-2-Mini-UD-IQ3_XXS.gguf bench/bench.sh all
MODEL_REF=models/Inkling-2-Mini-UD-Q8_K_XL.gguf bench/bench.sh ref
```

What makes the numbers comparable between machines and runs:

- **Fixed corpus.** The text is the llama.cpp source tree at tag `v1.1.0` (commit `1715275226`), cloned into
  `bench/corpus/` without line-ending conversion; the scripts check the commit and that no file changed. Files are
  named relative to the corpus folder with `/`, so the text is the same on Windows and Linux.
- **Several runs.** Every speed is measured `-Repeat` / `REPEAT` times (default 3); the summary gives the median and
  the range (min-max). One run can be off by 10% (a background program, the GPU clock): look at the range before
  trusting a difference.
- **A noise band for quality.** `noise` repeats the same ppl run (default 3 times, q4 KV). The GPU does not add
  numbers in a fixed order, so ΔNLL moves by about ±0.0005 between identical runs; two builds whose ΔNLL differ by
  less than the band are equal. `INKWELL_NO_SPLITK=1` fixes the order and makes ppl repeat digit for digit.
- **The reference is rebuilt, not shipped.** `ref` runs UD-Q8_K_XL with f16 KV over the first 32,768 corpus tokens
  and saves its predictions in `bench/corpus/ref_q8xl_32k.bin` (256 KB). It needs that 23 GB file once.
- **The environment is recorded.** `env.json` holds the Inkwell commit (and whether the tree had changes), the model,
  the corpus, the GPU name, driver, maximum clocks, temperature and any other program using the GPU (the scripts warn
  when there is one).
- **One heavy program at a time.** Close games and other engines, and check the VRAM held by other programs before
  each run: on the measurement PC a game left open held 6.6 GB.

Settings: `-Kvs` / `KVS` (default `q8 mix q4`), `-Ctxs` / `CTXS` (default `32768 131072`), `-NiahCtx` / `NIAH_CTX`,
`-Inkwell` / `INKWELL` (default `target/release/inkwell`), `-Out` / `OUT`. Paths not given come from `inkwell.json`.

The single commands still work on their own:

```powershell
inkwell matrix <model.gguf> mix 32768 <label>          # one JSON line: prompt and generation speed, VRAM, RAM
inkwell ppl --model <ref.gguf> --n 32768 --kv f16 --save ref.bin
inkwell ppl --model <model.gguf> --n 32768 --kv mix --ref ref.bin
inkwell niah --ctx 131072 --depths 0.1,0.5,0.9 --kv mix
```

The corpus is set with `--corpus`, `INKWELL_CORPUS` or `corpus` in `inkwell.json`. Numbers measured on the old
corpus (the Unsloth copy of llama.cpp, with absolute file paths in the text) are not comparable with the ones from
the scripts.
