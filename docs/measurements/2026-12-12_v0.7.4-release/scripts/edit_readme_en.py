import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
R = 'docs/measurements/2026-12-12_v0.7.4-release/results.md'
S7 = 'docs/measurements/2026-12-09_v0.7-release/suite/results.md'
E = []
def e(a, b): E.append((a, b))

e("""**Where the numbers come from.** Every number about Inkwell in this README was measured with **Inkwell v0.7.0** on
the machine described [below](#machine), unless the sentence says otherwise. Each measurement has its own folder
with the raw output, the exact commands and the state of the GPU during the run:
[docs/measurements/2026-12-09_v0.7-release](docs/measurements/2026-12-09_v0.7-release/suite/results.md). The llama.cpp numbers come from two public builds measured on
2026-12-10 on the same PC: the official release v1.1.1 and Unsloth's build b13075
([data](docs/measurements/2026-12-09_v0.7-release/llamacpp/results.md)).""",
f"""**Where the numbers come from.** Every number about Inkwell's CUDA engine in this README was measured with
**Inkwell v0.7.4** on the machine described [below](#machine), unless the sentence says otherwise: a few measurements
of v0.7.0 stay where 0.7.4 runs the same code (every expert on the card), and each of them says so. Each measurement
has its own folder with the raw output, the exact commands and the state of the GPU during the run:
[docs/measurements/2026-12-12_v0.7.4-release]({R}). The llama.cpp numbers come from the two newest public builds on
2026-12-12, measured the same day on the same PC: the official build b13171 and Unsloth's build b13146
([data]({R}#fast-file-at-the-same-bits)).""")

e("""**On a Mac.** Since 0.7.1 Inkwell has an engine for Macs with Apple chips (Metal); the CUDA engine is the same code as
in 0.7.0, so the numbers above still hold for it. The Mac numbers were measured with **Inkwell v0.7.3** on an M5 Pro
with 24 GB:""",
"""**On a Mac.** Since 0.7.1 Inkwell has an engine for Macs with Apple chips (Metal). The Mac numbers were measured with
**Inkwell v0.7.3** on an M5 Pro with 24 GB (0.7.4 does not change what the Metal engine computes):""")

e("""  memory cost nothing measurable against 16-bit memory, and 4-bit memory costs +0.0009 nats per token
  ([measurement 2](""", """  memory cost nothing measurable against 16-bit memory, and 4-bit memory costs +0.0009 nats per token
  ([measured with v0.7.0](""")

e("""- **do not read the same text twice**: the state after a long prompt is saved to disk; after a restart, a
  128K-token conversation is restored from disk in 0.8 s
  ([measurement 6](docs/measurements/2026-12-09_v0.7-release/suite/results.md#6-resume-after-a-restart-130676-tokens-one-run));""",
f"""- **do not read the same text twice**: the state after a long prompt is saved to disk; after a restart, a
  128K-token conversation is answered from the disk cache 2.9 s after the server is up
  ([resume]({R}#resume-after-a-restart));""")

e("""Two llama.cpp builds, because they differ a lot in prompt reading: the official release v1.1.1 and
Unsloth's build b13075, which reads prompts 1.3-2.1 times as fast as the official one
([data](docs/measurements/2026-12-09_v0.7-release/llamacpp/results.md)).""",
f"""Two llama.cpp builds, because they differ a lot in prompt reading: the official build b13171 and
Unsloth's build b13146, which reads prompts 1.2-2.1 times as fast as the official one
([data]({R}#fast-file-at-the-same-bits)).""")

e("""  of the two, it reads prompts 1.17-1.41 times as fast and generates 1.14-1.61 times as fast, from 32K to 256K tokens.
- **Precise mode (official NVFP4): it depends on the text.** Neither engine fits this file on a 16 GB card; both keep
  some experts in the PC's memory (llama.cpp with `-ncmoe 2`, its fastest setting). On 32K tokens of source code
  Inkwell reads 4% faster than Unsloth's build and 29% faster than the official one, but generates 6% and 4% slower.
  On five short public requests (2-5K tokens: code review, a C function, a translation, a table, tools) it reads
  14% faster and generates 21% faster than Unsloth's build. On an opening of *I promessi sposi* it reads 9% faster
  and generates 2% faster.
- **Resuming after a restart: Inkwell needs no action from the client.** A 128K-token conversation is answered
  9.2 s after the server starts, with 8-bit or 4-bit memory. llama.cpp (official build) read it again in 229 s, or
  took 13.0 / 12.6 s when the slot was saved and restored by hand.
- **Long context:** both engines start with 393,216 tokens and 4-bit memory; with a short prompt Inkwell generates
  at 58.0 tokens/s and llama.cpp (official) at 60.2. With 8-bit memory and 327,680 tokens Inkwell generates at 36.6
  and llama.cpp at 10.1.
- **Finding a fact in a long text:** needle in a haystack, 21 tests from 32K to 256K tokens: llama.cpp (official) 21
  of 21, Inkwell 19 of 21. Both misses are at 32K and stopped at the 600-token answer limit while still reasoning;
  repeated 5 times each, Inkwell v0.7 found 28 of 30 and v0.6 29 of 30 ([details](#validation)).""",
f"""  of the two, it reads prompts 1.10-1.39 times as fast and generates 1.09-1.57 times as fast, from 32K to 256K tokens.
- **Precise mode (official NVFP4): Inkwell generates faster, Unsloth's build reads faster.** Neither engine fits this
  file on a 16 GB card; both keep some experts in the PC's memory (llama.cpp with `-ncmoe 1`, its fastest setting
  here; Inkwell moves them between RAM and the card as the text needs them). On 32K tokens of source code Inkwell
  generates 11% faster than Unsloth's build and 17% faster than the official one; it reads 10% slower than Unsloth's
  build and 11% faster than the official one ([data]({R}#precise-file-32k-tokens-of-source-code)). On five short
  public requests (2-5K tokens: code review, a C function, a translation, a table, tools) it generates 13% faster and
  reads 3% slower than Unsloth's build; on an opening of *I promessi sposi* it generates 11% faster and reads 6%
  slower ([data]({R}#public-requests)).
- **Resuming after a restart: Inkwell needs no action from the client.** A 128K-token conversation is answered
  10.1 s after the server starts, with 8-bit or 4-bit memory. llama.cpp (official build) read it again in 222 s, or
  took 13.4 / 12.9 s when the slot was saved and restored by hand ([data]({R}#resume-after-a-restart)).
- **Long context:** both engines start with 393,216 tokens and 4-bit memory; with a short prompt Inkwell generates
  at 72.3 tokens/s and llama.cpp (official) at 68.8. With 8-bit memory and 327,680 tokens Inkwell generates at 58.9
  and llama.cpp at 7.6 ([data]({R}#long-contexts)).
- **Finding a fact in a long text:** needle in a haystack, 21 tests from 32K to 256K tokens: Inkwell 20 of 21,
  llama.cpp (official) 19 of 21. Every miss stopped at the 600-token answer limit while still reasoning; repeated 5
  times each, the 32K tests found it 28 times of 30 with Inkwell ([details](#validation)).""")

e("""- Inkwell finds it in its disk cache and answers in **9.2 s** with either 8-bit or 4-bit memory;
- llama.cpp (official build) reads it again from the start: **229 s** (8 bits). It took 13.0 s when the slot had been
  saved by hand before the shutdown (`/slots/0?action=save`, 6.7 s) and restored after the start.""",
"""- Inkwell finds it in its disk cache and answers in **10.1 s** with either 8-bit or 4-bit memory;
- llama.cpp (official build) reads it again from the start: **222 s** (8 bits). It took 13.4 s when the slot had been
  saved by hand before the shutdown (`/slots/0?action=save`, 6.8 s) and restored after the start.""")

e("""| reading the code once | 131,072 / 1,335 = 98 s | 131,072 / 600 = 218 s | 131,072 / 1,477 = 89 s | 131,072 / 603 = 217 s |
| writing the answers | 24,000 / 52.5 = 457 s | 24,000 / 42.6 = 563 s | 24,000 / 59.9 = 401 s | 24,000 / 42.3 = 567 s |
| 3 resumes | 3 × 9.2 = 28 s | 3 × 229.1 = 687 s (3 × 19.7 = 59 s with the slot by hand) | 3 × 9.2 = 28 s | 3 × 229.3 = 688 s (3 × 16.2 = 49 s with the slot by hand) |
| **total** | **583 s (9.7 min)** | **1,469 s (24.5 min)**; 841 s (14.0 min) with the slot by hand | **517 s (8.6 min)** | **1,473 s (24.5 min)**; 833 s (13.9 min) with the slot by hand |

The llama.cpp resume with the slot by hand is the save before the shutdown plus the measured time from start to
answer (6.7 + 13.0 s at 8 bits, 3.6 + 12.6 s at 4 bits). With Unsloth's build the first two rows would be shorter:
131,072 / 1,036 = 127 s and 24,000 / 43.9 = 547 s at 8 bits.""",
"""| reading the code once | 131,072 / 1,336 = 98 s | 131,072 / 622 = 211 s | 131,072 / 1,476 = 89 s | 131,072 / 622 = 211 s |
| writing the answers | 24,000 / 52.5 = 457 s | 24,000 / 43.4 = 553 s | 24,000 / 60.0 = 400 s | 24,000 / 43.2 = 556 s |
| 3 resumes | 3 × 10.1 = 30 s | 3 × 221.8 = 665 s (3 × 20.2 = 61 s with the slot by hand) | 3 × 10.1 = 30 s | 3 × 220.6 = 662 s (3 × 16.8 = 50 s with the slot by hand) |
| **total** | **585 s (9.8 min)** | **1,429 s (23.8 min)**; 825 s (13.8 min) with the slot by hand | **519 s (8.7 min)** | **1,429 s (23.8 min)**; 817 s (13.6 min) with the slot by hand |

The llama.cpp resume with the slot by hand is the save before the shutdown plus the measured time from start to
answer (6.8 + 13.4 s at 8 bits, 3.9 + 12.9 s at 4 bits). With Unsloth's build the first two rows would be shorter:
131,072 / 1,060 = 124 s and 24,000 / 45.6 = 526 s at 8 bits.""")

e("""- quality, at 49,152 tokens against 16-bit memory with the same weights
  ([measurement 2](""", """- quality, at 49,152 tokens against 16-bit memory with the same weights
  ([measured with v0.7.0, the same code in 0.7.4](""")

e("""- speed at 262,144 tokens ([measurement 3](docs/measurements/2026-12-09_v0.7-release/suite/results.md#3-fast-mode-with-256k-tokens-3-runs)), prompt / generation in
  tokens/s: Inkwell 8-bit 777 / 31.0 (1.93 GiB of experts in system memory), mixed 935 / 48.7, 4-bit 937 / 50.5 (all
  on the card). llama.cpp 4-bit: Unsloth's build 800 / 31.3, the official one 379 / 31.2.""",
f"""- speed at 262,144 tokens ([data]({R}#fast-file-at-the-same-bits)), prompt / generation in tokens/s: Inkwell 8-bit
  788 / 37.8 (1.93 GiB of experts in system memory), mixed 929 / 48.8, 4-bit 931 / 50.5 (all on the card). llama.cpp
  4-bit: Unsloth's build 785 / 32.2, the official one 382 / 31.0. With 8-bit memory llama.cpp does not fit with every
  layer on the GPU: the Windows driver moves the rest to shared system memory without an error, and the official
  build then reads at about 50 tokens/s. With some experts on the CPU it reads 715 / 29.4 (Unsloth's build,
  `-ncmoe 2`) and 291 / 19.6 (official, `-ncmoe 8`).""")

e("""**3. A project beyond 300K tokens** ([measurement 8](docs/measurements/2026-12-09_v0.7-release/suite/results.md#8-largest-contexts-ud-iq3_xxs-one-short-request-one-run)).
With every layer on the GPU, Inkwell starts with 327,680 and 393,216 tokens: with 4-bit memory 0.39 and 1.02 GiB of
experts go to system memory and a short prompt generates at 73.1 and 58.0 tokens/s; with 8-bit memory 2.98 and 4.05
GiB (36.6 and 31.7 tokens/s). With the 393,216-token context full and 4-bit memory Inkwell reads at 758 tokens/s and
generates at 36.9 ([measurement 11](docs/measurements/2026-12-09_v0.7-release/suite/results.md#11-fast-mode-with-393216-tokens-q4-3-runs)). llama.cpp (official) also starts
with 327,680 and 393,216 tokens and 4-bit memory (short prompt: 61.1 and 60.2 tokens/s), and with 327,680 and 8-bit
memory at 10.1 tokens/s; it was not measured with these contexts full.""",
f"""**3. A project beyond 300K tokens** ([data]({R}#long-contexts)).
With every layer on the GPU, Inkwell starts with 327,680 and 393,216 tokens: with 4-bit memory 0.39 and 1.02 GiB of
experts go to system memory and a short prompt generates at 75.0 and 72.3 tokens/s; with 8-bit memory 2.98 and 4.05
GiB (58.9 and 51.0 tokens/s). With the 393,216-token context full and 4-bit memory Inkwell reads at 767 tokens/s and
generates at 41.4 (3 runs). llama.cpp (official) also starts with 327,680 and 393,216 tokens and 4-bit memory (short
prompt: 67.9 and 68.8 tokens/s), and with 327,680 and 8-bit memory at 7.6 tokens/s, because part of it is in shared
system memory; it was not measured with these contexts full.""")

e("""Prompt / generation in tokens/s, median of 3 runs. Inkwell v0.7.0: `bench/bench.ps1 speed` at 32K and 128K,
`inkwell matrix` at 256K ([measurements 0, 3 and 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)). llama.cpp: llama-server's own timings, the same corpus,
2026-12-10 ([data](docs/measurements/2026-12-09_v0.7-release/llamacpp/results.md)).

| one RTX 5060 Ti 16 GB, same file | Inkwell 0.7 | llama.cpp, Unsloth b13075 | llama.cpp, official v1.1.1 |
|---|---|---|---|
| **fast file** (UD-IQ3_XXS), **8-bit memory**, 32K tokens | 1,888 / 68.1 | 1,344 / 59.9 | 1,072 / 57.2 |
| 8-bit memory, 128K tokens | 1,335 / 52.5 | 1,036 / 43.9 | 600 / 42.6 |
| 8-bit memory, 256K tokens | 777 / 31.0 (1.93 GiB of experts in system memory) | not measured | not measured |
| **4-bit memory**, 32K tokens | 1,894 / 71.1 | 1,366 / 59.1 | 1,071 / 57.4 |
| 4-bit memory, 128K tokens | 1,477 / 59.9 | 1,064 / 43.4 | 603 / 42.3 |
| 4-bit memory, 256K tokens | 937 / 50.5 | 800 / 31.3 | 379 / 31.2 |
| mixed memory (Inkwell only), 32K / 128K / 256K | 1,890 / 70.3, 1,474 / 58.7, 935 / 48.7 | does not have this format | does not have this format |
| **precise file** (official NVFP4), 8-bit memory, 32K tokens of source code | 1,269 / 45.1 | 1,225 / 47.8 (`-ncmoe 2`) | 986 / 46.9 (`-ncmoe 2`) |
| precise file, five public requests of 2-5K tokens, mean | 1,278 / 63.1 | 1,121 / 52.3 | 1,052 / 51.0 |
| a 128K-token conversation after a restart, server start included | 9.2 s at 8 and 4 bits, automatic | not measured | 13.0 s and 12.6 s with the slot saved and restored by hand; 229 s otherwise |
| needle in a haystack, 32K to 256K, depths 10/50/90% | 19 of 21 (see [Validation](#validation)) | not measured | 21 of 21 |
| largest context with every layer on the GPU, 4-bit memory, short prompt | 393,216 tokens, 58.0 tokens/s | not measured | 393,216 tokens, 60.2 tokens/s |

The Inkwell numbers of the public requests were measured on 2026-12-09, those of llama.cpp on 2026-12-10, on the same
PC with the same files.""",
f"""Prompt / generation in tokens/s, 2026-12-12 ([data]({R})). Inkwell v0.7.4: `inkwell matrix`; median of 3 runs in
the precise rows and at 256K with 8-bit memory, where experts are in system memory and the expert cache works; one
run in the other fast rows, where every expert stays on the card and the code is the one of 0.7.0. llama.cpp:
llama-server's own timings, the same corpus, median of 3 runs alternated with the other build; before every cell
the smallest `-ncmoe` that leaves 400 MiB of VRAM free was found (0 everywhere except where written).

| one RTX 5060 Ti 16 GB, same file | Inkwell 0.7.4 | llama.cpp, Unsloth b13146 | llama.cpp, official b13171 |
|---|---|---|---|
| **fast file** (UD-IQ3_XXS), **8-bit memory**, 32K tokens | 1,885 / 68.0 | 1,393 / 62.2 | 1,136 / 60.2 |
| 8-bit memory, 128K tokens | 1,336 / 52.5 | 1,060 / 45.6 | 622 / 43.4 |
| 8-bit memory, 256K tokens | 788 / 37.8 (1.93 GiB of experts in system memory) | 715 / 29.4 (`-ncmoe 2`) | 291 / 19.6 (`-ncmoe 8`) |
| **4-bit memory**, 32K tokens | 1,896 / 71.1 | 1,401 / 62.6 | 1,135 / 59.6 |
| 4-bit memory, 128K tokens | 1,476 / 60.0 | 1,065 / 44.9 | 622 / 43.2 |
| 4-bit memory, 256K tokens | 931 / 50.5 | 785 / 32.2 | 382 / 31.0 |
| mixed memory (Inkwell only), 32K / 128K / 256K | 1,891 / 70.3, 1,473 / 58.7, 929 / 48.8 | does not have this format | does not have this format |
| **precise file** (official NVFP4), 8-bit memory, 32K tokens of source code | 1,268 / 59.8 | 1,407 / 53.7 (`-ncmoe 1`) | 1,146 / 50.9 (`-ncmoe 1`) |
| precise file, five public requests of 2-5K tokens, mean | 1,340 / 68.8 | 1,375 / 61.1 | 1,328 / 56.8 |
| a 128K-token conversation after a restart, server start included | 10.1 s at 8 and 4 bits, automatic | not measured | 13.4 s and 12.9 s with the slot saved and restored by hand; 222 s otherwise |
| needle in a haystack, 32K to 256K, depths 10/50/90% | 20 of 21 (see [Validation](#validation)) | not measured | 19 of 21 |
| largest context with every layer on the GPU, 4-bit memory, short prompt | 393,216 tokens, 72.3 tokens/s | not measured | 393,216 tokens, 68.8 tokens/s |

All the numbers of this table were measured on 2026-12-12, on the same PC with the same files.""")

e("""Windows 11, with 0.9-1.8 GB of
> VRAM held by the desktop and no other engine running.""", """Windows 11, with 0.4-0.7 GB of
> VRAM held by the desktop and no other engine running.""")

e("""- resumes a 128K-token conversation 9.2 s after a restart, by itself and with any client (llama.cpp: 229 s, or
  13.0 s with a slot saved and restored by hand);
- in fast mode reads prompts 1.17-1.41 times as fast and generates 1.14-1.61 times as fast as the faster llama.cpp
  build measured, from 32K to 256K tokens, with the memory at the same number of bits; in precise mode it reads
  faster and generates faster or slower depending on the text (from −6% to +21%);""",
"""- resumes a 128K-token conversation 10.1 s after a restart, by itself and with any client (llama.cpp: 222 s, or
  13.4 s with a slot saved and restored by hand);
- in fast mode reads prompts 1.10-1.39 times as fast and generates 1.09-1.57 times as fast as the faster llama.cpp
  build measured, from 32K to 256K tokens, with the memory at the same number of bits; in precise mode it generates
  11-13% faster than that build and reads 3-10% slower, depending on the text;""")

e("""- found the hidden fact in 19 of 21 needle-in-a-haystack tests, from 32K to 256K tokens (llama.cpp: 21 of 21); the two
  misses ran out of answer tokens while reasoning;
- has a precise mode at 97.34% same top-1 token and +0.0015 nats per token against the 8-bit reference (16-bit
  memory; 97.21% and +0.0018 with mixed memory);
- has an ultra-fast mode that uses 11.1 GiB of VRAM with 32K tokens, meant for 12 GB cards (not tested on one);""",
"""- found the hidden fact in 20 of 21 needle-in-a-haystack tests, from 32K to 256K tokens (llama.cpp: 19 of 21); every
  miss ran out of answer tokens while reasoning;
- has a precise mode at 97.25% same top-1 token and +0.0019 nats per token against the 8-bit reference (16-bit
  memory; 97.20% and +0.0012 with mixed memory);
- has an ultra-fast mode that uses 11.1 GiB of VRAM with 32K tokens (measured with v0.7.0), meant for 12 GB cards (not
  tested on one);""")

e("""| fast model | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11.7 GB) | fits entirely in the card (14.6 GiB of VRAM with 32K tokens);""",
"""| fast model | `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11.7 GB) | fits entirely in the card (14.5 GiB of VRAM with 32K tokens and mixed memory);""")
e("""(11.1 GiB of VRAM with 32K tokens; not tested on a 12 GB card)""", """(11.1 GiB of VRAM with 32K tokens, measured with v0.7.0; not tested on a 12 GB card)""")
e("""the closest to the 8-bit reference (97.34% same top-1 token, against 95.94% for the fast model)""",
"""the closest to the 8-bit reference (97.25% same top-1 token, against 95.92% for the fast model)""")
e("""| memory compression (`--kv`) | `mix` | no measurable difference from 16-bit memory at 49K tokens,""",
"""| memory compression (`--kv`) | `mix` | no measurable difference from 16-bit memory at 49K tokens (v0.7.0),""")

e("""| yes: 14.6 GiB of VRAM with 32K tokens and mixed memory |""", """| yes: 14.5 GiB of VRAM with 32K tokens and mixed memory |""")
e("""| no (not measured with v0.6) |""", """| no (not measured) |""")
e("""| yes: 11.1 GiB of VRAM with 32K tokens, 12.5 GiB with 128K (mixed memory) |""",
"""| yes: 11.1 GiB of VRAM with 32K tokens, 12.5 GiB with 128K (mixed memory; measured with v0.7.0) |""")
e("""With v0.6 it agrees with UD-Q8_K_XL
on 97.34% of the next tokens with 16-bit memory ([Benchmarks](#benchmarks)); UD-Q4_K_XL was not measured with v0.6 or v0.7.""",
"""With v0.7.4 it agrees with UD-Q8_K_XL
on 97.25% of the next tokens with 16-bit memory ([Benchmarks](#benchmarks)); UD-Q4_K_XL was not measured.""")

e("""  mixed memory, it generates at 72.5 tokens/s against 70.3 for the fast mode and uses 11.1 GiB of VRAM against
  14.6 ([measurements 0 and 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)), but it agrees less with the
  reference: 92.2% same top-1 token against 96.0%, so about one prediction in 13 differs, against one in 25
  ([measurement 1](docs/measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)).""",
f"""  mixed memory, it generates at 72.5 tokens/s against 70.3 for the fast mode and uses 11.1 GiB of VRAM against
  14.6 ([measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md); both stay on the card, so
  0.7.4 runs the same code), but it agrees less with the reference: 92.3% same top-1 token against 95.9%, so about one
  prediction in 13 differs, against one in 25 ([quality]({R}#quality)).""")

e("""| `--kv` | bytes per token | at 49,152 tokens, against `f16` with the same weights ([measurement 2](""",
"""| `--kv` | bytes per token | at 49,152 tokens, against `f16` with the same weights ([measured with v0.7.0](""")

e("""again. Measured after a restart with a 130,676-token conversation ([measurement 6](docs/measurements/2026-12-09_v0.7-release/suite/results.md#6-resume-after-a-restart-130676-tokens-one-run)):
the state is restored in 0.77 s with 8-bit memory and 0.62 s with 4-bit memory, where reading the text had taken 123.7
and 97.9 s; the files take 3.04 GB and 2.73 GB.""",
f"""again. Measured after a restart with a 130,676-token conversation ([resume]({R}#resume-after-a-restart)): the
first request after the restart, state restored from disk included, takes 2.9 s with 8-bit and with 4-bit memory, where
reading the text had taken 124.3 and 99.0 s; the files take 3.04 GB and 2.73 GB.""")

e("""In the picture: Inkwell 0.7 in precise mode with a 64K context, token by token with no pause, while it answers a
4,327-token request. The orange marks on the map are the 427 least used experts, kept in RAM.""",
"""In the picture: Inkwell 0.7 in precise mode with a 64K context, token by token with no pause. The orange marks on
the map are the experts kept in RAM.""")

e("""Measured with a 929-token prompt and 256
generated tokens, median of 3 requests ([measurement 10](docs/measurements/2026-12-09_v0.7-release/suite/results.md#10-cost-of-an-open-console-929-token-prompt-256-generated-3-runs)):
console closed 75.9 tokens/s, open in cumulative mode 74.8 (−1.5%), open in token-by-token mode with no pause 72.5
(−4.4%).""",
f"""Measured in precise mode with a 929-token
prompt and 256 generated tokens, median of 3 requests ([console cost]({R}#console-cost)): console closed 74.1
tokens/s, open in cumulative mode 73.1 (−1.3%), open in token-by-token mode with no pause 70.8 (−4.5%).""")

e("""([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md)): 156,672 tokens for the""",
"""([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md), v0.7.0; the plan did not
change in 0.7.4): 156,672 tokens for the""")

e("""**What v0.7 changes for a harness.** An agent loop reads new tokens at every round (tool results, files, the summary
after a compaction), so prompt reading matters as much as generation. In precise mode v0.7 reads prompts 1.5-1.8
times as fast as v0.6 with the same weights; generation is about the same on long code and faster on chat requests.""",
f"""**What v0.7 changes for a harness.** An agent loop reads new tokens at every round (tool results, files, the summary
after a compaction), so prompt reading matters as much as generation. In precise mode v0.7 reads prompts 1.5-1.8
times as fast as v0.6 with the same weights, and 0.7.4 generates faster whenever experts are in RAM: 59.8 tokens/s at
32K, 42.6 at 128K and 49.7 on a 99,206-token book, with 8-bit memory ([data]({R}#precise-mode-at-32k-and-128k)).""")

e("""chip and multiplies them on the card's tensor cores. In fast mode it reads prompts 1.17-1.41 times as fast as the
faster llama.cpp build measured, from 32K to 256K tokens (same bits). In precise mode part of the experts is in
system memory: v0.7 copies them to the card in bulk while a prompt is read, and reads 32K tokens of source code at
1,269 tokens/s against 1,225 for Unsloth's llama.cpp build and 986 for the official one""",
"""chip and multiplies them on the card's tensor cores. In fast mode it reads prompts 1.10-1.39 times as fast as the
faster llama.cpp build measured, from 32K to 256K tokens (same bits). In precise mode part of the experts is in
system memory: Inkwell copies them to the card in bulk while a prompt is read, and reads 32K tokens of source code at
1,268 tokens/s against 1,407 for Unsloth's llama.cpp build and 1,146 for the official one""")

e("""(UD-Q8_K_XL, 8 bits) with 16-bit memory, on 32,768 tokens of the llama.cpp sources
([measurement 1](docs/measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)):""",
f"""(UD-Q8_K_XL, 8 bits) with 16-bit memory, on 32,768 tokens of the llama.cpp sources
([quality]({R}#quality)):""")

e("""With 16-bit memory: precise file 97.34%
   same top-1 token and +0.0015; the 3-bit fast file 95.94% and +0.0058; the 2-bit ultra-fast file 92.16% and
   +0.0259 ([measurement 1](docs/measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)). Three identical runs of the same setting differ by up
   to 0.0011, so differences smaller than that are not differences.""",
f"""With 16-bit memory: precise file 97.25%
   same top-1 token and +0.0019; the 3-bit fast file 95.92% and +0.0061; the 2-bit ultra-fast file 92.21% and
   +0.0263 ([quality]({R}#quality)). Three runs of the precise file with 8-bit memory gave 97.25-97.32% and +0.0008
   to +0.0016, so differences smaller than about 0.001 are not differences.""")

e("""   difference from 16-bit memory and 4-bit memory costs +0.0009 (+0.0008 to +0.0014 in three runs,
   [measurement 2](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens));
   the fast file costs +0.0043 more than the precise one (0.0058 − 0.0015, measurement 1).""",
"""   difference from 16-bit memory and 4-bit memory costs +0.0009 (+0.0008 to +0.0014 in three runs,
   [measured with v0.7.0](docs/measurements/2026-12-09_v0.7-release/suite/results.md#2-cost-of-the-compressed-kv-ud-iq3_xxs-against-its-own-f16-49152-tokens));
   the fast file costs +0.0042 more than the precise one (0.0061 − 0.0019, with 16-bit memory).""")

e("""   [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7).""",
"""   [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7.x).""")

e("""the sums happen in a fixed order) the quality numbers of 0.7 are identical to those of 0.6, digit for digit
   (97.32% and +0.00125 with 16-bit memory;
   [measurement I](docs/measurements/2026-12-09_v0.7-stage-experts/results.md#2-correctness-ppl-with-inkwell_no_splitk1-rawppl)).""",
f"""the sums happen in a fixed order) the quality numbers of 0.7.4, with the expert cache moving experts, are identical
   to those of 0.6, digit for digit (97.32% and +0.00125 with 16-bit memory, two runs; [quality]({R}#quality)).""")

e("""tokens about 1.4 GiB of experts do not fit.""", """tokens and 8-bit memory 1.64 GiB of experts (392 of them) do not fit.""")

e("""writing ran at 65.6-67.8 tokens/s (median of 3 runs) in every turn of both ([measurement](docs/measurements/2026-12-12_expert-lru/results.md)).""",
"""writing ran at 65.6-67.8 tokens/s (median of 3 runs) in every turn of both ([measurement](docs/measurements/2026-12-12_expert-lru/results.md),
with the code of 0.7.4 built before the release).""")

e("""| test | v0.6 | v0.7 |
|---|---|---|
| 32K tokens of source code (`bench`) | 811 / 44.8 | 1,269 / 45.1 |
| 128K tokens of source code | 485 / 28.0 | 725 / 28.3 |
| *I promessi sposi*, 99,206 tokens, one request | 420 / 33.6 without the copy | 771 / 33.4 |

Sources: [suite, measurement 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md#4-precise-mode-official-nvfp4-3-runs) and
[public text](docs/measurements/2026-12-09_v0.7-release/public/results.md#the-book-with-and-without-the-block-copy-of-the-experts-in-ram). The last row
compares 0.7 with and without the copy (`INKWELL_NO_STAGE_EXPERTS=1`), mean of two runs.

Generation gains little on long source code, more on chat requests, which rarely pick the experts left in RAM. On
`rust-1`, a 3,640-token request to find a bug in a Rust file of this repository (public, in
[measurement F](docs/measurements/2026-12-08_v0.6-v07pre/F-tasks/)), generation went from 48.1 tokens/s with v0.6's
placement to 68.5 with v0.7's, and is 64.7 once the copy's two 128 MB buffers take their VRAM
([H2](docs/measurements/2026-12-08_v0.7-hot-experts/results.md), [I2](docs/measurements/2026-12-09_v0.7-stage-experts/results.md));
prompt reading went from 803 to 862 and then to 1,220.""",
f"""| test | experts in RAM | v0.7.4 |
|---|---|---|
| 32K tokens of source code | 2.09 GiB | 1,268 / 59.8 |
| 128K tokens of source code | 3.69 GiB | 724 / 42.6 |
| *I promessi sposi*, 99,206 tokens, one request, 128K context | | 845 / 49.7 with the copy, 414 / 50.2 without |

Sources: [precise file]({R}#precise-file-32k-tokens-of-source-code), [precise mode]({R}#precise-mode-at-32k-and-128k)
and [public book]({R}#public-book) (with and without the copy, `INKWELL_NO_STAGE_EXPERTS=1`, mean of two runs; the
RAM column counts the token-embedding table too, 0.24 GiB). The copy doubles prompt reading and does not change
generation. What each step gave, version by version, is in
[the history, chapter 8](docs/history.md#8-v07-the-experts-that-work-most-stay-on-the-card) and in the
[changelog](CHANGELOG.md).""")

e("""The method and the meaning of every column are in **[docs/benchmark.md](docs/benchmark.md)**; the raw data of
v0.7.0 are in [docs/measurements/2026-12-09_v0.7-release](docs/measurements/2026-12-09_v0.7-release/suite/results.md),""",
f"""The method and the meaning of every column are in **[docs/benchmark.md](docs/benchmark.md)**; the raw data of
v0.7.4 are in [docs/measurements/2026-12-12_v0.7.4-release]({R}) (those of v0.7.0, for the measurements not
repeated, in [docs/measurements/2026-12-09_v0.7-release](docs/measurements/2026-12-09_v0.7-release/suite/results.md)),""")

e("""| precise | official NVFP4 | 15.5 GiB (1.97 GiB in system memory: experts and the token-embedding table) | 1,310 tokens/s | 46.6 tokens/s | 97.21% | +0.0018 |
| fast | UD-IQ3_XXS | 14.6 GiB | 1,890 tokens/s | 70.3 tokens/s | 95.97% | +0.0060 |
| ultra-fast | UD-IQ2_XXS | 11.1 GiB | 1,580 tokens/s | 72.5 tokens/s | 92.24% | +0.0261 |

- Speeds and VRAM: median of 3 runs ([measurements 0 and 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)).
- Quality: one run per row against UD-Q8_K_XL with 16-bit memory ([measurement 1](docs/measurements/2026-12-09_v0.7-release/suite/results.md#1-quality)). Three identical
  runs of the fast mode with 4-bit memory gave ΔNLL between +0.0056 and +0.0067: differences smaller than about
  0.001 are noise.""",
f"""| precise | official NVFP4 | 15.4 GiB (1.97 GiB in system memory: experts and the token-embedding table) | 1,310 tokens/s | 62.2 tokens/s | 97.20% | +0.0012 |
| fast | UD-IQ3_XXS | 14.5 GiB | 1,891 tokens/s | 70.3 tokens/s | 95.92% | +0.0062 |
| ultra-fast | UD-IQ2_XXS | 11.1 GiB | 1,580 tokens/s | 72.5 tokens/s | 92.26% | +0.0261 |

- Speeds and VRAM ([data]({R})): precise, median of 3 runs; fast, one run (the same code as 0.7.0, which measured
  1,890 / 70.3 as the median of 3); ultra-fast, measured with v0.7.0
  ([measurement 4](docs/measurements/2026-12-09_v0.7-release/suite/results.md)), where 0.7.4 runs the same code.
- Quality: one run per row against UD-Q8_K_XL with 16-bit memory ([quality]({R}#quality)). Three runs of the precise
  mode with 8-bit memory gave ΔNLL between +0.0008 and +0.0016: differences smaller than about 0.001 are noise.""")

e("""  positions, both near-ties (measured with v0.6.0, [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7).""",
"""  positions, both near-ties (measured with v0.6.0, [measurement 9](docs/measurements/2026-12-05_v0.6/9-checks/results.md); not repeated with 0.7.x).""")

e("""  ([measurement 7](docs/measurements/2026-12-09_v0.7-release/suite/results.md#7-needle-in-a-haystack-ud-iq3_xxs-19-of-21-06-21-of-21)): 19 of 21. Every test from 64K to
  256K tokens found the needle; at 32K one test with 8-bit memory and one with 4-bit memory gave an empty answer.
  Repeated 5 times each ([7b](docs/measurements/2026-12-09_v0.7-release/suite/results.md#7b-the-32k-needle-tests-repeated-5-runs-each)), the 32K tests found it 28 times of
  30 with v0.7 and 29 of 30 with v0.6: every miss used up the 600-token answer limit while still reasoning, with the
  right code already written in the reasoning. llama.cpp v1.1.1 found 21 of 21 in the same tests.""",
f"""  ([quality]({R}#quality)): 20 of 21. Every test from 64K to 256K tokens found the needle; at 32K the test with
  4-bit memory and the needle at 10% gave an answer without the number. Repeated 5 times each, the 32K tests found it
  28 times of 30: every miss used up the 600-token answer limit while still reasoning. llama.cpp b13171 found 19 of 21
  in the same tests: it missed the 32K test with 8-bit memory and the needle at 10%, and the 256K test with 4-bit
  memory and the needle at 90%, both for the same reason.""")

for a, b in E:
    n = s.count(a)
    if n != 1:
        print("NOT UNIQUE/FOUND", n, repr(a[:90])); sys.exit(1)
    s = s.replace(a, b)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("ok", len(E))
