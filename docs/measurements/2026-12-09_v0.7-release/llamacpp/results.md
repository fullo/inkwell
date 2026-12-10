# llama.cpp on the tests quoted in the README (2026-12-10)

Same PC, model files, prompts and client scripts as `../suite`. Two public builds, with links and hashes in `../models.md`:
- **official**: llama.cpp v1.1.1 (b12977, commit 1579b02);
- **Unsloth**: b13075-mix-55ce265 (source commit a572258), upstream b13075 with Unsloth's additions.

Always `-ngl 999 -fa on -np 1`, everything else at its default. Tokens/s, median of 3 (range). The official
build's raw data are in this folder, Unsloth's in `unsloth-b13075/`.

## Fast weights (UD-IQ3_XXS), prompt / generation

| KV | context | official | Unsloth | Inkwell 0.7 |
|---|---|---|---|---|
| q8 | 32K | 1,072 (1,063-1,077) / 57.2 (55.9-57.3) | 1,344 (1,323-1,346) / 59.9 (59.3-60.6) | 1,888 / 68.1 |
| q8 | 128K | 600 (595-601) / 42.6 (42.0-42.6) | 1,036 (1,034-1,036) / 43.9 (42.5-44.0) | 1,335 / 52.5 |
| q4 | 32K | 1,071 (1,067-1,073) / 57.4 (54.6-57.6) | 1,366 (1,350-1,368) / 59.1 (56.3-60.1) | 1,894 / 71.1 |
| q4 | 128K | 603 (602-603) / 42.3 (41.9-42.7) | 1,064 (1,045-1,065) / 43.4 (42.8-43.4) | 1,477 / 59.9 |
| q4 | 256K | 379 (379-379) / 31.2 (31.1-31.3) | 800 (800-800) / 31.3 (31.3-31.4) | 937 / 50.5 |

The two builds generate at nearly the same speed but read prompts very differently: at 256K Unsloth's is 2.1 times as fast as the official one.
The cause was not looked into. Against Unsloth's build, Inkwell reads 1.17 to 1.40 times as fast and generates 1.14 to 1.61 times as fast.

## Precise weights (official NVFP4), KV q8, 32K

| | prompt | generation |
|---|---|---|
| official, `-ncmoe 3` | 901 (866-902) | 43.7 (43.1-43.7) |
| official, **`-ncmoe 2`** | 986 (977-996) | 46.9 (46.4-47.1) |
| official, `-ncmoe 0` (does not fit) | 21 (21-21) | 9.7 (9.6-9.7) |
| Unsloth, `-ncmoe 3` | 1,096 (1,061-1,119) | 45.0 (43.4-45.9) |
| Unsloth, **`-ncmoe 2`** | 1,225 (1,209-1,244) | **47.8** (47.1-48.9) |
| Inkwell 0.7 | **1,269** (1,268-1,269) | 45.1 (44.5-45.3) |

**On this text both llama.cpp builds generate faster than Inkwell**, by 4% and 6%. Inkwell reads the prompt 29% faster than the official build and 4% faster than
Unsloth's. The older Unsloth build of the 0.6 comparison (b12858) did 1,336 and 49.2 here: faster than Inkwell 0.7 in both. `-ncmoe 1` was not tried.

## Precise weights, the public requests, `-ncmoe 2`, two runs, prompt / generation

| | official | Unsloth | Inkwell 0.7 |
|---|---|---|---|
| mean of the five requests of K | 1,052 / 51.0 | 1,121 / 52.3 | 1,278 / 63.1 |
| opening of *I promessi sposi* | 1,103 / 50.6 | 1,210 / 52.1 | 1,323 / 52.9 |

The Inkwell numbers are from `../K` and `../public`, measured on 9 December.

## Needle in a haystack, UD-IQ3_XXS: 21 of 21

| KV | 32K | 64K | 128K | 256K |
|---|---|---|---|---|
| q8_0 | 3/3 (34-39 s) | 3/3 (83-84 s) | 3/3 (224-229 s) | |
| q4_0 | 3/3 (34-36 s) | 3/3 (80-83 s) | 3/3 (222-225 s) | 3/3 (698-708 s) |

Inkwell 0.7 found 19 of 21 in the same test (`../suite/results.md`, 7 and 7b). Official build only.

## Resume after a restart, 130,676 tokens, one run, official build only

| | q8_0 | q4_0 | Inkwell 0.7, q8 / q4 |
|---|---|---|---|
| first request | 220.3 s | 219.8 s | 123.7 / 97.9 s |
| from start to answer, state saved and restored by hand (`/slots`) | 13.0 s | 12.6 s | 9.2 / 9.2 s (automatic) |
| from start to answer, nothing saved | 229.1 s | 229.3 s | |

## Largest contexts, UD-IQ3_XXS, one short request, one run, official build only

| KV | context | starts | generation | Inkwell 0.7 |
|---|---|---|---|---|
| q8_0 | 262,144 | yes | 64.1 | not measured with a short prompt |
| q8_0 | 327,680 | yes | 10.1 | 36.6 |
| q4_0 | 327,680 | yes | 61.1 | 73.1 |
| q4_0 | 393,216 | yes | **60.2** | 58.0 |

In these runs the VRAM was full (15.9 GiB). llama.cpp was not tested with these contexts full, only q4 at 256K (first table).

## How to reproduce
`scripts/llama.sh` (official) and `llama_unsloth.sh`, `llama_unsloth2.sh` (Unsloth) have every command, with the paths of the measurement PC. For example, with the corpus from `bench/bench.ps1 corpus`:

```bash
llama-server -m <UD-IQ3_XXS.gguf> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 --port 8096
python scripts/ll_speed.py http://127.0.0.1:8096 bench/corpus/llama.cpp 32768 3 out.jsonl q8_0
```
Use `-c` = context + 1024. The precise runs add `-ncmoe 2`. The official UD-IQ3_XXS runs need the current file (revision 8078d14): v1.1.1 does not load the earlier
one. The needle, resume and request scripts are those of `../suite` and `../public`.
