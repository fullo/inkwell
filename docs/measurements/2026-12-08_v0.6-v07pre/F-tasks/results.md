# Measure F: expert usage over 8 tasks (48 requests), Inkwell v0.6.0 precise mode, 2026-12-08

## Conditions
- **Binary:** Inkwell v0.6.0, `F:\claude\v06doc\target\release\inkwell.exe`, md5 50231bb042a0fbedf54ded0495cfea33, commit f6434e1.
- **GPU:** RTX 5060 Ti 16 GB, driver 621.47.
- **VRAM held by other programs:** 1,757 MiB before the server started, more than 1.5 GB (desktop apps). After the run, with no inkwell process left, nvidia-smi showed 3,666–4,174 MiB. Something else on the PC took GPU memory meanwhile; the measured counts do not depend on it.
- **Other engines:** no other inkwell, inkling, llama-server or Ollama process ran (checked before starting). Ollama was not running.
- **Standby:** the same keepawake (SetThreadExecutionState) ran for the whole measurement, then closed. powercfg was not touched (AC standby 0x384 = 900 s, before and after).
- **Server:** run from `F:\claude\v07pre\F`. Startup, as in measure E:
  - `weights in RAM (PCIe): 5 expert tensors, 1.78 GiB (free VRAM 14.81 GiB, KV+buffers 2.30 GiB)`
  - KV `Mix(8192)`, `prefill chunk: 512 tokens`, `Precise mode ready in 38.8s (context 65536)`.

```
inkwell.exe serve --mode precise --port 8099 --model <Unsloth cache>\Inkling-2-Mini-UD-IQ3_XXS.gguf --model-precise F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf
```

- **Client:** `scripts\run_f.py`. Before the first measured request it sent one warm-up request ("Ciao", 8 tokens), because routing is recorded from the next request after the console opens. Then, for each prompt:
  1. POST `/v1/inkwell/console {"mode":"cumulative","reset":true}`
  2. GET telemetry (before)
  3. POST `/v1/chat/completions` (temperature 0, max_tokens 500, not streamed; `tools` for the strumenti category)
  4. GET telemetry (after)
  5. Save after − before of `routing.total_prefill` and `total_decode` (48 visits × 128) to `F\req\<id>.json`, with category, id, usage, finish reason, tool calls and the first 300 characters of the answer.
  - A background thread polled the telemetry every second for the whole run (`F\polls.json`).
- **Checks:**
  - The reset zeroed the totals before every request (`reset_zeroed True` for 48 of 48).
  - Prefill sum = prompt tokens × 48 × 8 for 48 of 48 (no cached tokens).
  - Decode sum = completion tokens × 384 for the 42 requests stopped by `length` (500 tokens).
  - For the 6 `tool_calls` requests, decode sum = (completion tokens − 1) × 384. The last token (end of the tool call) does not go through a decode step.
- **Failed requests:** none.
- **Prompts:** `prompts_index.jsonl` (in this folder) holds the 48 records with category, id, instruction, bytes, and source file and lines for the public sources; the full prompts stay only on the measuring PC. `scripts\build_prompts.py` builds them; the excerpts are 5.3–9.8 KB.
  - **rust, cuda, analisi-documento, inglese-tecnico, strumenti:** Inference at tag v0.6.0 (`git show`).
  - **typescript:** inkpen (`F:\GitHub\inkpen`, working tree): `src/index.ts` at 3 points, `compaction.ts`, `fetch.ts`, `test/unit.test.ts`.
  - **corso:** one chapter each from 6 books of private course material (not included).
  - **dati-finanza:** tables and data exports of the same private material (not included).
  - **strumenti:** read_file / search / run_command tools, Italian instruction and an 8 KB excerpt of a nearby file. All 6 answered with a tool call (search ×5 with plausible patterns, run_command `cargo test` ×1); they generated 54–121 tokens.
- **Times:** 14.0–17.3 s per request (strumenti 6.4–7.7 s); prompt 1,998–4,347 tokens.

## Analysis
- **Script:** `scripts\analyze_f.py` (numpy, no GPU). Output: `F\analysis.md`.
- **Expert counts:** the 3 visits of layers 6–17 are summed, giving 24 × 128 = 3,072 experts of equal weight. Generation and prompt reading are analyzed separately.
- **"Share in RAM":** the share of a request's choices that falls on the cold set, meaning the B least used experts according to the reference requests. Ties are broken by expert index.
- **Today:** the 5 layers with an expert tensor in RAM (0, 1, 2, 18, 19) get exactly 10.42% of every request's choices (5/48, independent of the routing).

## Reading
- **A cold set from all tasks cuts slow reads by about 10×.** Built from all other requests (reference 4, budget 11% = 338 experts, about the same RAM as today's 1.78 GiB; 1.78 GiB (5 expert tensors) is the state of this server, KV mix and 64K context, while measurement A, KV q8 and 32K, has 1.42 GiB (4 tensors): both figures are right in their setting), it gets on average **1.01%** of the choices in generation and **1.18%** in reading, against 10.42% today. Worst request: 2.52% in generation (strumenti-3) and 2.85% in reading (corso-4).
  - *Note added after the measurement:* the 10× compares shares of expert choices, not bytes. Today a choice on a layer with experts in RAM reads only 67% of that expert's bytes over PCIe (one tensor of two: gate_up is 364.5 of 546.7 MiB per layer, see `G-hybrid/tensor_table.md`), so in whole-expert units today's share is 10.42% × 0.67 = 7.0%. Against the 1.01% of the single profile, the bytes read over PCIe drop by about 7×, not 10×.
- **Per-task profiles gain little more.** A profile from the same task (reference 2) gives 0.55% / 0.41%. A cold set from the *other* tasks only (reference 3) gives 1.39% / 1.59%, worst 3.27% / 4.15%. One general profile already holds most of the gain, and it must include every kind of task: corso and strumenti are the categories that differ most from the rest.
- **Tasks fall into two groups.**
  - Code: rust, cuda, typescript, strumenti.
  - Text: corso, analisi-documento, dati-finanza, inglese-tecnico.
  - The split is clear in reading. Spearman rust↔strumenti 0.945, corso↔rust 0.006; Jaccard of the cold sets between the groups 0.09–0.33.
  - Within a task, requests are consistent: mean Spearman 0.89 in reading and 0.75 in generation, against 0.45–0.50 across categories.
- **A larger budget costs more.** At 25% (768 experts) the share in RAM rises to 4.4% / 5.0%, with tails up to 10.5% (strumenti-3, generation): close to today's figure.
- **About 16 requests are enough** to build the profile: 1.17% / 1.28%, against 1.01% / 1.18% with 47. With 1 request it is 3.8–4.0%.
- **Few experts are cold for everyone yet hot for some task.** Of the 338 experts of the general cold set, 5 are among the 25% most used of some category in generation (all of strumenti), 0 in reading.

## Anomalies and limits
- **Different model:** routing measured on the NVFP4 file (precise mode). The fast UD-IQ3_XXS file may route differently.
- **Generation sample:** 500 tokens per request, about 50–120 for strumenti. The generation statistics of strumenti rest on few tokens: that is why its oracle (reference 1) is 0.00% and its reference 3 has the widest spread.
- **Thinking tokens:** the generated tokens include the thinking block (the requests stop by `length` at 500).
- **One run per prompt:** temperature 0, no repetitions. Routing is deterministic within the server's limits; this was not checked.
- **Sample size:** the "uso reale" sample is 8 categories × 6 requests chosen by me from local repositories, not a log of real use.

## generation (decode)

Requests: 48. Today's RAM layers [0, 1, 2, 18, 19]: share of the request's choices mean 10.42% (min 10.42%, max 10.42%).

### a) Share of each request's choices on the cold set ("share in RAM")

**Budget 11% (338 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 0.08 (0.00 - 0.17) | 0.88 (0.46 - 1.96) | 1.77 (0.86 - 3.27) | 1.16 (0.48 - 2.27) |
| cuda | 0.05 (0.02 - 0.09) | 0.46 (0.19 - 1.06) | 1.35 (1.09 - 1.61) | 0.64 (0.56 - 0.92) |
| typescript | 0.10 (0.00 - 0.16) | 1.02 (0.38 - 1.53) | 1.89 (0.89 - 3.03) | 1.18 (0.64 - 2.16) |
| corso | 0.06 (0.04 - 0.08) | 0.32 (0.26 - 0.43) | 1.56 (1.26 - 1.91) | 1.23 (1.05 - 1.51) |
| analisi-documento | 0.06 (0.02 - 0.14) | 0.39 (0.21 - 0.71) | 0.75 (0.63 - 0.90) | 0.67 (0.59 - 0.82) |
| dati-finanza | 0.08 (0.02 - 0.17) | 0.46 (0.31 - 0.56) | 1.22 (0.80 - 1.71) | 0.95 (0.74 - 1.20) |
| inglese-tecnico | 0.04 (0.01 - 0.10) | 0.34 (0.16 - 0.70) | 0.65 (0.47 - 1.09) | 0.62 (0.44 - 1.05) |
| strumenti | 0.00 (0.00 - 0.00) | 0.53 (0.12 - 1.28) | 1.90 (1.32 - 2.80) | 1.67 (1.16 - 2.52) |
| ALL | 0.06 (0.00 - 0.17) | 0.55 (0.12 - 1.96) | 1.39 (0.47 - 3.27) | 1.01 (0.44 - 2.52) |

**Budget 15% (461 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 0.25 (0.04 - 0.40) | 1.50 (0.86 - 2.98) | 2.88 (1.39 - 5.20) | 2.02 (0.83 - 3.84) |
| cuda | 0.15 (0.10 - 0.26) | 0.80 (0.41 - 1.49) | 2.28 (1.83 - 2.84) | 1.21 (1.11 - 1.42) |
| typescript | 0.29 (0.07 - 0.42) | 1.93 (0.75 - 3.05) | 3.00 (1.49 - 4.74) | 2.18 (1.21 - 3.79) |
| corso | 0.18 (0.13 - 0.23) | 0.60 (0.50 - 0.75) | 2.75 (2.12 - 3.17) | 1.95 (1.58 - 2.39) |
| analisi-documento | 0.18 (0.09 - 0.34) | 0.73 (0.46 - 1.23) | 1.37 (1.20 - 1.59) | 1.22 (1.01 - 1.47) |
| dati-finanza | 0.23 (0.09 - 0.43) | 0.88 (0.70 - 1.04) | 2.10 (1.30 - 2.99) | 1.72 (1.25 - 2.29) |
| inglese-tecnico | 0.14 (0.07 - 0.27) | 0.64 (0.34 - 1.30) | 1.05 (0.80 - 1.82) | 1.03 (0.77 - 1.85) |
| strumenti | 0.00 (0.00 - 0.00) | 0.85 (0.31 - 2.00) | 3.42 (2.33 - 5.11) | 2.84 (1.99 - 3.98) |
| ALL | 0.18 (0.00 - 0.43) | 0.99 (0.31 - 3.05) | 2.36 (0.80 - 5.20) | 1.77 (0.77 - 3.98) |

**Budget 25% (768 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 1.14 (0.36 - 1.65) | 3.66 (2.34 - 6.07) | 6.28 (3.00 - 10.65) | 4.96 (2.36 - 8.42) |
| cuda | 0.83 (0.65 - 1.15) | 2.35 (1.42 - 3.44) | 4.59 (4.18 - 5.13) | 3.31 (3.13 - 3.52) |
| typescript | 1.28 (0.55 - 1.76) | 4.66 (2.42 - 6.68) | 5.98 (3.47 - 9.29) | 5.35 (3.30 - 8.49) |
| corso | 0.91 (0.74 - 1.12) | 1.96 (1.62 - 2.22) | 5.40 (4.51 - 5.97) | 4.50 (3.92 - 4.96) |
| analisi-documento | 0.91 (0.63 - 1.37) | 2.19 (1.62 - 3.26) | 3.43 (2.87 - 3.96) | 3.21 (2.72 - 3.70) |
| dati-finanza | 1.07 (0.60 - 1.68) | 2.56 (2.08 - 2.94) | 5.39 (3.45 - 7.34) | 4.28 (3.15 - 5.33) |
| inglese-tecnico | 0.79 (0.53 - 1.27) | 1.86 (1.19 - 3.67) | 2.96 (2.47 - 4.72) | 2.73 (2.17 - 4.62) |
| strumenti | 0.20 (0.00 - 0.44) | 2.12 (0.88 - 4.00) | 7.77 (5.70 - 11.48) | 7.19 (5.31 - 10.53) |
| ALL | 0.89 (0.00 - 1.76) | 2.67 (0.88 - 6.68) | 5.22 (2.47 - 11.48) | 4.44 (2.17 - 10.53) |

### b) Similarity between tasks

Spearman correlation of expert usage (counts summed per category, 3,072 experts):

| | rust | cuda | typescript | corso | analisi-documento | dati-finanza | inglese-tecnico | strumenti |
|---|---|---|---|---|---|---|---|---|
| rust | 1.000 | 0.763 | 0.885 | 0.394 | 0.571 | 0.441 | 0.586 | 0.680 |
| cuda | 0.763 | 1.000 | 0.713 | 0.506 | 0.708 | 0.581 | 0.717 | 0.435 |
| typescript | 0.885 | 0.713 | 1.000 | 0.470 | 0.630 | 0.541 | 0.661 | 0.686 |
| corso | 0.394 | 0.506 | 0.470 | 1.000 | 0.754 | 0.752 | 0.731 | 0.322 |
| analisi-documento | 0.571 | 0.708 | 0.630 | 0.754 | 1.000 | 0.835 | 0.894 | 0.437 |
| dati-finanza | 0.441 | 0.581 | 0.541 | 0.752 | 0.835 | 1.000 | 0.738 | 0.336 |
| inglese-tecnico | 0.586 | 0.717 | 0.661 | 0.731 | 0.894 | 0.738 | 1.000 | 0.458 |
| strumenti | 0.680 | 0.435 | 0.686 | 0.322 | 0.437 | 0.336 | 0.458 | 1.000 |

Jaccard index of the cold sets at budget 11% (338 experts, built from each category's summed counts):

| | rust | cuda | typescript | corso | analisi-documento | dati-finanza | inglese-tecnico | strumenti |
|---|---|---|---|---|---|---|---|---|
| rust | 1.000 | 0.411 | 0.519 | 0.134 | 0.250 | 0.196 | 0.209 | 0.344 |
| cuda | 0.411 | 1.000 | 0.391 | 0.201 | 0.349 | 0.247 | 0.318 | 0.259 |
| typescript | 0.519 | 0.391 | 1.000 | 0.164 | 0.305 | 0.268 | 0.305 | 0.333 |
| corso | 0.134 | 0.201 | 0.164 | 1.000 | 0.349 | 0.385 | 0.328 | 0.136 |
| analisi-documento | 0.250 | 0.349 | 0.305 | 0.349 | 1.000 | 0.444 | 0.482 | 0.240 |
| dati-finanza | 0.196 | 0.247 | 0.268 | 0.385 | 0.444 | 1.000 | 0.347 | 0.178 |
| inglese-tecnico | 0.209 | 0.318 | 0.305 | 0.328 | 0.482 | 0.347 | 1.000 | 0.225 |
| strumenti | 0.344 | 0.259 | 0.333 | 0.136 | 0.240 | 0.178 | 0.225 | 1.000 |

Stability within a task: mean Spearman over the 15 pairs of requests of the same category (min - max); and, for comparison, over pairs of requests of different categories:

| category | mean Spearman within | min | max |
|---|---|---|---|
| rust | 0.660 | 0.467 | 0.802 |
| cuda | 0.785 | 0.650 | 0.930 |
| typescript | 0.644 | 0.503 | 0.796 |
| corso | 0.832 | 0.710 | 0.897 |
| analisi-documento | 0.747 | 0.582 | 0.912 |
| dati-finanza | 0.752 | 0.601 | 0.900 |
| inglese-tecnico | 0.821 | 0.658 | 0.913 |
| strumenti | 0.755 | 0.554 | 0.859 |
| (all within pairs) | 0.750 | 0.467 | 0.930 |
| (pairs across categories) | 0.497 | 0.037 | 0.893 |

### c) Worst case

- Budget 11%, reference 4: highest share in RAM **2.52%**, request strumenti-3 (strumenti).
- Budget 15%, reference 4: highest share in RAM **3.98%**, request strumenti-3 (strumenti).
- Budget 25%, reference 4: highest share in RAM **10.53%**, request strumenti-3 (strumenti).
- Experts of the general cold set (11%, all 48 requests) that are among the 25% most used (768) of at least one category: **5** of 338.
  Per category: rust 0, cuda 0, typescript 0, corso 0, analisi-documento 0, dati-finanza 0, inglese-tecnico 0, strumenti 5.
- Experts never chosen in all 48 requests: 1 of 3,072.

### d) How many requests are needed (reference 4, budget 11%)

Cold set built from k requests drawn at random (never including the evaluated request), 10 draws per k, seed 7; share in RAM averaged over all 48 evaluated requests, then mean (min - max) over the 10 draws.

| k requests | share in RAM, mean (min - max over draws) |
|---|---|
| 1 | 3.82 (3.49 - 4.38) |
| 2 | 2.70 (2.42 - 3.20) |
| 4 | 1.85 (1.68 - 2.25) |
| 8 | 1.39 (1.28 - 1.57) |
| 16 | 1.17 (1.12 - 1.21) |
| 32 | 1.04 (1.02 - 1.10) |
| 47 (= reference 4) | 1.01 |

## prompt reading (prefill)

Requests: 48. Today's RAM layers [0, 1, 2, 18, 19]: share of the request's choices mean 10.42% (min 10.42%, max 10.42%).

### a) Share of each request's choices on the cold set ("share in RAM")

**Budget 11% (338 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 0.19 (0.13 - 0.24) | 0.39 (0.29 - 0.50) | 0.83 (0.70 - 1.03) | 0.73 (0.63 - 0.91) |
| cuda | 0.12 (0.09 - 0.16) | 0.17 (0.12 - 0.25) | 1.17 (1.08 - 1.25) | 0.61 (0.51 - 0.71) |
| typescript | 0.32 (0.26 - 0.44) | 0.58 (0.40 - 0.98) | 1.90 (1.63 - 2.10) | 1.15 (1.06 - 1.34) |
| corso | 0.18 (0.15 - 0.21) | 0.34 (0.26 - 0.41) | 3.22 (2.46 - 4.15) | 2.26 (1.76 - 2.85) |
| analisi-documento | 0.22 (0.16 - 0.32) | 0.43 (0.30 - 0.67) | 1.04 (0.88 - 1.13) | 0.87 (0.78 - 0.95) |
| dati-finanza | 0.16 (0.11 - 0.22) | 0.48 (0.30 - 0.79) | 1.74 (1.36 - 2.15) | 1.40 (1.20 - 1.69) |
| inglese-tecnico | 0.27 (0.16 - 0.40) | 0.53 (0.31 - 1.06) | 1.73 (1.45 - 2.04) | 1.48 (1.32 - 1.74) |
| strumenti | 0.24 (0.17 - 0.31) | 0.38 (0.31 - 0.54) | 1.13 (0.99 - 1.26) | 0.92 (0.81 - 1.02) |
| ALL | 0.21 (0.09 - 0.44) | 0.41 (0.12 - 1.06) | 1.59 (0.70 - 4.15) | 1.18 (0.51 - 2.85) |

**Budget 15% (461 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 0.42 (0.30 - 0.52) | 0.75 (0.62 - 0.87) | 1.67 (1.41 - 1.95) | 1.34 (1.18 - 1.58) |
| cuda | 0.28 (0.22 - 0.37) | 0.37 (0.28 - 0.51) | 2.00 (1.90 - 2.09) | 1.09 (0.95 - 1.20) |
| typescript | 0.67 (0.56 - 0.89) | 1.06 (0.78 - 1.67) | 3.09 (2.70 - 3.51) | 2.11 (1.98 - 2.25) |
| corso | 0.38 (0.33 - 0.44) | 0.65 (0.52 - 0.80) | 5.03 (4.13 - 6.15) | 3.85 (3.21 - 4.67) |
| analisi-documento | 0.47 (0.35 - 0.66) | 0.78 (0.58 - 1.07) | 1.91 (1.72 - 2.09) | 1.69 (1.59 - 1.84) |
| dati-finanza | 0.36 (0.26 - 0.48) | 0.83 (0.56 - 1.20) | 3.07 (2.50 - 3.77) | 2.53 (2.20 - 2.98) |
| inglese-tecnico | 0.56 (0.36 - 0.79) | 0.93 (0.56 - 1.70) | 2.80 (2.59 - 3.11) | 2.49 (2.31 - 2.77) |
| strumenti | 0.53 (0.37 - 0.65) | 0.77 (0.65 - 1.00) | 2.11 (1.89 - 2.29) | 1.70 (1.55 - 1.82) |
| ALL | 0.46 (0.22 - 0.89) | 0.77 (0.28 - 1.70) | 2.71 (1.41 - 6.15) | 2.10 (0.95 - 4.67) |

**Budget 25% (768 experts)**: per category mean (min - max) over its requests; last row: all requests.

| category | 1 oracle (r itself) | 2 same task, without r | 3 other tasks only | 4 all requests but r |
|---|---|---|---|---|
| rust | 1.47 (1.14 - 1.74) | 2.30 (2.05 - 2.53) | 4.23 (3.66 - 4.84) | 3.70 (3.29 - 4.24) |
| cuda | 1.09 (0.89 - 1.35) | 1.30 (1.08 - 1.62) | 4.67 (4.38 - 4.96) | 3.00 (2.78 - 3.18) |
| typescript | 2.17 (1.86 - 2.74) | 2.97 (2.24 - 4.51) | 6.13 (5.54 - 6.75) | 5.12 (4.65 - 5.63) |
| corso | 1.33 (1.23 - 1.47) | 1.99 (1.69 - 2.27) | 10.23 (8.92 - 11.74) | 7.80 (6.99 - 8.90) |
| analisi-documento | 1.61 (1.30 - 2.08) | 2.38 (1.90 - 3.19) | 4.76 (4.41 - 5.06) | 4.30 (4.06 - 4.58) |
| dati-finanza | 1.32 (1.03 - 1.67) | 2.42 (1.86 - 3.01) | 7.12 (6.06 - 8.28) | 6.16 (5.29 - 7.20) |
| inglese-tecnico | 1.76 (1.25 - 2.35) | 2.48 (1.70 - 4.11) | 5.94 (5.69 - 6.45) | 5.50 (5.21 - 6.04) |
| strumenti | 1.83 (1.41 - 2.09) | 2.37 (2.11 - 2.82) | 5.04 (4.56 - 5.50) | 4.41 (4.02 - 4.87) |
| ALL | 1.57 (0.89 - 2.74) | 2.28 (1.08 - 4.51) | 6.02 (3.66 - 11.74) | 5.00 (2.78 - 8.90) |

### b) Similarity between tasks

Spearman correlation of expert usage (counts summed per category, 3,072 experts):

| | rust | cuda | typescript | corso | analisi-documento | dati-finanza | inglese-tecnico | strumenti |
|---|---|---|---|---|---|---|---|---|
| rust | 1.000 | 0.877 | 0.842 | 0.006 | 0.420 | 0.217 | 0.347 | 0.945 |
| cuda | 0.877 | 1.000 | 0.683 | 0.047 | 0.467 | 0.243 | 0.383 | 0.812 |
| typescript | 0.842 | 0.683 | 1.000 | 0.125 | 0.419 | 0.321 | 0.421 | 0.866 |
| corso | 0.006 | 0.047 | 0.125 | 1.000 | 0.665 | 0.797 | 0.668 | -0.001 |
| analisi-documento | 0.420 | 0.467 | 0.419 | 0.665 | 1.000 | 0.824 | 0.886 | 0.400 |
| dati-finanza | 0.217 | 0.243 | 0.321 | 0.797 | 0.824 | 1.000 | 0.738 | 0.225 |
| inglese-tecnico | 0.347 | 0.383 | 0.421 | 0.668 | 0.886 | 0.738 | 1.000 | 0.334 |
| strumenti | 0.945 | 0.812 | 0.866 | -0.001 | 0.400 | 0.225 | 0.334 | 1.000 |

Jaccard index of the cold sets at budget 11% (338 experts, built from each category's summed counts):

| | rust | cuda | typescript | corso | analisi-documento | dati-finanza | inglese-tecnico | strumenti |
|---|---|---|---|---|---|---|---|---|
| rust | 1.000 | 0.649 | 0.509 | 0.103 | 0.300 | 0.188 | 0.194 | 0.677 |
| cuda | 0.649 | 1.000 | 0.423 | 0.108 | 0.323 | 0.180 | 0.211 | 0.550 |
| typescript | 0.509 | 0.423 | 1.000 | 0.114 | 0.266 | 0.209 | 0.234 | 0.523 |
| corso | 0.103 | 0.108 | 0.114 | 1.000 | 0.328 | 0.489 | 0.278 | 0.090 |
| analisi-documento | 0.300 | 0.323 | 0.266 | 0.328 | 1.000 | 0.426 | 0.482 | 0.283 |
| dati-finanza | 0.188 | 0.180 | 0.209 | 0.489 | 0.426 | 1.000 | 0.341 | 0.172 |
| inglese-tecnico | 0.194 | 0.211 | 0.234 | 0.278 | 0.482 | 0.341 | 1.000 | 0.196 |
| strumenti | 0.677 | 0.550 | 0.523 | 0.090 | 0.283 | 0.172 | 0.196 | 1.000 |

Stability within a task: mean Spearman over the 15 pairs of requests of the same category (min - max); and, for comparison, over pairs of requests of different categories:

| category | mean Spearman within | min | max |
|---|---|---|---|
| rust | 0.867 | 0.712 | 0.937 |
| cuda | 0.964 | 0.956 | 0.974 |
| typescript | 0.888 | 0.789 | 0.956 |
| corso | 0.893 | 0.810 | 0.943 |
| analisi-documento | 0.889 | 0.828 | 0.953 |
| dati-finanza | 0.801 | 0.717 | 0.912 |
| inglese-tecnico | 0.889 | 0.785 | 0.941 |
| strumenti | 0.916 | 0.850 | 0.952 |
| (all within pairs) | 0.888 | 0.712 | 0.974 |
| (pairs across categories) | 0.453 | -0.087 | 0.935 |

### c) Worst case

- Budget 11%, reference 4: highest share in RAM **2.85%**, request corso-4 (corso).
- Budget 15%, reference 4: highest share in RAM **4.67%**, request corso-6 (corso).
- Budget 25%, reference 4: highest share in RAM **8.90%**, request corso-6 (corso).
- Experts of the general cold set (11%, all 48 requests) that are among the 25% most used (768) of at least one category: **0** of 338.
  Per category: rust 0, cuda 0, typescript 0, corso 0, analisi-documento 0, dati-finanza 0, inglese-tecnico 0, strumenti 0.
- Experts never chosen in all 48 requests: 0 of 3,072.

### d) How many requests are needed (reference 4, budget 11%)

Cold set built from k requests drawn at random (never including the evaluated request), 10 draws per k, seed 7; share in RAM averaged over all 48 evaluated requests, then mean (min - max) over the 10 draws.

| k requests | share in RAM, mean (min - max over draws) |
|---|---|
| 1 | 3.98 (3.40 - 4.63) |
| 2 | 2.84 (2.34 - 3.40) |
| 4 | 1.93 (1.59 - 2.75) |
| 8 | 1.43 (1.31 - 1.65) |
| 16 | 1.28 (1.21 - 1.37) |
| 32 | 1.21 (1.19 - 1.24) |
| 47 (= reference 4) | 1.18 |

## Public requests
`prompts.jsonl` has the 36 requests (of 48) whose text is public, one per line, exactly as sent: Inkwell v0.6.0 and Inkpen at
7cb45ecb. Every line of quoted code or text was checked against those files. `prompts.sha256.txt` has the SHA-256 of each
line without its line ending. The 12 left out (corso-1 to corso-6, dati-finanza-1 to dati-finanza-6) quote private material:
the expert profile was built from all 48, so it cannot be rebuilt exactly from this file. The profile itself is public
(`profiles/inkling-2-mini-experts.json`).
