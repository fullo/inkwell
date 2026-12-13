# Speculative decoding with prompt lookup: fast verification and server test (2026-12-12/13)

Outcome: **stopped**. The gate set before the measurements was at least +10% in writing speed on real requests, at the
same quality. In the server, on a chat of code-editing requests, the mean gain was +2.4% at temperature 0 and -2.6% at
temperature 0.7. The code is not in any release; it stays on branch
[`claude/spec-verify-fast`](https://github.com/fullo/inkwell/tree/claude/spec-verify-fast) (commits ce5eda4..b6faea0,
on top of v0.7.4 7536051). Story and explanation: [chapter 12 of the history](../../history.md#12-a-stopped-experiment-writing-several-tokens-in-one-step).

## Setup

- RTX 5060 Ti 16 GB (driver 621.47), Ryzen 5 3600, 48 GB RAM, Windows 11. One GPU process at a time; before every run
  no other inkwell, llama-server or Ollama, other programs held 1,110-1,501 MiB of VRAM (logs on the PC).
- Model `Inkling-2-Mini-UD-IQ3_XXS.gguf`, sha256 `fd9cced...1657`, Hugging Face `unsloth/Inkling-2-Mini-GGUF`
  revision 8078d149.
- `raw/` holds the result lines transcribed from the output files on the PC (`F:\claude\spec074\`), with commands,
  binaries (md5) and environment variables; the generated texts are left out. The full outputs stay on the PC: they
  are not a source for this page.

## 1. The starting point (v0.7.4, `raw/1-first-measure.txt`)

`specbench` (copy task: rewrite `kvdisk.rs`, 1,500 tokens, temperature 0, up to 8 drafts): plain 74.3-74.4 tok/s,
speculative 35.2-35.4, 45-46% of drafts accepted. Cost of one verification, computed from run 1: the speculative run
took 42.43 s with 345 plain steps and 249 verifications; a plain step is 20.18 s / 1,499 = 13.46 ms; so
(42.43 - 345 x 0.01346) / 249 = 0.152 s = 11.3 plain steps per verification.

## 2. How many experts T tokens use (`raw/2-unionbench.txt`)

Different experts per layer visit, for windows of T consecutive generated tokens, relative to one token (8 experts):

| T | kvdisk.rs | loopguard.rs | free text |
|---|---|---|---|
| 2 | 1.62 | 1.64 | 1.56 |
| 3 | 2.11 | 2.15 | 2.02 |
| 5 | 2.91 | 2.99 | 2.76 |
| 9 | 4.18 | 4.27 | 3.92 |

## 3. Kernel rounds (`raw/3-kernel-rounds.txt`)

Cost of one verification in plain steps (`speccheck`, two runs each):

| round | commit | change | verification cost |
|---|---|---|---|
| start | 81a9077 with the v0.7.4 path (`INKWELL_GEMVT_GNM=16 INKWELL_ATTN_SWA_NOSPLIT=1`) | - | 8 drafts: 14.07 / 14.13 |
| 1 | 81a9077 | experts read once per group of 2 rows; key splits in the sliding-window layers when T <= 16 | 8 drafts: 8.78 / 8.85 |
| 2 | d32b666 | several warps per row in small dense matrices | 8 drafts: 6.73 / 6.75 |
| 3 | d32b666 (`INKWELL_NO_SPLITK=1 INKWELL_GEMVT_DNM=8`) | cost by number of drafts K | K = 1, 2, 3, 4, 6: 2.30, 2.96, 3.53, 4.26, 5.38 |
| 4 | f59a9ff (+ `INKWELL_GEMVTS_RPC=8`) | expert rows staged in shared memory | K = 3: 3.30 -> 3.22 |

The start (14.1 steps, `speccheck`, always 8 drafts) and section 1 (11.3 steps, computed from `specbench`, where the
drafts are of any length up to 8) measure the same path in two ways.

A straight line through round 3 (least squares over the five K, means of the two runs): cost = 1.70 + 0.62 K steps.
With every draft accepted a verification gives K + 1 tokens, so the upper bound of the speed-up is
(K + 1) / (1.70 + 0.62 K): 1.35x at K = 8 and 1.12x at K = 3 (computed, not measured).

Top-1 agreement of verification and plain decoding: 93-98% with 8 drafts, 98.3-100% with K <= 6. With
`INKWELL_NO_SPLITK=1` two runs give the same tokens (fast1 f, fast3); without it, the split-K sums of the prompt path
change order between runs and a greedy text diverges after 10-541 tokens.

`specbench` (plain -> speculative, tok/s):

| round | setting | kvdisk.rs | loopguard.rs |
|---|---|---|---|
| 1 | defaults, 8 drafts | 74.5 -> 41.4-46.8 | 75.3 -> 51.8 |
| 2 | `NO_SPLITK DNM=4`, 8 drafts | 74.6 -> 62.3 | 75.4 -> 67.1 |
| 3 | `NO_SPLITK DNM=8`, K = 3 | 74.5 -> 69.7 | 75.1 -> 71.9 |
| 4 | f59a9ff, K = 3 | 74.5 -> 74.4 | 75.3 -> 76.7 |
| 5 | cf83e9f, K = 3 fixed | 74.4 -> 75.8 (+1.9%) | 75.3 -> 78.1 (+3.7%) |
| 5 | cf83e9f, adaptive up to 8, n-gram >= 4 | 74.4 -> 76.6 (+2.9%) | 75.2 -> 80.5 (+7.1%) |

Round 2 was not checked for environment variables left over from earlier runs; rounds 4 and 5 clear every `INKWELL_*`
before each run and log the ones in effect (a first round-4 pass that leaked variables is not reported).

## 4. Server, chat of code-editing requests (`raw/4-server-chat.txt`, `scripts/specreal.py`)

Six turns in one conversation on files of v0.7.4 (`loopguard.rs`, `vram.rs`, `kvdisk.rs`): add doc comments, rename a
method, change a function and show the diff, write tests, add error context, explain in prose. `max_tokens` 2000,
seed 1. Server `serve --mode fast --kv q8` with the defaults of this build: context 204,800, 312 experts (0.97 GiB) in
RAM with the v0.7.4 expert cache, prompt block 512. Speculation on = `INKWELL_SPEC=8` (adaptive draft length, n-gram
>= 4); no `NO_SPLITK`. Runs in this order, each with its own server: a off, b on, c on, d off (temperature 0), e off,
f on (temperature 0.7).

Writing speed per run = total generated tokens / sum of (tokens / gen_tok_s) over the six turns:

| run | speculation | temperature | tokens | tok/s |
|---|---|---|---|---|
| a | off | 0 | 10,885 | 71.36 |
| b | on | 0 | 11,059 | 75.46 |
| c | on | 0 | 10,847 | 70.77 |
| d | off | 0 | 10,893 | 71.43 |
| e | off | 0.7 | 11,384 | 71.18 |
| f | on | 0.7 | 10,856 | 69.35 |

Mean at temperature 0: (75.46 + 70.77) / 2 = 73.12 against (71.36 + 71.43) / 2 = 71.40, +2.4%. At 0.7: 69.35 / 71.18,
-2.6%. Drafts accepted per turn: 41-85%; best turn b3, 83.5 tok/s with 85% accepted; turns with 48-63% accepted (c3-c5,
f3, f4) are slower than the plain runs.

Quality could not be compared: at temperature 0 the two plain runs a and d already write different texts (the first
turn's reasoning is the same for its first 847 characters), so every later turn starts from a different history. The
cause was not tested; the likely one is the split-K sums of the prompt path seen in section 3, since the server ran
without `INKWELL_NO_SPLITK`. Turns 1-5 stopped at 2,000 tokens, so no answer contains a complete file.
