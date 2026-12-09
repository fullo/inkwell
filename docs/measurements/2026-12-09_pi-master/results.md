# pi + Inkwell on a real coding task, supervised by Claude (9 December 2026)

A local agent ([pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) with Inkling-2-Mini on Inkwell) did real issues of a
web project while Claude, the supervisor ("MASTER"), wrote the tasks, checked the results and stepped in when needed. The
project is a keyboard configurator that generates C for QMK firmware.

**This is the account of one real case, not a benchmark.** The repository and the prompts are not public, so others cannot
repeat it. For numbers you can reproduce, use the [release measurements](../2026-12-09_v0.7-release/results.md).

PC: RTX 5060 Ti 16 GB, Windows 11. Engine: Inkwell 403d031 (before v0.7). Times are UTC.

## Results

Issue #17 (tap dance keys: model, C generator, parser, export script, page):

| | Precise 64K, one task | Precise 64K, 5 steps | Fast 152K, 5 steps | Ultra fast 256K, 5 steps |
|---|---|---|---|---|
| Result | **not delivered**, stopped | delivered | delivered | delivered |
| Time | 2 h 21 min | 25 min 47 s | 15 min 38 s | 15 min 12 s |
| Turns / tool calls | 116 / 134 | 92 / 95 | 84 / 80 | 86 / 80 |
| Failed tool calls | 13 | 5 | 4 | 4 |
| Tool calls not readable | 0 | 0 | 1 | 1 |
| Compactions | 14 (47 min) | 0 | 0 | 0 |
| Largest context (tokens) | 65,535 | 28,415 | 31,833 | 32,406 |
| Messages from the supervisor | 3 | 1 (notice of the split) | 0 | 0 |
| CI (unit, e2e, export, QMK build for two boards) | – | green, first try | green, first try | green, first try |
| Generation / new prompt tokens, tok/s | not recorded | not recorded | 66 / 798 (last 20 requests) | 66 / 861 (86 requests) |

Issue #18 (accented letters on Caps Lock), precise 64K, 4 steps: delivered in 23 min 53 s, 112 turns, 108 tool calls, 10
failed, no compaction, largest context 35,791 tokens, no message from the supervisor after the split, CI green at the first
try.

Time is from the start of the first pi session to the end of the last one, pauses between steps included. About 3 to 4
minutes of each 5-step run are the wait for the CI.

### Why the single task failed

- A `find /` without a timeout walked every disk for 49 minutes until it was stopped.
- With a 64K context, the kept start of the conversation, the summary and the recent messages were already above pi's
  compaction threshold (49,152 tokens), so pi compacted at almost every turn. Smaller limits (`keepRecentTokens` 8000,
  `INKPEN_HEAD_SHARE=0.1`) from the second session on reduced this but did not solve it.
- Splitting the issue into steps of one to three files, with the needed QMK API in the text, solved it.

### Later tasks of the same day

Two more issues ran in fast mode at 152K. One was delivered as a single task. In the
other, one step went twice into a loop of read-only commands (576 calls, about 32 minutes lost) and was delivered at
the third attempt, after the supervisor wrote the replacements out. So 5 of 5 steps at the first try, as above, is not what always
happens.

## Data

`data/sessions.jsonl` has one line per pi session (times, turns, calls, errors, compactions, largest context).
`data/requests-*.jsonl` has token counts and times per request, from Inkwell's telemetry. The speeds above are total tokens
divided by total time.

## Setup

- Inkwell [403d031](https://github.com/fullo/inkwell/commit/403d031), release build. Models: official NVFP4 (precise),
  UD-IQ3_XXS (fast; the earlier file, revision `13bbdd7`, SHA-256 `bd7ef086…`), UD-IQ2_XXS (ultra fast). Full hashes
  and download commands are in [models.md](../2026-12-09_v0.7-release/models.md).
- pi 1.7.0, Node 24, thinking level `medium`.
- [Inkpen](https://github.com/fullo/inkpen) as a pi extension: 19eb0d8 for the precise #17; the sandbox branch (904a6b9,
  ddd1d43, b83c107) for #18; 7cb45ec for fast and ultra fast. The supervisor extension and `run-pi.mjs` are in Inkpen's
  `supervisor` folder, commit 522b1fc.

```
inkwell serve --mode precise --port 8085 --model <UD-IQ3_XXS> --model-precise <NVFP4> --kv q8 --ctx-precise 65536
inkwell serve --mode fast --port 8085 --model <UD-IQ3_XXS> --kv q8 --ctx 155648
inkwell serve --mode ultra_fast --port 8085 --model <UD-IQ3_XXS> --model-ultra-fast <UD-IQ2_XXS> --kv q8 --ctx-ultra-fast 262144
```

Each step was a new pi session, started with Inkpen's `supervisor/run-pi.mjs`.

## Limits

- One run per mode. Differences of a few minutes or a few calls mean nothing.
- The comparison between modes is not fully equal: the precise run used an older Inkpen without the sandbox, and all three
  started with two files (`src/keycodes.mjs`, `src/model.mjs`) already changed by the earlier precise sessions.
- The steps were very guided. Step (a) gives most of the C to generate, so the test says little about how well each mode
  designs code by itself.
- The supervisor is a much larger model, and its work (splitting, writing the steps, reviewing) is not in the times above.
