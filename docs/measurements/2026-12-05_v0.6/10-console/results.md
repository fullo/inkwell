# 10. Cost of an open teaching console — Inkwell v0.6.0, UD-IQ3_XXS

`inkwell serve --mode fast --kv mix --ctx 32768 --kv-cache-gb 0`; a 929-token prompt (the start of the corpus
text) and 256 generated tokens, temperature 0, reasoning none. Before each mode one warm-up request (the CUDA
graphs are recorded again between requests), then 3 timed requests. Generation and prompt speed from the server's
`timings`. "Open console" = a client polling `/v1/inkwell/telemetry` every second, as the page does.

| console | generation (tok/s) | vs closed | prompt (tok/s) |
|---|---|---|---|
| closed | **76.8** (76.7-76.8) | — | 1,907 |
| open, cumulative | **76.1** (76.0-76.1) | **−0.9%** | 1,899 |
| open, token by token, no pause | **73.6** (73.5-73.8) | **−4.2%** | 1,905 |
| closed again (after) | 76.8 (76.8-77.0) | 0.0% | 1,906 |

VRAM held by other programs: 1,289 MiB; no other engine.

## Reading
- With the console closed nothing changes (76.8 before and after).
- Cumulative mode (the routing map) costs 0.9%, within the README's "≤1-2%".
- Token-by-token mode costs 4.2% when its pause is set to 0: it computes the five alternatives of every token. In
  normal use the pause (0-2 s per token) dominates; at 0 the cost is above the "~1%" measured on v0.4.1.
- Prompt reading is unchanged (within 0.4%).

## Against the README before this measurement (v0.4.1)
closed 55.8, cumulative 55.5 (−0.5%), token by token with no pause 55.9 on a 1,128-token prompt; 41.3 → 40.9 (−1.1%)
on an 18K-token prompt. v0.6 generates 38% faster on a ~1K prompt (76.8 against 55.8); token-by-token now costs
−4.2%.

## Commands
```bash
inkwell serve --model <UD-IQ3_XXS.gguf> --mode fast --kv mix --ctx 32768 --port 8095 --kv-cache-gb 0
python console_cost.py http://127.0.0.1:8095 console.jsonl 3
```
`console_cost.py` sets the mode with `POST /v1/inkwell/console {"mode": ..., "delay_ms": 0, "reset": true}` and
polls the telemetry from a thread; for "closed" it stops polling and waits 8 s (the server counts a console as open
for 5 s after its last poll).

## Files
`env.json`, `console.jsonl`, `console_run.log`, `ink.log`, `console_cost.py`.

## Limits
- Only the ~1K-token prompt was measured (the 18K-token case of v0.4.1 was not repeated).
- The script does not check the telemetry content; that the routing was recorded is shown by the speed change
  itself (closed → open → closed).
