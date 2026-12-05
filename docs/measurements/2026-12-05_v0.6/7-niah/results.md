# 7. Needle in a haystack — Inkwell v0.6.0, UD-IQ3_XXS

A 5-digit code hidden at 10%, 50% and 90% of a long text (the fixed corpus: llama.cpp v1.1.0 sources), then the
question "what is the code?". Through the server's OpenAI API, `reasoning_effort: low`, 600 answer tokens,
temperature 0, no prompt cache. Same texts, needles and requests as on 2026-12-04 (`niah_both.py`).

| KV | 32K | 64K | 128K | 256K |
|---|---|---|---|---|
| q8 | 3/3 (26-28 s) | 3/3 (53-54 s) | 3/3 (117-120 s) | — |
| q4 | 3/3 (27-28 s) | 3/3 (51-53 s) | 3/3 (116-117 s) | 3/3 (290-294 s) |

**21 of 21.** Times are the whole request (reading the prompt and answering). Prompt sizes: 31,984-31,986,
64,914-64,916, 130,697-130,699 and 261,473-261,474 tokens.

Server: `inkwell serve --mode fast --kv q8 --ctx 140000 --kv-cache-gb 0` (32K-128K) and `--kv q4 --ctx 270000
--kv-cache-gb 0` (32K-256K). VRAM held by other programs: 1,343 MiB; no other engine.

## Against the numbers in the README before this measurement (Inkwell 0.5, 2026-12-04)
21 of 21 as before; times then 162-187 s (q8, 128K), 141-144 s (q4, 128K), 337-345 s (q4, 256K). v0.6 is 13-37%
faster per request. The llama.cpp rows were not measured again.

## Commands
```bash
inkwell serve --model <UD-IQ3_XXS.gguf> --mode fast --kv q8 --ctx 140000 --port 8095 --kv-cache-gb 0
python niah_both.py http://127.0.0.1:8095 inkwell-q8 niah.jsonl 32768,65536,131072
inkwell serve --model <UD-IQ3_XXS.gguf> --mode fast --kv q4 --ctx 270000 --port 8095 --kv-cache-gb 0
python niah_both.py http://127.0.0.1:8095 inkwell-q4 niah.jsonl 32768,65536,131072,262144
```

The brief asked for `inkwell niah`; the server route was used instead because it is the protocol of 2026-12-04
(the same texts sent to both engines), so the numbers stay comparable with the llama.cpp ones. `inkwell niah` builds
its prompt the same way (same needle sentence and question, effort low).

## Files
`env.json`, `niah.jsonl` (one line per test: prompt tokens, depth, code, hit, seconds, start of the answer and the
end of the reasoning), `ink_q8.log`, `ink_q4.log`, `niah_run.log`, `niah_both.py`.

## Anomalies
None.
