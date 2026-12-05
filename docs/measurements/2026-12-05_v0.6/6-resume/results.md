# 6. Resume after a restart at 128K — Inkwell v0.6.0, UD-IQ3_XXS

Same protocol as on 2026-12-04 (docs/benchmark.md, "Resume after a restart"): `inkwell serve --mode fast --ctx
140000 --kv <q8|q4> --kv-cache-dir <dir>`; a first request with a 130,676-token conversation (system, documents,
assistant, question 1); 20 s wait, server stopped; server started again; the same conversation with question 2.
One run per KV format (as on 2026-12-04).

| | 8-bit memory (q8) | 4-bit memory (q4) |
|---|---|---|
| first request (reads 130,676 tokens) | **125.0 s** | **98.4 s** |
| state saved to disk (automatic) | 3.04 GB, written in 8.0 s after the answer | 2.73 GB, 6.7 s |
| server start (process start to `/v1/models` answering) | **5.2 s** | **5.2 s** |
| restore from disk (automatic, inside the request) | 0.71 s (130,657 tokens) | 0.55 s |
| answer after the restart (request time, restore included) | **2.7 s** | **2.7 s** |
| **from start to answer** | **7.9 s** | **7.9 s** |

VRAM held by other programs: 1,343 MiB; no other engine.

## Reading
- After a restart Inkwell answers a 128K-token conversation in 7.9 s from the start of the server, with either
  memory format, without any action from the client; 130,657 of 130,672 prompt tokens came from the disk cache.
- The first request is faster than with v0.5 (125.0 s against 151.5 s at 8 bits, 98.4 s against 144.6 s at 4 bits).

## Against the numbers in the README before this measurement (v0.5, 2026-12-04)
first request 151.5 / 144.6 s; cache 3.04 / 1.97 GB; start 6.3 / 5.8 s; restore 0.8 s; answer 3.0 / 2.5 s; total
9.3 / 8.2 s. The llama.cpp column (16.1 / 16.5 s with a slot saved and restored by hand, 140 s otherwise) was not
measured again.

## Anomalies
- **The q4 cache file grew from 1.97 GB (v0.5) to 2.73 GB.** In v0.6 the prompt chunk is chosen from free VRAM:
  2,048 tokens with q4, 512 with q8 (see the logs). The sliding-window ring is sized n_swa + chunk per visit, i.e.
  40 × (1,024 + 2,048) × 4 KB ≈ 503 MB with q4 against ≈ 252 MB with 512-token chunks, and the file holds the state
  plus 3 checkpoints: 3 × 252 MB ≈ 755 MB, exactly the growth. Only the last 1,024 positions of the ring are needed
  to resume, so this looks like space the engine could save (an engine change, not a docs one).
- The first start of the q8 server compiled the kernels in 27.3 s (usually 0.7 s; the NVRTC cache was rebuilt).
  It does not affect the timed steps (the timed start is the second one).
- `answer` is empty in both runs: `max_tokens` 64 with `reasoning_effort: none` is spent before the visible answer,
  as on 2026-12-04; the test times the reading, not the answer text.

## Commands
```bash
inkwell serve --model <UD-IQ3_XXS.gguf> --mode fast --kv q8 --ctx 140000 --port 8095 --kv-cache-dir kvcache_q8
python resume_req.py http://127.0.0.1:8095 0    # first request
# stop, start again with the same command, then:
python resume_req.py http://127.0.0.1:8095 1    # after the restart
```
`resume_req.py` and the text (`hay_131072.txt`, the first 352,804 characters of the corpus) are the ones of
2026-12-04.

## Files
`env.json`, `resume.jsonl` (each step, with times and cached tokens), `ink_<kv>.1.log` / `ink_<kv>.2.log` (server
logs before and after the restart), `resume_req.py`. The cache files (2.7-3.0 GB) are not committed.
