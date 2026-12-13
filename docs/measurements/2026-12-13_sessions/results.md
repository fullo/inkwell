# Sessions on disk: suspend, resume, several projects, broken files (issue #79)

Measured on TELETRAN-1 (RTX 5060 Ti 16 GB, Ryzen 5 3600, 48 GB RAM, Windows) on 13/12/2026, to design the runtime
with several sessions (#79). Binary: `main` cd4e0db, release build, sha256 `d42ff1e0…3ade` (`raw/RUNS.md`). Model
Inkling-2-Mini UD-IQ3_XXS, fast mode, `--ctx 140000`. Script: `scripts/sessions.py`; every line of the tables comes
from `raw/sizes.jsonl`, `raw/switch.jsonl` or `raw/fail.jsonl` and the server logs next to them. One run per size for
the save, three restarts for the resume (rotated order). These are design measurements, not release numbers.

How the numbers are read:
- **save** ("suspend"): the server log line `KV saved to disk: N tokens, k checkpoints, X s`. It covers the copy of the
  KV rows from the GPU to host memory and the write of the file. Today it runs at the end of the request, before the
  last part of the answer is sent (`src/server.rs`, the block `if saving && !ckpts.is_empty()`).
- **resume**: the log line `KV from disk: N tokens in X s`, and the client time of the whole request (24 tokens of answer).
- **cold read**: the whole file read once with `FILE_FLAG_NO_BUFFERING`, that is without the Windows file cache. It is
  the upper bound of a resume after a reboot (a resume reads the rows up to the checkpoint and one checkpoint, not
  always the whole file).
- **RAM**: private bytes of the server process, sampled every 100 ms.

## 1-2. Save and resume by size

KV 8 bits (q8):

| prompt tokens | prefill (first request) | save | file | cold read | resume, 3 restarts | whole request after restart |
|---|---|---|---|---|---|---|
| 13,080 | 13.8 s | 2.7 s | 0.99 GB | 1.81 s | 1.04 / 0.20 / 0.21 s | 1.96 / 1.05 / 1.17 s |
| 38,760 | 33.3 s | 4.0 s | 1.44 GB | 2.62 s | 0.37 / 0.38 / 0.35 s | 1.34 / 1.33 / 1.34 s |
| 60,253 | 53.3 s | 5.2 s | 1.82 GB | 3.30 s | 0.58 / 0.51 / 0.48 s | 1.63 / 1.49 / 1.53 s |
| 86,631 | 79.4 s | 6.8 s | 2.27 GB | 4.11 s | 0.87 / 0.67 / 0.65 s | 2.10 / 1.72 / 1.85 s |
| 116,569 | 110.3 s | 8.3 s | 2.80 GB | 5.07 s | 0.90 / 0.81 / 0.81 s | 2.14 / 1.95 / 2.01 s |

KV 4 bits (q4), same texts:

| prompt tokens | prefill | save | file | cold read | resume, 3 restarts | whole request after restart |
|---|---|---|---|---|---|---|
| 13,080 | 12.7 s | 4.3 s | 1.64 GB | 2.98 s | 1.41 / 0.27 / 0.23 s | 2.70 / 1.61 / 1.46 s |
| 38,760 | 28.4 s | 5.2 s | 1.88 GB | 3.39 s | 1.75 / 0.31 / 0.34 s | 3.27 / 1.58 / 1.64 s |
| 60,253 | 43.2 s | 5.9 s | 2.08 GB | 3.79 s | 0.43 / 0.38 / 0.38 s | 1.71 / 1.66 / 1.80 s |
| 86,631 | 62.6 s | 6.4 s | 2.32 GB | 4.20 s | 0.45 / 0.47 / 0.46 s | 1.81 / 1.89 / 1.92 s |
| 116,569 | 89.0 s | 7.9 s | 2.60 GB | 4.69 s | 0.61 / 0.67 / 0.58 s | 2.01 / 2.14 / 2.04 s |

What the numbers say:
- **The file size is linear in the tokens, plus a fixed part.** From the smallest and the largest file: q8 grows by
  17,412 bytes per token, q4 by 9,220 (the engine's own figures are 17,408 and 9,216 bytes per token,
  `docs/measurements/2026-12-09_ctx-auto`). The fixed part is the three checkpoints of each file: about 0.77 GB in q8
  (~255 MB each) and 1.52 GB in q4 (~507 MB each). This is why the q4 file of 13K tokens is larger than the q8 one.
  Why a q4 checkpoint is twice as large as a q8 one was not checked in the code.
- **The save is proportional to the bytes written:** 2.7 to 3.0 s per GB in q8 and 2.6 to 3.0 s per GB in q4 (about
  330-370 MB/s, copy from the GPU included).
- **The resume from the Windows file cache** takes 0.2-0.9 s; from the disk (cold) the whole file reads at a steady
  550 MB/s, 5.1 s for 117K tokens in q8. In the first restart after the files were written three resumes are slower
  (1.04 s q8 13K, 1.41 s q4 13K, 1.75 s q4 39K); in the second and third restarts they are not. The cause was not
  measured.
- **Saving always pays off:** for 117K tokens in q8 the save costs 8.3 s and the resume at most ~5 s from the disk,
  against 110.3 s of prefill.
- 10.1 s for 128K in the 0.7.4 release (`docs/measurements/2026-12-12_v0.7.4-release/results.md`) was "server start +
  answer"; here the server start is 6.6 s (`server_start_s`) and the answer 2.0 s at 117K, same order.

## 3. Three projects open in the same period

Three documents of about 60K tokens (A, B, C), q8, one server, the turns in the order A B C A B C A B C
(`raw/switch.jsonl`).

| turn | request | KV reloaded from disk | saved | disk |
|---|---|---|---|---|
| A1, B1, C1 (first) | 53.3 / 50.3 / 50.0 s | none | 5.4 / 5.0 / 4.9 s | 1.83 → 3.60 → 5.39 GB |
| A2 … C3 (every change of project) | 1.61-1.70 s | 0.50-0.54 s | none | 5.39 GB |

- About 1.8 GB of disk per session of 60K tokens; RAM does not depend on the number of sessions: private bytes of the
  process 15.6 GB with one, two and three sessions saved (peaks 16.4-18.1 GB), because a suspended session lives only
  on disk (and in the Windows file cache).
- **The turns after the first are never saved:** a save starts only when at least 2,048 new tokens are read
  (`src/server.rs`, `let saving`), so `cached_tokens` stays at the end of the document (61,006 / 57,828 / 58,708) and
  at every change of project the turns written after it are read again. Here they are a few hundred tokens; in an agent
  session (tool results of thousands of tokens) the cost grows with them.
- In this run the answers were empty (the model was still thinking at 24 tokens, `raw/RUNS.md`), so the history turns
  were short: the times above are the floor of a change of project.

## 4. Interrupted resume and incompatible or broken files

Reference: 13,080 tokens, q8, resume in 0.20 s. Each case starts a server on a copy of the reference cache folder
(`raw/fail.jsonl`, logs `raw/fail_*.log`).

| case | what happens |
|---|---|
| file q8 opened by a q4 server | skipped at start ("0 usable files"), prompt read again (12.4 s), new file saved, same answer as the reference. Correct. |
| file cut at half | HTTP 400 "failed to fill whole buffer", **and again at the next request**: the file is not dropped and the prompt is not read again, so this conversation stays blocked until the file is deleted by hand (`eng.load_entry(...)?` in `src/server.rs`). |
| checkpoint lengths halved in the header | the engine thread **panics** (`src/kvdisk.rs:59`, slice out of range); the HTTP server stays up but every later request answers "no result" at once, for every conversation, until a restart. |
| 4,096 bytes inverted in the KV rows | loaded without any warning (0.18 s), the model's text is different from the reference and broken (it starts `The user asks: " OLD OLD OLD OLD`): there is no checksum. |
| server killed while saving | at restart the half-written file is ignored and the prompt is read again (59 s); the `.tmp` file stays on disk (1.19 GB) and nothing ever deletes it (eviction only looks at `.inkv`). |
| server killed 0.3 s into a resume | the file is not touched; after the restart the resume works (0.32 s). |

Validation, checksum and durability of the file are issue #83; this table is its measured starting point.

## 5. Check of the first version of the sessions (PR #101 at 3cb65b5)

Three named projects (`X-Inkwell-Session: project-A/B/C`), documents of about 60K tokens, every turn adds about 3,000
tokens (like a tool result), order A B C three times, q8 (`raw-pr101/switch_named.jsonl`, stage `switch_named`).
Binary 3cb65b5, sha256 `70e21a04…9fc4` (`raw-pr101/env.json`).

| turn | request | tokens read from the cache | queue | KV reloaded |
|---|---|---|---|---|
| A1, B1, C1 | 57.7 / 59.6 / 58.8 s | 0 | 0.2 / 7.8 / 7.3 s | none |
| A2 … C3 | 13.7-15.6 s | the whole previous prompt of the project (69,013 for A2, … 61,834 for C3) | 6.6-7.7 s | 3.1-3.6 s |

- Every project resumed from its own previous turn, not from its first document as in section 3.
- The save after every request (each turn read more than 2,048 new tokens) took 6.5-7.6 s and the next request waited
  as long (`inkwell_queue_s`): the session was always already on disk when the project changed, so the suspend never
  ran. Changed after this check (ffe472c): a named session is saved after a request only past 16,384 new tokens, and
  otherwise when another session takes the VRAM.
- The resumes took 3.1-3.6 s, against 0.5 s in section 3: free physical memory fell to 18 MiB during A1 (peak private
  bytes of the server 17 GB), so the files were read from the disk, not from the Windows file cache.
- The answers were empty (24 tokens, still thinking), as in sections 1-3.

## 6. Second check (PR #102 at bbb96a6)

Same stage and parameters as section 5 (`raw-pr102/`: `switch_named.jsonl`/`.log`, `env.json`, `sessions.json.txt`
is the answer of `GET /v1/inkwell/sessions`, `ckpts.txt` the headers of the cache files). Binary bbb96a6, which
saves a named session after a request only past 16,384 new tokens (ffe472c).

| turn | request | tokens read from the cache | queue | log |
|---|---|---|---|---|
| A1, B1, C1 | 54.7 / 57.7 / 52.8 s | 0 | 0.1 / 7.5 / 6.5 s | save of the previous project after its request (7.4, 6.5 s) |
| A2 | 13.8 s | 69,013 | 6.1 s | save of C1 after its request (5.9 s), load 4.04 s |
| B2 … C3 | 13.2-17.0 s | the whole previous prompt of the project | 6.2-7.1 s | "session X suspended in 6.0-7.0 s", load 3.47-3.77 s |

- From the second turn no save follows a request (3,000 new tokens, under 16,384), and every change of project
  suspends the previous one: the suspend now runs, it never ran in section 5.
- The queue is the same as in section 5 (6.1-7.5 s against 6.6-7.7 s): in this stage every request changes project,
  so the save moved from after the previous request to before the next one, and the request waits for it. Requests
  of the same project in a row no longer wait for a save (not measured here: this stage alternates the projects).
- Free physical memory fell to 8.3 MB during A1 (peak private bytes of the server 17.0-18.0 GB), then 0.54-2.45 GB.
- Files: 8 for 3 projects, 14.2 GB. Each save wrote only its own checkpoints (before the last message, end of the
  prompt; 255,492,096 bytes each), so no newer file contained an older one whole and the rule of bbb96a6 never removed
  one. Changed after this check (a4d5149): a new file of a session replaces the older ones it continues and carries over
  only the checkpoints a client asked for (`cache_control`).
