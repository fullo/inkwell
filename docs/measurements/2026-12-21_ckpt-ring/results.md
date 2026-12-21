# Checkpoints with only the window of each sliding-window ring: A/B against 0.8.1 (2026-12-21)

Measured on TELETRAN-1 (RTX 5060 Ti 16 GB, PCIe Gen4 x8, Ryzen 5 3600, 48 GB RAM, Windows 11) on 21/12/2026,
00:27-01:49 UTC. **A** = 0.8.1 (main `6744407`, the code of tag v0.8.1), **B** = branch `claude/ckpt-ring-window`
at `618652e`. Both built here in release (sha256 in `env.json`), same PC, same requests, one process at a time, no
`INKWELL_*` variable set unless written below. Commands in `commands.md`; every number below comes from the files
in `raw/`.

What B changes: a checkpoint (in RAM and in the disk cache) keeps the last `n_swa` = 1,024 positions of each
sliding-window ring, by position, instead of the whole ring (`n_swa` + prompt chunk rows); a restore clears the ring
and writes the positions back at row `p % cache_len`. The disk-cache signature changes, so 0.8.1 files are not loaded.

## Regressions

| item | what was checked | regression |
|---|---|---|
| 1. tests and numerics | `cargo test --release` (A 92, B 93 passed: B adds `ring_runs_cover_the_window`); gpu-check and pcheck, fast and precise, KV q8, all PASS; gpu-check and pcheck with `INKWELL_NO_SPLITK=1` print the same digits in A and B | no |
| 2. resumed answer = cold answer | 128 greedy tokens of code-16k: from VRAM, from the file after a restart, after a session switch (suspend) and back, from a `cache_control` checkpoint in RAM after a request that moved past it; precise (NVFP4, q8) and fast (default, mix). 20 of 20 answers identical to the cold one, in A and in B | no |
| 3. file written with chunk 512, read with 1024 | B loads it (14,978 tokens from the file) and gives the same answer as the run that wrote it, fast and precise; A ignores it (0 usable files) and reads the prompt again | no (new: B loads it) |
| 4. size and time on disk | files 252 MB (q8) and 1,007 MB (q4) smaller at every length (3 checkpoints each); save, cold read and resume shorter or equal | no |
| 5. old or broken files | a file of the other version and a file cut at half in the cache folder: both versions skip both at start, read the prompt again and give the cold answer; the cut file is replaced by a new one | no |
| 6. speed and context | `matrix` at 32K: prompt and generation within 0.2%; `--ctx auto`: 262,144 (fast) and 65,536 (precise), same chunk, same VRAM | no |

## 1. Tests, gpu-check, pcheck (`raw/cargo-test.txt`, `raw/check/`)

Prompt of 82 tokens (`scripts/check_tokens.txt`, from 2026-12-13), 32 steps, KV q8, limits of `docs/testing.md`.

| file | command | A: max KL / mean KL / agreement | B: max KL / mean KL / agreement | A and B digits |
|---|---|---|---|---|
| fast IQ3 | gpu-check | 0.10811 / 0.00741 / 113/114 | 0.10811 / 0.00741 / 113/114 | identical |
| fast IQ3 | pcheck | 0.04607 / 0.00505 / 33/33 | 0.09596 / 0.00960 / 30/33 | differ |
| fast IQ3 | pcheck, `INKWELL_NO_SPLITK=1` | 0.07605 / 0.00878 / 31/33 | 0.07605 / 0.00878 / 31/33 | identical |
| precise NVFP4 | gpu-check | 0.04211 / 0.00305 / 110/114 | 0.04211 / 0.00305 / 110/114 | identical |
| precise NVFP4 | pcheck | 0.01043 / 0.00253 / 32/33 | 0.01596 / 0.00271 / 33/33 | differ |
| precise NVFP4 | pcheck, `INKWELL_NO_SPLITK=1` | 0.01469 / 0.00227 / 32/33 | 0.01469 / 0.00227 / 32/33 | identical |

All 12 runs PASS. The default prompt path (split-K) is not bit-for-bit repeatable between runs (known,
`docs/testing.md`); without split-K the two versions print the same digits, so the computation did not change.

## 2. Resumed answers (`raw/resume/`, `scripts/resume.py`)

Request: code-16k of `docs/measurements/2026-12-20_basalt/requests` as two user messages (the files, then the
question; 15,013 prompt tokens), temperature 0, 128 tokens, `INKWELL_NO_SPLITK=1` on every server. Precise:
`--mode precise --kv q8` (chunk 512); fast: `--mode fast`, default KV mix (chunk 1024). The text compared is the
reasoning plus the answer.

| case | how | prompt tokens from cache | A precise | B precise | A fast | B fast |
|---|---|---|---|---|---|---|
| a1 | cold, empty cache folder | 0 | reference | reference | reference | reference |
| a1r | the same request again, same server | 14,978 | same | same | same | same |
| b | after a restart, from the file a1 left | 14,978 | same | same | same | same |
| a2 | cold again, second empty folder, session `s1` | 0 | same | same | same | same |
| c | after a request of session `s2` (which suspended `s1` to disk), `s1` again | 14,978 | same | same | same | same |
| d | `cache_control` on the first message, cold (dref); then a request with the same first message and another second one (2,103 tokens past the mark); then dref again, from the checkpoint in RAM, no disk cache | 14,978 | same as dref | same as dref | same as dref | same as dref |

In c the log shows "session s1 suspended" and then "KV from disk: 14978 tokens" from the suspend file. 0.8.1 itself
gives identical answers between cold and every resume, so the starting state is clean. A first try with the files
and question in one message is kept in `raw/resume_first_try` (nothing could resume: see `commands.md`).

## 3. Chunk 512 → 1024 (`raw/port/`)

Fast and precise, same request as step 2. Server 1 with `INKWELL_PT=512` writes the file; server 2 with
`INKWELL_PT=1024` on the same folder; server 3 with `INKWELL_PT=1024` on an empty folder (cold reference).

| version | mode | server 2 at start | server 2: tokens from cache | server 2 answer vs chunk 512 | cold 1024 vs chunk 512 |
|---|---|---|---|---|---|
| A | fast | 0 usable files | 0 | differs (char 53) | differs (char 53) |
| A | precise | 0 usable files | 0 | same | same |
| B | fast | 1 usable file, "KV from disk: 14978 tokens in 0.21s" | 14,978 | same | differs (char 53) |
| B | precise | 1 usable file, "KV from disk: 14978 tokens in 0.24s" | 14,978 | same | same |

In fast mode a cold read with chunk 1024 gives another greedy text than with chunk 512 (both versions): the chunk
changes the numerics of the prompt path. The file of chunk 512 loaded by B continues the text of chunk 512.

## 4. Size and time on disk (`raw/sizes/`, `scripts/sessions.py`, `scripts/sizes_table.py`)

The stage `sizes` of 2026-12-13 (same corpus and lengths): fast IQ3, `--ctx 140000`, five documents written by one
server, then three restarts that resume each one (rotated order), then each file read once without the Windows file
cache ("cold read"). Chunk 512 with q8, 2048 with q4 (chosen by the engine, same in A and B). One run per version.

KV q8:

| prompt tokens | file A | file B | save A / B | cold read A / B | resume A, 3 restarts | resume B, 3 restarts | whole request after restart A / B (first restart) |
|---|---|---|---|---|---|---|---|
| 13,080 | 994,227,945 | 742,569,706 | 3.0 / 2.1 s | 1.80 / 1.35 s | 0.29 / 0.24 / 0.28 s | 0.19 / 0.19 / 0.24 s | 1.07 / 0.77 s |
| 38,760 | 1,441,368,110 | 1,189,709,866 | 4.1 / 3.6 s | 2.60 / 2.15 s | 0.42 / 0.44 / 0.50 s | 0.38 / 0.40 / 0.47 s | 1.28 / 1.05 s |
| 60,253 | 1,815,604,220 | 1,563,945,986 | 5.6 / 4.5 s | 3.33 / 2.83 s | 0.59 / 0.63 / 0.66 s | 0.53 / 0.56 / 0.54 s | 1.55 / 1.28 s |
| 86,631 | 2,274,897,963 | 2,023,239,716 | 6.6 / 5.6 s | 4.11 / 3.65 s | 0.92 / 0.83 / 0.91 s | 0.67 / 0.68 / 0.69 s | 2.00 / 1.53 s |
| 116,569 | 2,796,178,426 | 2,544,520,184 | 8.1 / 7.6 s | 5.05 / 4.59 s | 1.22 / 0.99 / 1.19 s | 1.06 / 0.89 / 0.91 s | 2.36 / 2.01 s |

KV q4:

| prompt tokens | file A | file B | save A / B | cold read A / B | resume A, 3 restarts | resume B, 3 restarts | whole request after restart A / B (first restart) |
|---|---|---|---|---|---|---|---|
| 13,080 | 1,642,051,268 | 635,418,306 | 4.9 / 1.8 s | 2.99 / 1.16 s | 0.32 / 0.33 / 0.37 s | 0.16 / 0.16 / 0.16 s | 1.40 / 0.73 s |
| 38,760 | 1,878,820,867 | 872,187,919 | 5.1 / 2.6 s | 3.39 / 1.58 s | 0.39 / 0.44 / 0.45 s | 0.24 / 0.24 / 0.24 s | 1.55 / 0.87 s |
| 60,253 | 2,076,986,315 | 1,070,353,370 | 6.3 / 3.3 s | 3.76 / 1.94 s | 0.46 / 0.53 / 0.45 s | 0.34 / 0.34 / 0.34 s | 1.72 / 1.04 s |
| 86,631 | 2,320,191,494 | 1,313,558,541 | 6.6 / 3.8 s | 4.23 / 2.38 s | 0.66 / 0.64 / 0.57 s | 0.42 / 0.42 / 0.47 s | 2.11 / 1.20 s |
| 116,569 | 2,596,219,847 | 1,589,586,909 | 7.3 / 4.5 s | 4.68 / 2.87 s | 0.81 / 0.69 / 0.81 s | 0.62 / 0.56 / 0.51 s | 2.26 / 1.49 s |

- Every file of B is smaller by the same amount at every length: 251,658,234-251,658,247 bytes in q8 and
  1,006,632,938-1,006,632,962 bytes in q4, that is 83.9 MB and 335.5 MB per checkpoint (3 per file). This is
  `chunk` positions of the sliding-window rings, 163,840 bytes per position (40 sliding-window slots x 4,096 bytes of K
  and V, `src/vram.rs`): 3 x 512 x 163,840 = 251,658,240 in q8, 3 x 2,048 x 163,840 = 1,006,632,960 in q4.
  It is why the q4 files were larger than the q8 ones (2026-12-13: "not checked in the code"): q4 reads prompts in
  chunks of 2,048, so its rings, and its checkpoints in 0.8.1, are larger.
- In the fast files of step 2 (chunk 1024, 2 checkpoints) B saves 335,544,315 bytes (1,102,390,831 → 766,846,516);
  in the precise ones (chunk 512) 167,772,154 bytes (772,392,514 → 604,620,360).
- The A column repeats the 2026-12-13 numbers of the same stage within a few percent (file sizes within 0.1%).
- Save, cold read and resume are shorter in B by about the bytes it does not write or read; one run per cell, so
  differences of a few hundredths of a second are within the noise.

## 5. Old and broken files (`raw/bad/`)

Fast mode. Server 1 writes the file of code-16k into an empty folder. A second folder gets that file cut at half
(same name) and the fast file of the other version from step 2 (`old_…`). Server 2 starts on it and gets the same
request twice.

| version | at start | request 1 | request 2 | folder after |
|---|---|---|---|---|
| A (0.8.1 file of its own cut at half, B file whole) | 0 usable files | prompt read again (0 from cache), same answer as server 1 | 14,978 from cache, same answer | the cut file replaced by a whole one (1,102,390,831 bytes); the B file left as it was |
| B (B file cut at half, 0.8.1 file whole) | 0 usable files | prompt read again (0 from cache), same answer as server 1 | 14,978 from cache, same answer | the cut file replaced by a whole one (766,846,516 bytes); the 0.8.1 file left as it was |

No error, no panic, no refused request. A file of the other version is skipped but not deleted: after an update to B
the 0.8.1 files stay in the cache folder until the size limit (`--kv-cache-gb`, 40 GB) removes them, if it counts
them (not checked).

## 6. Speed and largest context (`raw/speed/`, `raw/ctxauto/`)

`inkwell matrix`, prompt of 32,768 tokens and 128 generated, one run per cell:

| file, KV | A prompt / generation tok/s | B prompt / generation tok/s |
|---|---|---|
| fast IQ3, mix | 1,890.2 / 70.29 | 1,889.1 / 70.29 |
| precise NVFP4, q8 | 1,315.4 / 61.46 | 1,315.1 / 61.35 |

`inkwell serve --ctx auto` (fast) and `--mode precise --kv q8 --ctx-precise auto`: in both versions fast 262,144
tokens, chunk 512, 0.70 GiB of VRAM free; precise 65,536 tokens, 515 experts in RAM (2.15 GiB), chunk 512, 0.48 GiB
free. The VRAM layout does not change: the rings are as long as before, only the checkpoints are shorter.
