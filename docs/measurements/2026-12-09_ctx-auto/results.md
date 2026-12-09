# `serve --ctx auto`: startup plan against the real engine, and the price of the small prompt chunk, 2026-12-09

Two questions, asked before merging [#39](https://github.com/fullo/inkwell/pull/39):

- **A.** Does the context chosen by `--ctx auto` really keep every weight in VRAM, and is it the largest one that does?
- **B.** `auto` reaches its largest context by reading the prompt in chunks of 512 tokens. How much prompt speed does
  that cost against chunks of 1,024 and 2,048 tokens?

Everything below is measured unless a sentence says "deduced" or "computed".

## Conditions

- **Code:** branch `claude/ctx-auto`, commit 4a5f4f4, checked out as a detached worktree in `F:\claude\ctxauto\src`.
  The checkout in `F:\GitHub\Inference` was not touched.
- **Binary:** `cargo build --release`, `F:\claude\ctxauto\target\release\inkwell.exe`, md5
  0364b338af7ee2ed12429a885467a8cd.
- **Machine:** TELETRAN-1, RTX 5060 Ti 16 GB (the engine sees 15.90 GiB in total and 14.82 GiB free at every start).
- **Desktop VRAM:** 1,349 MiB before the first run, 1,260 to 1,410 MiB before each run (`vram_before_mib` in
  `raw/commands.txt`), 1,284 MiB at the end. No other engine was running: the scripts wait until no `inkwell`,
  `llama-server` or `ollama` process is left.
- **Weights:** fast = Inkling-2-Mini UD-IQ3_XXS (10.61 GiB in VRAM), ultra-fast = UD-IQ2_XXS (7.66 GiB), precise =
  official NVFP4 (14.05 GiB).
- **A:** `inkwell serve … --port 8095 --kv-cache-gb 0`, one start per row; the profile is read from
  `/v1/inkwell/profile` as soon as the server listens, then the server is stopped.
- **B:** `inkwell matrix <IQ3> q8 <CTX> bench` with `INKWELL_CORPUS=bench/corpus/llama.cpp` and `INKWELL_PT` set to
  the chunk, three runs each, median (min–max). The prompt fills the context (98,304 or 32,768 tokens).
- **Files:** `raw/A_startup_lines.txt` (stderr lines of each start), `raw/A_profiles_extract.txt` (`contexts`, `vram`
  and `engine` of each profile), `raw/B_matrix.jsonl` (the JSON line of each run), `raw/commands.txt` (command, VRAM
  and times of each run), `scripts/`. These were copied as text from `F:\claude\ctxauto\` on the PC; the complete
  stderr files, the complete profiles and the build log stay there.

## A. What each start got

| mode | KV | context asked | context | prompt chunk | weights in RAM | VRAM free after loading | ready in |
|---|---|---|---|---|---|---|---|
| fast | q8 | 131072 | 131072 | 1024 | none | 0.50 GiB | 42.8 s (*) |
| fast | q8 | 139264 | 139264 | 512 | none | 0.81 GiB | 5.4 s |
| fast | q8 | 147456 | 147456 | 512 | none | 0.66 GiB | 6.3 s |
| fast | q8 | 155648 | 155648 | 512 | none | 0.53 GiB | 5.5 s |
| fast | q8 | 163840 | 163840 | 512 | **18 experts, 0.06 GiB** | 0.47 GiB | 6.0 s |
| fast | q8 | `auto` | **156672** | 512 | none | 0.53 GiB | 5.5 s |
| fast | mix | 131072 | 131072 | 2048 | none | 0.53 GiB | 5.6 s |
| fast | mix | 139264 | 139264 | 2048 | none | 0.47 GiB | 5.6 s |
| fast | mix | 147456 | 147456 | 1024 | none | 1.24 GiB | 5.6 s |
| fast | mix | 155648 | 155648 | 1024 | none | 1.16 GiB | 6.4 s |
| fast | mix | 163840 | 163840 | 1024 | none | 1.09 GiB | 5.3 s |
| fast | mix | `auto` | **262144** (the cap) | 512 | none | 0.69 GiB | 6.4 s |
| ultra-fast | q8 | `auto` | **262144** (the cap) | 2048 | none | 0.47 GiB | 21.9 s (*) |
| precise | q8 | `auto` | **65536** (the minimum) | 512 | **457 experts, 1.91 GiB** | 0.47 GiB | 52.6 s (*) |
| fast, `INKWELL_PT=1024` | q8 | `auto` | **131072** | 1024 | none | 0.50 GiB | 29.0 s (*) |

Largest context that keeps every weight in VRAM, as the profile reports it (`vram.modes.<mode>.largest_context_in_vram`):

| mode | KV | chunk 2048 | chunk 1024 | chunk 512 |
|---|---|---|---|---|
| fast | q8 | 83968 | 135168 | 160768 |
| fast | mix | 144384 | 239616 | 262144 (the cap) |
| ultra-fast | q8 | 262144 (the cap) | 262144 | 262144 |
| precise | q8 | 0 | 0 | 0 |

What the table shows:

- **The plan made before loading matches the engine in all 15 starts.** `vram.modes.<mode>.all_in_vram` (computed at
  startup) equals `engine.all_in_vram` (what the loaded engine reports) in every profile.
- **Fast, 8 bits: `auto` gives 156,672 tokens with no weight in RAM.** 155,648 and 156,672 keep every weight in VRAM;
  163,840 sends 18 experts (0.06 GiB) to RAM. The profile puts the limit at 160,768; contexts between 156,672 and
  163,840 were not started.
- **`auto` stops 4,096 tokens below that limit** (156,672 against 160,768; with `INKWELL_PT=1024`, 131,072 against
  135,168). Computed from the code: `auto` leaves 64 MiB of the free VRAM alone (`AUTO_CTX_MARGIN`), which is 3,855
  tokens at 17,408 bytes per token, and contexts are multiples of 1,024.
- **Fast, mixed KV and ultra-fast: `auto` reaches the cap of 262,144 tokens.**
- **Precise: no context keeps every weight in VRAM** on this card (the weights alone are 14.05 GiB of 14.82 free), so
  `auto` gives the minimum, 65,536, the same as the default, with 1.91 GiB of experts in RAM.
- **`auto` sizes the context for the 512-token chunk.** With 8 bits it reads the prompt in chunks of 512 tokens,
  where a context of 131,072 would get 1,024; with the mixed KV it gets 512 where 163,840 gets 1,024. Measurement B
  gives the price.

(*) Four starts took longer. Measured: the first IQ3 start was ready after 42.8 s with an upload of 5.41 s (about 37 s
before the upload); the uploads of IQ2, NVFP4 and of IQ3 right after NVFP4 took 20.65, 51.59 and 27.85 s, against
4.4–5.4 s for the others. Deduced, not verified: the file was not (or no longer) in the operating system's file
cache. It does not depend on the context.

A profile also lists the modes that are not loaded: started with `--mode precise` and no `--ctx`, `contexts.fast` is
the default 204,800 and `vram.modes.fast.all_in_vram` is `false`, which is what the fast mode would get after a
switch. `engine` is the loaded one.

## B. Prompt chunk of 512, 1,024 and 2,048 tokens (fast weights, KV at 8 bits)

Tokens per second, median (min–max) of three runs:

| prompt | chunk | prompt reading | generation |
|---|---|---|---|
| 98,304 tokens | 512 | 1231.4 (1231.3–1232.1) | 57.13 (57.10–57.14) |
| 98,304 tokens | 1024 | 1450.8 (1449.5–1451.0) | 57.12 (57.12–57.13) |
| 32,768 tokens | 512 | 1419.1 (1417.8–1419.9) | 68.16 (68.00–68.18) |
| 32,768 tokens | 1024 | 1711.8 (1710.5–1712.0) | 68.12 (68.12–68.13) |
| 32,768 tokens | 2048 | 1888.0 (1887.0–1888.1) | 68.14 (68.12–68.16) |

No run moved experts to RAM (no "weights in RAM" line; `host_weights_gib` is 0.24 in all 15, which, deduced from
`src/gpu.rs`, is the embedding table), so the rows differ only by the chunk.

Computed from the medians:

- **98,304 tokens:** the 1,024 chunk reads 17.8% faster than the 512 one (the 512 chunk is 15.1% slower). Reading the
  whole prompt takes 79.8 s with 512 and 67.8 s with 1,024.
- **32,768 tokens:** 1,024 reads 20.6% faster than 512; 2,048 reads 10.3% faster than 1,024.
- **Generation does not depend on the chunk** (differences under 0.3%).

## What follows for `auto`

- With 8 bits on this card, `auto` trades prompt speed for context: 156,672 tokens read in chunks of 512, against
  131,072 tokens read in chunks of 1,024 (`INKWELL_PT=1024 --ctx auto`). That is 25,600 more tokens for a prompt read
  about 15% slower; generation is the same.
- The defaults stay as they are (`--ctx 204800`, `--ctx-precise 65536`): this folder does not measure a whole
  session, so it cannot say which of the two a long agent task prefers.

## Not measured

- Prompt reading by chunk with the mixed KV, and at contexts above 98,304 tokens.
- Contexts between 156,672 and 163,840 with 8 bits, and above 163,840 with the mixed KV at explicit sizes.
- A whole agent session (several compactions) with `auto` against a fixed context.
