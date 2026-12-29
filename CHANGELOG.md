# Changelog

## v0.10.0 (2026-12-29)

Two more models, each with its own engine, chosen by `general.architecture` of the GGUF: **Qwen4-35B-A3B**
(`qwen4exp`, CUDA and Metal) and **Mistral 5 Nano** Preview (`nemochonk`, CUDA). Inkling's engine is meant to stay
as it was: at each step of this work its `logprobs` were byte for byte those of the step before. Numbers and links:
README section "Other models" / "Altri modelli".

- **CPU references** `inkwell qwen4-ref` and `inkwell mistral5-ref` (src/qwen4.rs, src/mistral5.rs), checked against
  llama.cpp on the CPU (perplexity 4.066 = 4.066 for Qwen4; 4.246 against 4.247/4.250 for the Nano). New weight types:
  MXFP4 (bit for bit as gguf-py) and IQ3_S (bit for bit as llama.cpp); tokenizer pre-splits `qwen4`/`qwen35` and
  `tekken-num3`; the chat templates of both GGUFs.
- **Qwen4 on CUDA** (src/qwen4_gpu.rs, src/kernels_qwen4.cu): DeltaNet, QSA, 4 residual streams, PLE n-gram table on
  the CPU, 256 experts top 8 with an LRU cache over VRAM slots, one CUDA graph per token, prompt in chunks of 512
  (`INKWELL_Q4_PT`), two fused kernels. KLD against the CPU 0.000079 (93/93), generation 65.7-66.2 tok/s, prompt
  441.5 tok/s on 2,300 tokens, the same logits at every run (the fused `q4_hc_down` no longer adds with float atomics).
  It also loads the IQ3_XXS and IQ3_S weights of Unsloth's newer files; those kernels have not run on a GPU yet.
- **Qwen4 on Metal** (src/metal/qwen4.rs, kernels_qwen4.metal): the same steps, one recording per conversation,
  independent kernels without barriers, gate/up/SwiGLU fused. KLD 0.000558 (93/93), generation 62.6 tok/s, prompt
  402.4 tok/s on an M5 Pro with `UD-IQ3_XXS`.
- **Mistral 5 Nano on CUDA** (src/mistral5_gpu.rs, kernels_mistral5.cu): DeltaProduct, indexer attention, 3 residual
  streams, 512 experts top 10 copied from the mapped file into an LRU cache, CUDA graph, prompt in chunks. KLD against
  the CPU 0.00012 token by token, generation 15.9 tok/s, prompt 57-61 tok/s.
- **Both behind `inkwell serve`:** OpenAI, Anthropic and Ollama endpoints, tool calls, reasoning, effort, loop guard,
  API key; KV `f16`/`q8`/`q4`/`mix` (`--kv`, default `mix`); checkpoints in memory and in the disk cache
  (`--kv-cache-dir`, `.q4snap`/`.n5snap` files signed with model, adapter, KV and context); LoRA "uncensored" per
  request from the model name (`--lora`, PEFT adapters of OpenUncensored). Not yet: console telemetry, named sessions,
  `inkwell chat`.
- The `inkwell` skill has a `qwen4.py` script and a Qwen4 section.
- [Inkpen](https://github.com/fullo/inkpen) 0.7.1 reads the context of a one-model server (Qwen4, Nano) from the
  profile instead of Inkling's fields.

**Security** (`src/access.rs`; hardening, no known way to exploit either from a web page)

- A `Host` header whose port is not a number is refused: `127.0.0.1:8085@evil.example` was read as `127.0.0.1`.
- `--api-key` counts 16 characters, as its message says, not 16 bytes: 8 accented letters were accepted.
- 15 more adversarial tests of the access rules, written for #81.

## v0.9.0 (2026-12-22)

For the programs that drive Inkwell: the context of a loop stop in every response, the Claude Code skill as a plugin,
and a fixed code-generation test. The engine does not change (same kernels, weights, defaults and generated text), so
this release has **no speed measurements**: the benchmark numbers in the README and in the docs stay those of 0.8.x.

- The `inkwell` skill for Claude Code is now a plugin at the root of the repo (`.claude-plugin/plugin.json`,
  `skills/inkwell/`), installable from the `fullo-plugins` marketplace. `ask.py` also takes the brief from standard
  input, writes a single file with `--write`, reads and writes UTF-8 on every system, and has a `--timeout`. The
  regression test `tests/regress-codegen/c1-claude-skill` uses this skill instead of its own copy. README sections
  "Using Inkwell from Claude Code" / "Usare Inkwell da Claude Code".
- **The context of a loop stop:** every response carries `inkwell_loop` next to `inkwell_stop_reason` (in `usage`; at
  the top level in Ollama; in the last usage chunk or event of a stream). After a stop of the loop guard it says which
  part looped, the repeated text, how many times it came back, the token where it started and the one where it
  stopped, and the last 200 characters before the loop, so that a client can write a precise resume message. In every
  response it has the token counts and the settings used (mode, effort, temperature, `top_p`, guard thresholds). The
  thresholds and the generated text do not change.
- **A fixed code-generation test:** `tests/regress-codegen` gives the same five-step task (a real C and web project, up
  to a green CI) to Claude Code with the skill, to Claude Code with Inkling as its model, and to pi with Inkpen, and
  records tokens, stops and steps done. With the code of this release and Inkpen 12d12ea, pi did 5 steps of 5
  ([results](tests/regress-codegen/results/2026-12-21.md)); one run, not a success rate.
- [Inkpen](https://github.com/fullo/inkpen) 0.7.0, the pi extension, comes out with this release: it stops
  a session that keeps reading lines it has already seen.

## v0.8.2 (2026-12-21)

Ideas taken from the basalt engine (see `docs/measurements/2026-12-20_basalt`): smaller checkpoints, an optional
loan of the prompt buffers to the experts, and prompt reading that gives the same bytes on every run.

- **The version over HTTP:** `/health` and `/v1/inkwell/profile` carry `version`, and the console shows it next to the
  model name. `docs/inkwell-profile.example.json` has the speeds of 0.8.1 for the rows with experts in RAM (precise,
  and fast with 8-bit memory at 256K), from [docs/measurements/2026-12-21_v0.8.1-readme](docs/measurements/2026-12-21_v0.8.1-readme/results.md).

- **Smaller checkpoints, independent of the prompt chunk (CUDA):** a checkpoint (in RAM and in the disk cache) keeps
  only the last 1,024 positions (the window) of each sliding-window ring, not the whole ring of window + prompt chunk
  positions. By the sizes in the code, a checkpoint is about a third smaller with 512-token chunks and half with
  1,024; a file saved with one chunk now loads into an engine reading prompts with another. **File format change:**
  disk-cache files written by 0.8.1 and earlier do not match the new signature and are ignored (the prompt is read
  again). The Mac backend is unchanged.
- **Prompt buffers lent to the experts (CUDA, off by default, `INKWELL_LOAN=1`):** with experts in RAM, the
  chunk buffers and the staging buffers of prompt reading are idle while tokens are generated; with `INKWELL_LOAN=1`
  they hold extra places of the GPU expert cache, and the prompt is read in chunks of 1,024 tokens instead of 512
  (unless `INKWELL_PT` forces a size). The places start empty at each answer and the expert cache fills them on its
  misses (a one-way copy each; `INKWELL_LOAN_FILL=1` copies the most used experts into all of them at once). Those
  in the chunk buffers go back (no bytes move) before a prompt chunk of more than 256 tokens, those in the staging
  buffers before a chunk of 64 or more; chunks of up to 256 tokens have small buffers of their own
  (`INKWELL_LOAN_SMALL` changes the size; their VRAM is set aside before the experts are placed, so a few more
  experts are in RAM while a prompt is read). Precise file, 8-bit KV, 0.8.1 → `INKWELL_LOAN=1`: 32K prompt 1,315 →
  1,516 tokens/s, generation 61.6 → 62.2; six short turns 17.49 → 17.33 s; with 512-token chunks the quality checks
  give the same digits and resumed answers are identical to cold ones
  ([docs/measurements/2026-12-21_prompt-loan-small](docs/measurements/2026-12-21_prompt-loan-small/results.md)).
- **Prompt reading gives the same bits at every run (CUDA):** the small dense matrices of prompt reading (router,
  loop controller) split their sums over several blocks (split-K); the partial sums were added with atomics, in an
  order that changed from run to run. Each split now writes its own partial sum and a small kernel adds them in a
  fixed order, so with the default settings two runs of `pcheck`, `gpu-check` and a greedy conversation give the same
  bytes (before, only with `INKWELL_NO_SPLITK=1`). The digits differ from those with the atomics (another order of the
  sums) and stay within the checks: precise file, 8-bit KV, 65,536 tokens, pcheck max KL 0.0238, top-1 33/33
  (0.8.1 code: 0.0139 and 0.0174 in two runs, 32/33). Speed, 32K, 8-bit KV: precise 1,315 / 61.5 → 1,311 / 61.0, fast
  1,887 / 68.2 → 1,886 / 68.2; resumed answers identical to cold ones
  ([docs/measurements/2026-12-21_splitk](docs/measurements/2026-12-21_splitk/results.md)). The precise generation at 32K
  is lower because the new sums lead to another generated text, which copies more experts from RAM (290 against
  248-266): at 49K, where both copy about the same experts, generation is equal (57.2 / 57.2), and the time per
  decode step is the same (`dbench` 15.34 → 15.32 ms). Prompt reading costs 0.3-0.5%
  ([docs/measurements/2026-12-21_release-0.8.2](docs/measurements/2026-12-21_release-0.8.2/results.md)). `INKWELL_NO_SPLITK=1` still
  turns the split off.

## v0.8.1 (2026-12-20)

In Inkwell 0.8.1, with experts in RAM, the VRAM the KV cache has not reached yet holds copies of the most used experts
(an idea of Strata), and a LoRA on the attention output can be switched on per request, on CUDA and on the Mac.

- **Elastic expert places (CUDA):** with a context reserved larger than the conversation, the large KV streams past
  the conversation hold extra places of the GPU expert cache, filled at load with the most used experts in RAM. An
  expert in one keeps its place in RAM: filling a place is a one-way copy, leaving one moves no bytes. Places leave
  before the KV comes within 4,096 tokens of them and come back when a shorter conversation starts. Precise file,
  prompt / generation in tokens/s, off → on: 262,144 tokens reserved with 8-bit KV, short request 483 / 57.8 →
  1,389 / 70.2, *I promessi sposi* (99,206 tokens) 318 / 41.0 → 1,031 / 50.7; 131,072 reserved, 120,014 tokens of code
  584 / 43.7 → 999 / 45.4; 32K, six short requests 1,348 / 69.0 → 1,429 / 69.7. Quality unchanged within the run-to-run
  spread (32K, 5 runs each: top-1 97.24-97.43% off, 97.28-97.38% on); gpu-check gives the same digits on and off. The
  default server (fast file, 204,800 tokens, mixed KV) keeps every fast weight on the card, so its speed is unchanged.
  Not with an f16 KV. `INKWELL_NO_ELASTIC=1` turns it off, `INKWELL_ELASTIC_LOG=1` logs every change
  ([docs/measurements/2026-12-20_elastic-experts](docs/measurements/2026-12-20_elastic-experts/results.md)).
- `gpu-check` and `pcheck` take `INKWELL_CTX` (default 4,096), to check the expert cache with a larger context.
- Docs (2026-12-21): every README and benchmark number of Inkwell with experts in system memory measured again with
  0.8.1 ([docs/measurements/2026-12-21_v0.8.1-readme](docs/measurements/2026-12-21_v0.8.1-readme/results.md)). With the
  prompt filling the context, generation is unchanged and prompt reading gains 1-4% at 32K and 12-26% at 128K-256K
  (precise q8 at 128K: 724 / 42.6 → 914 / 42.4); the book at 128K 845 / 49.7 → 1,046 / 50.7; a short request with
  393,216 tokens reserved and 8-bit memory 51.0 → 78.7 tokens/s. Against Unsloth's llama.cpp build the precise file
  now reads 6% slower on 32K of code (was 10%) and 1% faster on the five short public requests.
- LoRA on Metal too (the same switch per request): on the M5 Pro gpu-check and pcheck pass with the adapter, ppl
  +1.15%, prompt reading unchanged, writing −11% with noisy runs (5-16%); partial refusals 6 → 0 of 16
  ([results-mac](docs/experiments/2026-12-20_lora-uncensored/results-mac/results.md)).
- `--lora FILE`: a LoRA on the attention output projection (PEFT safetensors, for example the OpenUncensored adapter
  of Inkling-2-Mini), added at run time on top of any quantization. In `serve` a model name with `uncensored` turns
  it on for that request, without reloading the weights; the KV is not reused across a switch and the disk cache keeps
  the two states apart. Measured on CUDA with the OpenUncensored adapter: ppl +1.2% (precise and fast), generation
  −5%, prompt reading −0.7%; on 16 cybersecurity prompts the partial refusals go from 8 to 0
  ([docs/experiments/2026-12-20_lora-uncensored](docs/experiments/2026-12-20_lora-uncensored/README.md)).

## v0.8.0 (2026-12-13)

In Inkwell 0.8 the server, the model file parser and the disk cache check their input before using it, a key can
protect the API, named sessions keep projects apart on disk, and tests run on several levels. On the
Mac, the console works and prompts are read on the matrix units of M5 and later. The CUDA engine runs the same kernels
as 0.7.4.

- **Breaking:** a server started with `--host 0.0.0.0` (or any address other than loopback) needs `--api-key`; with a
  key, programs of the same machine need it too, unless `--local-no-key` (details below).
- **Mac, M5 Pro:** prompt reading at 2,000 tokens 395.3 → 573.9 tokens/s (fast) and 398.8 → 555.0 (ultra-fast),
  from the GEMMs and the prompt attention on the matrix units of M5 and later; writing unchanged (52.3 and 56.4). With
  16-bit KV Inkwell now also reads faster than llama.cpp on the same Mac (1.28 times at 2,020 tokens, 1.41 at 32,021),
  where v0.7.3 read 1.14 times slower at 2,020 tokens
  ([docs/measurements/2026-12-13_v0.8-mac-m5/readme](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md)).
- **CUDA, RTX 5060 Ti:** speed within 1% of 0.7.4 in the 32K-256K tests; the gpu-check and pcheck limits, a one-time
  comparison with llama.cpp (same tokens in 6 of 6 cases, same top-1 token in 96.9-100% of the positions) and the key
  with the console, pi and Inkpen ([docs/measurements/2026-12-13_v0.8-cuda](docs/measurements/2026-12-13_v0.8-cuda/results.md)).
- Not measured: the precise mode on the Mac (issue #63).

### CUDA measurements for 0.8 (docs/measurements/2026-12-13_v0.8-cuda)
- `inkwell verify`: the fast, ultra-fast and precise files match the measured SHA-256 and have valid headers.
- `gpu-check` / `pcheck` limits `--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`, at least twice
  the worst clean run, the same for every file and KV type; dropping `rmsnorm` or `pos_add` on purpose gives FAIL.
  Dropping `moe_combine` or `attn_decode` did not change the result, so the limits were not tested on those faults.
- Speed: 32K to 256K within 1% of 0.7.4; the public requests 3-4% below the published 0.7.4 numbers, but as fast as the
  0.7.4 binary run the same afternoon. The resume of a 128K conversation could not be compared cleanly (the weights
  loaded slowly from disk that day for both versions).
- The key: 401 without it or with a wrong one, 403 with a foreign `Origin`, the console page and pi with Inkpen
  through the key; the `/inkpen` panel of pi was not run (interactive).

### Sessions: one in VRAM, the others saved on disk (issue #79)
- `X-Inkwell-Session: <name>` names the logical session (a project) of a request. When a request of another session
  arrives, the KV in VRAM is saved to the disk cache first, with the client's checkpoints still in memory, unless the
  disk already holds it or fewer than 2,048 tokens would be lost. Without a name, the same happens when a prompt would
  overwrite 2,048 tokens or more of the KV in VRAM. Before, the turns after a long prompt were never saved (a save
  needed 2,048 new tokens in one request), so they were read again after every change of project.
- A named session is saved after a request only when it read 16,384 new tokens or more (about 15 s of prefill),
  otherwise when another session takes the VRAM: saving every turn made the next request wait 6.5-7.6 s on the PC.
- The save after a long prompt runs after the answer is sent (it took 2.7-8.3 s before the end of the answer,
  `docs/measurements/2026-12-13_sessions`). The time a request waited is `usage.inkwell_queue_s` (Ollama API:
  `inkwell_queue_s`); `/v1/inkwell/profile` has `session` (the one in VRAM) and `activity` (for example a save).
- README: Inkwell is made for one user; sessions keep projects apart, not people.
- `sessions.json` in the cache folder says which files belong to which named session. When the cache is full,
  anonymous files go first, then the files of the sessions not among the `--sessions-keep` (default 3) used last,
  then those; pinned sessions never. A new file of a session replaces the older ones it continues: it takes over
  their states asked for by the client (`cache_control`, at most 4, the earliest) and drops their automatic ones,
  so a project keeps one file instead of one more (1.6-1.8 GB at 60-70K tokens) at every switch
  (docs/measurements/2026-12-13_sessions, section 6). A session that resumes from a file nobody owns takes it.
- Routes: `GET /v1/inkwell/sessions`, `POST /v1/inkwell/sessions/{name}/suspend`, `POST .../{name}/pin`,
  `DELETE /v1/inkwell/sessions/{name}`.

### Mac measurements for 0.8 (docs/measurements/2026-12-13_v0.8-mac-m5)
- **README, macOS**: the Mac numbers measured again with 0.8 on the M5 Pro: prompt reading 573.9 tokens/s (fast) and
  555.0 (ultra-fast) instead of 395.3 and 398.8, writing unchanged (52.3 and 56.4); against llama.cpp with KV in 16
  bits Inkwell now also reads faster (1.28 times at 2,020 tokens, 1.41 at 32,021). The needle at 262K keeps the v0.7.3
  result ([measurements](docs/measurements/2026-12-13_v0.8-mac-m5/readme/results.md)).
- **Prompt attention on the matrix units on by default** (M5 and later, issue #65): A/B on the M5 Pro, a 32,000-token
  prompt reads at 400 tokens/s instead of 360 (+11%), 2,000 tokens +3%; the perplexity of 32,000 tokens moves from
  3.4399 to 3.4403 and the KL against one token at a time stays of the size already seen. `INKWELL_METAL_ATTN_T=0`
  runs `attn_mma_b` as before.
- **`INKWELL_METAL_ICB` stays off** (issue #66): same NLL bits at every position, but writing 1.7-1.8% slower.
- **Per-kernel profile** (issue #61): for a prompt the sum of the kernels is the real time within 2-5%; for one token
  of writing it is 23-25% more (1,745 short kernels, each in its own encoder). Table of the heaviest kernels.
- **Console on the Mac** (issue #60): expert map, token path, 5 alternatives, KV label (`Q8`, `Mix(8192)` by default)
  and the Apple GPU panel checked; cost in the README: cumulative −0.5%, token by token −1.8%.
- Precise mode on the Mac (issue #63) not measured: the NVFP4 model could not be copied from the PC.

### Metal: prompt attention on the matrix units (issue #65)
- `INKWELL_METAL_ATTN_T=1` on M5 and later: `gemmt_attn_b`, the prompt attention with both products (Q·K and P·V)
  on the Metal 4 matrix units with f32 operands and sums, the softmax, sink and gate unchanged. The half-operand
  attempts lost quality; f32 keeps it: `metal-test` (check 9) finds it within 2.3e-7 of `attn_mma_b`. Older GPUs and
  `INKWELL_METAL_ATTN_T=0` run `attn_mma_b` as before; on by default since the measurements above.

### Metal: per-kernel profile (issue #61)
- `profile <model> [pos]` and `pprof <model> [tokens before]` work on the Mac, with the output of the CUDA engine
  (time, launches, time per launch, name), plus the wall time of the same step or chunk without the profile.
- The Metal profile times the kernels with GPU timestamps: each kernel gets its own encoder of the usual command
  buffers (Apple GPUs sample counters only at encoder boundaries), ordered by a fence. Before, every kernel ran in a
  command buffer of its own, whose cost was added to each kernel; `INKWELL_METAL_PROF=cb` keeps that way.
- `kbench` stays CUDA only, now said in its message.

### Metal: a token encoded once, replayed (issue #66, off by default)
- `INKWELL_METAL_ICB=1`: the ~1,700 kernels of a token are encoded once into an indirect command buffer (arguments
  in a buffer of their own, barriers on the commands, threadgroup memory per command) and replayed for every token,
  the counterpart of the CUDA graph. Recorded again when the console tracing changes the kernels; if a token cannot
  be recorded, every token is encoded as before. Off until measured against the default path (A/B, NLL).

### Fixes found checking v0.7.4
Found while checking v0.7.4 on Windows with the console and Inkpen. The engine computes the same numbers.

- **Console, "PCIe in generazione"**: with the expert cache it crossed the routing with the map of the experts in RAM,
  so it also counted experts the cache had already moved to VRAM (270 MB per token shown, 2.2 MB measured by the
  server). With the cache it now shows the bytes the cache brought from RAM, counted per request by the server
  (`pcie_bytes`, `pcie_tokens`, `expert_cache` in the request of `/v1/inkwell/telemetry`).
- **Console, token path**: drawn again when the number of experts in RAM per layer changes, so its tooltips follow the
  cache.
- **`inkwell <command> --help`** prints the usage; `inkwell serve --help` used to start the server.
- **`docs/inkwell-profile.example.json`**: fast and precise speeds of 0.7.4 (precise 32K, 8-bit memory: 45.1 → 60.3
  tokens/s); ultra-fast keeps the 0.7.0 measurements, the same code.
- **History, chapter 11** (`docs/storia.md`, `docs/history.md`): the expert cache, why and how it was measured.

### API, CI and the console on the Mac
- **`/v1/models`** gives each model name the context of the mode that runs for it (issue #64): it used to give the
  largest context of any mode to every name, for example 262,144 (ultra-fast) on a Mac whose fast mode was loaded with
  131,072, so a client could take the wrong limit.
- **CI**: a `check` workflow builds and runs the unit tests on Linux, Windows and macOS for every pull request and
  every push to main (issue #62). Before, only the release workflow built macOS, which is how PR #48 broke the macOS
  build unnoticed (fixed in PR #53).
- **Console on the Mac** (issue #60): the routing map, the token path and the token-by-token view with the 5 most
  likely tokens now work on the Metal engine, with the same JSON as on CUDA; the telemetry kernels are encoded only
  while a console polls. The memory label names the loaded KV (it said f16 with Q8). The video card panel shows the
  memory Metal allows the GPU and what Inkwell has allocated; load, power, temperature and frequencies are marked as
  not available on Apple GPUs. `metal-test` checks the three telemetry kernels against the CPU, and
  `metal-test --compile-only` compiles the Metal shaders and builds every pipeline on any Metal device: the `check`
  workflow runs it on macOS (the runner's virtual GPU has no Metal 3, so the engine cannot run there), so an error in
  the shaders, compiled only at startup, is seen before merging. Cost with the console open: in the Mac
  measurements above.

### Hostile input: model file, disk cache, HTTP
- **GGUF parser** (issue #82): every count, length and offset of the header is checked before it sizes an allocation
  or a slice (versions 2-3, counts bounded by the bytes left, arrays nested at most 8 deep, alignment a power of two,
  1-4 non-zero dimensions, whole blocks per row, every tensor aligned, inside the file and not overlapping another,
  no duplicate keys or tensors). A damaged or tampered file is an error, never a panic.
- **Disk KV cache** (issue #83): files are checked against their size at startup and against the engine before a
  load; new files (`INKV0002`) carry XXH64 checksums of the tokens, of every checkpoint and of the rows each checkpoint
  reads, verified while reading (the speed of the checksum: `cargo test --release -- --ignored xxh64_speed`; the cost on a
  real resume is measured with the 0.8 measurements). A file that fails is deleted and the prompt is read again
  instead of failing the request. Files are synced before the rename; `.tmp` files left by a write that never ended
  are deleted after 10 minutes (they were never deleted before). `INKV0001` files
  of v0.7.4 still load, without checksums.
- **HTTP server** (issue #81): a non-loopback `--host` needs `--api-key` (or `INKWELL_API_KEY`), sent as
  `Authorization: Bearer` or `x-api-key`. With a key every request needs it, also from this machine (a reverse proxy
  or a tunnel on the machine makes every client a local one); `--local-no-key` gives the programs of this machine
  their exemption back, and a request with forwarding headers (`X-Forwarded-For`, `Via`...) always needs the key.
  Without a key, only this machine with a `Host` of `localhost` or an IP address (against DNS rebinding). Requests
  with an `Origin` only from Inkwell's own pages or `--cors-origin` (CORS names the origin, no longer `*`;
  `--cors-origin '*'` only with a key). Bodies up to 32 MB (`--max-body-mb`, 413 beyond); at most 64 open requests
  (503 beyond). The GUI and the console ask for the key on a 401.
- **Server crash fixed**: one request with a huge `Content-Length` (for example 10^12) that the server refused, then
  closed, ended the process: tiny_http 0.12 allocated the declared size to discard the unread body. tiny_http 0.12.0
  is now in `vendor/tiny_http` with that buffer capped at 64 KB (one line changed). The defect was in earlier
  versions too (read in the code of tiny_http; reproduced only on this branch).
- **Refused requests no longer hold one of the 64 places** while tiny_http waits for a body they never send, and
  the 503 of a request with a body is written off the accept loop: 65 idle connections used to stop the server.
- Tests: 30 adversarial tests of the access rules and of the real accept loop and `handle()` on a socket (Host
  spellings, DNS rebinding, Origin, key tricks, body limits, forwarded requests, slow and idle connections).
- **Breaking**: a server started with `--host 0.0.0.0` and no key no longer starts; with a key, programs of the
  same machine that send no key need it, or `--local-no-key`. Inkpen sends the key from `INKWELL_API_KEY` (Inkpen
  PR #16).

### Tests on several levels (issue #84)
- **Dequantization against llama.cpp**: the CPU dequantization of 14 block types (F16, BF16, Q8_0, Q4_K, Q5_K,
  Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, IQ4_XS, IQ1_S, NVFP4) is compared in CI with gguf-py 0.19.0, the
  Python reference of llama.cpp, on random blocks (`tools/gen_dequant_golden.py`); Q2_0, which gguf-py does not
  have, with a block written by hand. All match within 1e-6 (relative).
- **Fuzzing in CI**: a coverage-guided fuzz target of the GGUF parser (`fuzz/`, `cargo +nightly fuzz run gguf`),
  one minute on every pull request.
- **`inkwell verify [FILE...]`**: SHA-256 of the model files, compared with the files Inkwell was measured with
  (`docs/measurements/2026-12-09_v0.7-release/models.md`), plus the header check (issue #82).
- **`docs/testing.md`** (and `.it.md`): the levels, and the rule that every kernel change comes with a numerical
  test (`gpu-check`, `pcheck`, `metal-test`) in its pull request; a pull request template asks for it.

### Metal: prompt GEMMs on the matrix units of Metal 4 (M5 and later)
- On M5, M6, A19 and A20 chips the GEMMs of prompt reading (experts and dense projections) run on the matrix units
  of the GPU cores with the Metal 4 tensor API, as llama.cpp does there (`kernel_mul_mm_id_tensor`). Each f32 operand
  goes in as two halves, three products with f32 sums, so the results stay as close to the one-token path as before.
  M5 Pro, 2,000-token prompt: 395 → 545 tokens/s (IQ3_XXS), 399 → 558 (IQ2_XXS); writing unchanged.
  Measurements: [docs/measurements/2026-12-12_metal-tensor-gemm](docs/measurements/2026-12-12_metal-tensor-gemm/results.md).
- The tensor kernels compile in a second library (language 4.0) alongside the main one. `INKWELL_METAL_NO_TENSOR=1`
  turns them off, `INKWELL_METAL_TENSOR=1` tries them on other Metal 4 GPUs, `INKWELL_METAL_TENSOR_HALF=1` uses plain
  half operands (+64% instead of +38%, with a larger difference from the one-token path).
- `metal-test` checks the tensor GEMMs of every weight type against the CPU.

## v0.7.4 (2026-12-12)

The CUDA engine gets a cache of experts managed by the GPU: when the weights do not fit in VRAM, the experts that the
text needs move to the card while it writes. Measured on the RTX 5060 Ti 16 GB against the README numbers of v0.7.0,
with 8-bit memory ([docs/measurements/2026-12-12_v0.7.4-release](docs/measurements/2026-12-12_v0.7.4-release/results.md)):

- **Precise mode, writing:** 45.1 → 59.8 tokens/s with 32K tokens of source code, 28.3 → 42.6 with 128K, 33.4 → 49.7
  on a 99,206-token book.
- **Fast mode at 262,144 tokens** (1.93 GiB of experts in RAM): writing 31.0 → 37.8 tokens/s; with the 393,216-token
  context full and 4-bit memory 36.9 → 41.4.
- **Quality unchanged:** perplexity within the noise of three runs, needle in a haystack 20 of 21, and with split-K off
  the same digits as 0.6.
- Where every expert stays on the card (fast and ultra-fast modes up to 128K) the code is the one of 0.7.0.

The Metal engine computes the same numbers as in 0.7.3; this release adds the llama.cpp comparison on the M5 Pro.

### Expert cache managed by the GPU (CUDA)
- **With experts in RAM** (precise mode, or any context that does not fit), the VRAM places of the experts are the
  slots of one LRU cache over all layers. After every router of generation a kernel marks the 8 picks and, for each
  pick still in RAM, swaps it with the least recently used expert in VRAM of the same format and size, in any layer;
  a second kernel exchanges the bytes. Both run inside the CUDA graph, with no CPU work per token. The expert that
  leaves takes the RAM place of the one that enters, so RAM and VRAM use stay the same. The weights only move, so the
  GPU computes the same numbers; perplexity and needle in a haystack were measured equal to 0.7.2 (greedy text was
  already not deterministic in 0.7.2, and parts in the same way).
- **Prompt reading** keeps the bulk copy of 0.7: before a staged chunk, if generation ran since the last one, the
  copies and the staging tables are rebuilt from the placement on the GPU. The prompt does not move experts.
- Measured against 0.7.2 in precise mode with 8-bit KV, 3 alternated runs, medians
  ([docs/measurements/2026-12-12_expert-lru](docs/measurements/2026-12-12_expert-lru/results.md)): writing 45.4 →
  59.8 tokens/s with `matrix` at 32K (mixed KV 47.2 → 62.1); 62.2 → 66.3 in a 6-turn coding session at 64K, 50.3 →
  66.9 in one that changes topic (35.4 → 66.3 in its recipe turn). Prompt reading the same (`matrix`) or about 5%
  faster (sessions); VRAM, RAM and context unchanged. Not measured: Linux, and fast mode at 256K.
- `INKWELL_NO_EXPERT_LRU=1` keeps the fixed placement of 0.7. The server logs, per request, how many experts the cache
  brought from RAM; `matrix` prints the counters; the console's PCIe bytes per token come from the cache and its map
  of the experts in RAM is read again after each request. `INKWELL_LRU_WARM=N` (development) makes `ppl` generate N
  tokens first, to check prompt reading on a placement the cache has changed.
- Release measurements (2026-12-12, llama.cpp official b13171 and Unsloth's build b13146, same PC, same files): in
  precise mode with 32K tokens of source code Inkwell writes at 59.8 tokens/s against 53.7 (Unsloth, `-ncmoe 1`) and
  50.9 (official), and reads at 1,268 against 1,407 and 1,146; on five public requests 1,340 / 68.8 against
  1,375 / 61.1 and 1,328 / 56.8. Fast mode at 256K with 8-bit memory: 788 / 37.8 against 715 / 29.4 (`-ncmoe 2`) and
  291 / 19.6 (`-ncmoe 8`). Linux (WSL) was measured too: prompt 4-6% and writing 1-2% slower than on Windows.

### macOS
- **main builds on macOS again** (PR #53): the expert cache API that the server and the console call since PR #48
  exists in the Metal engine too, as no-ops (on a Mac every expert stays in the memory the GPU may use).
- **README EN/IT**: the public Mac numbers are those of the M5 Pro with 24 GB (v0.7.3). The M1 Pro with 16 GB stays
  as the minimum reference setup, the Mac counterpart of a 12 GB card (PR #52).
- **llama.cpp on the same M5 Pro** (official v1.1.1, build b12977), at the same KV bits, fast model, median of three
  alternated runs ([docs/measurements/2026-12-12_llamacpp-mac-m5](docs/measurements/2026-12-12_llamacpp-mac-m5/results.md)):
  - 16 bits (llama.cpp `-fa off`, both engines on the GPU): Inkwell writes 52.2 against 37.5 tokens/s after a short
    prompt and 29.4 against 26.2 after 32,021 tokens; llama.cpp reads a 2,020-token prompt faster, 447.1 against
    393.4 tokens/s; at 32,021 tokens both read at about 290.
  - 8 bits: llama.cpp needs `-fa on`, and on Metal that runs Inkling 2's attention on the CPU: 146.5 / 13.6 tokens/s
    (prompt / writing) at 2,020 tokens against Inkwell's 392.6 / 43.9.
  - Needle in a haystack at 32K tokens: 3 of 3 for both engines, with 16 and 8 bits.
- **History**: chapter 10 of `docs/storia.md` and `docs/history.md`, how Inkwell came to the Mac.

## v0.7.3 (2026-12-12)

The Metal engine gets faster and gets the compressed KV cache of the CUDA engine. Measured on a MacBook Pro with an
M5 Pro (20-core GPU, 24 GB), against v0.7.2 on the same Mac the same morning
([docs/measurements/2026-12-12_v0.7.3-mac-m5](docs/measurements/2026-12-12_v0.7.3-mac-m5/results.md)):

- **Writing:** fast model `UD-IQ3_XXS` 44.4 → 52.3 tokens/s, ultra-fast `UD-IQ2_XXS` 47.6 → 56.4.
- **Prompt reading** at 2,000 tokens: 327.0 → 395.3 and 329.6 → 398.8.
- **Context** with `--ctx auto`: 171,008 → 262,144 tokens.

The CUDA engine does not change. No other engine was measured.

### Metal engine
- **Matrix-vector products with 2 rows per simdgroup** (PR #44): each lane reuses its slice of the input for both
  rows, which keep the same sum order, so the results are the same bits. The threadgroups aimed at go from 256 to
  512. `INKWELL_METAL_GEMV_R` (1, 2, 4) and `INKWELL_METAL_GEMV_TG` set them.
- **Depth attention (`mix`) in one pass** over the pool instead of three (PR #44).
- **Independent work side by side** (PR #45). These are kernels without a barrier between them:
  - the three loop controllers of a layer;
  - the three sliding-window input norms;
  - the messages of every core layer of a pass, computed at once.

  The first part of a token's work goes to the GPU while the rest is still being encoded (`INKWELL_METAL_FLUSH`).
- **Prompt chunk up to 2,048 tokens** when memory allows (PR #46): the largest of 2,048, 1,024 and 512 that fits
  next to the context, leaving 1 GiB (`INKWELL_METAL_PT`, now 16 to 2,048). The sliding-window rings grow with it.
- **KV cache q8, q4 and mix** (PR #49), with the CUDA engine's layout, rounding and meaning. `--kv` is no longer
  replaced by `f16` on a Mac, and the default is `mix` as on CUDA.
  - The disk cache and the checkpoints save the compressed formats too.
  - With f16 the results are the same bits as v0.7.2, and its disk-cache files still load.
  - Perplexity of 4,000 tokens with q8: 3.6875 against 3.6823 in f16 (IQ3, prompt in chunks).
  - Needle in a haystack found at 32K and at 262K tokens with q8 and with mix.
  - Disk cache: a 12,375-token prompt is resumed in 0.09 s.
- Every change above was checked against v0.7.2: per-position log-probabilities identical (f16), `metal-test`,
  `gpu-check` (13 of 13) and `cargo test`. `metal-test` checks the compressed KV rows against the CPU (0 values
  differ).

### serve
- **On a Mac, without `--ctx`, the fast context is the largest one up to 204,800 tokens that fits** (PR #47). Before,
  it was 204,800 whatever the memory: on the 24 GB M5 Pro with f16 that took 17.64 of the 17.76 GiB Metal may use.
  With mix, v0.7.3 keeps 204,800 tokens in 3.52 GiB.
- A `--ctx` that does not fit on a Mac now prints a line that says so.

### Documentation
- README EN/IT, macOS section:
  - the M5 Pro measurements;
  - what still differs from the CUDA engine;
  - the new `INKWELL_METAL_*` variables.

## v0.7.2 (2026-12-11)

Small fixes found by trying the v0.7.1 Mac release as a user would. The engine does not change: the measurements in
[docs/measurements/2026-12-11_v0.7.1-mac](docs/measurements/2026-12-11_v0.7.1-mac/results.md) still hold.

### Fixes
- **`inkwell --version`** (also `-V` and `version`) prints the version; `inkwell` with no arguments prints the
  version and the usage instead of inspecting the default model (`inkwell inspect` still does that).
- **`chat`, `gen`, `tokenize` and `inspect` without a model file** use the ultra-fast model when the fast one is
  not there, with a line that says so, as `serve` already did. On a 16 GB Mac, where only the ultra-fast model fits, they stopped with
  an error on the missing `UD-IQ3_XXS` file.
- **`tokenize`** no longer prints the message about the KV cache on a Mac: it does not use the GPU.
- **README (EN/IT)**: the `xattr` command is needed only for a copy downloaded with a browser; `curl` and `gh` do not
  set the download mark.

## v0.7.1 (2026-12-11)

Inkwell runs on Macs with Apple chips (M1 and newer): a second engine written for Metal, chosen when the program is
built for macOS. The CUDA engine is the same code as in v0.7.0 (some shared parts moved to `src/shared.rs` and
`src/kvfile.rs`, unchanged), so the v0.7.0 measurements still hold for Windows and Linux. Measured on an M1 Pro with
16 GB, ultra-fast model `UD-IQ2_XXS` ([docs/measurements/2026-12-11_v0.7.1-mac](docs/measurements/2026-12-11_v0.7.1-mac/results.md)):
prompt reading 99.2 tokens/s at 2,000 tokens, writing 18.7 tokens/s, context 74,752 tokens with
`--ctx-ultra-fast auto`. No other engine was measured on a Mac.

### The Metal engine (`src/metal/`)
- **Same interface as the CUDA engine**, so the server, the console, the disk cache and every API work unchanged.
  The kernels are written in Metal Shading Language and compiled by macOS at startup (no Xcode needed); buffers are
  reached through their GPU addresses (Metal 3), as the CUDA kernels reach device pointers.
- **Weights without a copy.** The GGUF file is memory-mapped and handed to the GPU as it is; a file larger than the
  largest buffer Metal allows (9.53 GB on the M1 Pro) is cut into overlapping views.
- **Checked against the CPU reference**: every kernel and every weight type (`metal-test --model`), and 13 positions
  of a prompt end to end (`gpu-check`: same most likely token at all 13).
- **Prompt reading in chunks** of 512 tokens on the matrix units of the GPU (`simdgroup_matrix`), with sums in short
  blocks to keep the rounding of long sums low; attention of the prompt on the matrix units too. The perplexity of a
  prompt read in chunks is within 0.1% of one token at a time (3.8823 against 3.8796 on 4,000 tokens).
- **Writing**: matrix-vector products sized to keep the GPU busy, a variant for short or narrow matrices (off by default: about 2% faster, but it moves the one-token perplexity
  from 3.8796 to 3.8872; `INKWELL_METAL_GEMVS=1` turns it on), and the
  independent kernels of a token (the eight projections of the attention, the normalizations of q, k and v, the two
  convolutions) allowed to run side by side.
- **Checkpoints and disk cache** work as with CUDA; the memory of the context (KV cache) is kept at 16 bits only:
  `--kv q8`, `q4` and `mix` become `f16` on a Mac, with a message.
- **Tried and left out** (measured slower on the M1 Pro): weights rounded to 16 bits inside the prompt matrix
  products (−4%), tiles of 64 rows instead of 32 (−33%), sending each layer to the GPU as soon as it is encoded
  (−2.3%), the depth mix in one pass (slower and less precise).
- **Mac-only commands**: `metal-test`, `metal-gen`, `metal-prefill`, `metal-ppl`.

### Fixes (all systems)
- **Streamed answers arrive as they are written.** The HTTP library kept 8 KB of a stream before sending anything,
  so a short stream reached the client only at its end: an Anthropic stream with hidden reasoning sent nothing for
  the whole reasoning (30 s in a test on the Mac). Every event of an SSE or NDJSON stream is now sent the moment it
  is produced (a test in `src/server.rs` checks it).
- `gen` and `chat` accept `--effort` as a name (`low`, `medium`...) as `serve` does; `gen` says so when the reasoning
  used all the `--n` tokens and no answer was written.
- `/v1/models` announced a context of 204,800 tokens even when the fast mode cannot load; it now announces the
  context of the modes that can.
- `.cargo/config.toml` sets `target-cpu=znver2` only for x86-64 builds (on a Mac the build failed).

### Release
- A macOS binary (`aarch64-apple-darwin`) is published with the Windows and Linux ones. It is not signed by Apple:
  `xattr -d com.apple.quarantine inkwell` after unpacking.

## v0.7.0 (2026-12-10)

Precise mode reads prompts about 1.5 times as fast: the experts that do not fit in VRAM are now chosen one by one,
least used first, and while a prompt is read they are copied to VRAM once per layer instead of being read over PCIe
many times ([#38](https://github.com/fullo/inkwell/pull/38), [#40](https://github.com/fullo/inkwell/pull/40)).
Measured on 2026-12-09/10 with the same tests as v0.6 ([docs/measurements/2026-12-09_v0.7-release/suite](docs/measurements/2026-12-09_v0.7-release/suite/results.md)); official NVFP4 weights,
8-bit memory, prompt / generation in tokens/s:

| test | Inkwell 0.6 | Inkwell 0.7 |
|---|---|---|
| 32K tokens of source code | 811 / 44.8 | 1,269 / 45.1 |
| 128K tokens of source code | 485 / 28.0 | 725 / 28.3 |
| *I promessi sposi*, 99,206 tokens, one request | 0.7 without the copy: 420 / 33.6 | 771 / 33.4 |

The weights are the same bytes in another place, so quality does not change: with `INKWELL_NO_SPLITK=1` the ppl
output is identical to v0.6 digit for digit. The fast and ultra-fast modes keep every weight in VRAM up to 128K tokens
and are within 2% of v0.6; the fast mode with 8-bit memory at 256K, where some experts go to RAM, reads prompts at 777
tokens/s against 409.

### Precise mode (and any mode with experts in RAM)
- **Experts in RAM one by one.** Every expert kernel finds an expert through `expert_w(W, ms, e)`; with `ms < 0`, `W`
  is a table with one address per expert, in VRAM or in pinned host memory.
- **Which experts.** A profile built into the program (`profiles/inkling-2-mini-experts.json`) counts how often each
  expert was picked in generation in 48 requests of 8 kinds. The cost of an expert per byte is its picks per
  generated token plus `INKWELL_EXPERT_PREFILL_WEIGHT` (default 4) × visits of its layer ÷ prompt chunk: a prompt chunk
  uses almost every expert, and layers 6-17 are visited three times. `INKWELL_EXPERT_PROFILE=<file>` loads another
  profile, `=off` gives the v0.6 placement (whole expert tensors). `tools/expert_profile.py` builds a profile from
  console snapshots. 36 of the 48 requests are public
  (`docs/measurements/2026-12-08_v0.6-v07pre/F-tasks/prompts.jsonl`); the 12 of the course and data-table tasks
  are not published, so a profile rebuilt by others can only use those 36.
- **Block copy while reading a prompt.** For chunks of 64 tokens or more, the experts in RAM of each layer visit are
  copied by DMA (`cuMemcpyHtoDAsync`, second stream) into one of two VRAM buffers while the previous visit computes;
  generation still reads RAM directly. Buffers of `INKWELL_STAGE_MB` (default 128) each; `INKWELL_NO_STAGE_EXPERTS=1`
  turns the copy off. The idea comes from llama.cpp's `offload_op`. Measured bandwidth: 13.0 GB/s read by a kernel,
  14.1 GB/s copied ([measurement I](docs/measurements/2026-12-09_v0.7-stage-experts/results.md)).
- **Control:** with the profile reversed (the most used experts in RAM) generation drops to 23.7 tokens/s.

### Server
- **Tool calls that cannot be read** are returned to the client as an error with the start and end of the raw text,
  never as empty arguments `{}`; three malformed shapes Inkling-2-Mini produces are repaired
  ([#37](https://github.com/fullo/inkwell/pull/37)).
- **`--ctx auto`** (also `--ctx-precise auto`, `--ctx-ultra-fast auto`): the largest context that keeps every weight
  in VRAM, sized at startup from the free VRAM with the same formula the engine allocates by (`src/vram.rs`). The
  defaults do not change. Measured on the 16 GB card
  ([docs/measurements/2026-12-09_ctx-auto](docs/measurements/2026-12-09_ctx-auto/results.md)): 156,672 tokens for the
  fast mode with the KV at 8 bits, 262,144 with the mixed KV and for the ultra-fast mode, 65,536 for the precise mode
  (where no context keeps every weight in VRAM). `auto` reads the prompt in chunks of 512 tokens: at 98,304 tokens
  and 8 bits that is 1,231 tokens/s against 1,451 with chunks of 1,024; generation is the same.
- **`/v1/inkwell/profile`** gains `vram` (free VRAM at startup and, per mode, the context, whether every weight
  stays in VRAM, and the largest context that does for each prompt chunk) and `engine` (what the loaded engine
  really got: context, prompt chunk, GiB of experts in RAM).

### Console and telemetry
- The routing map marks the experts in RAM one by one.
- `host_weight_bytes` counts the experts split out to RAM; the PCIe bytes per token are no longer 50% too high when
  only `ffn_gate_up_exps` of a layer is in RAM.

### Measurements and documentation
- Every measurement quoted in the README was repeated with 0.7 ([docs/measurements/2026-12-09_v0.7-release/suite](docs/measurements/2026-12-09_v0.7-release/suite/results.md)) and against two
  public llama.cpp builds, the official v1.1.1 and Unsloth's b13075 ([docs/measurements/2026-12-09_v0.7-release/llamacpp](docs/measurements/2026-12-09_v0.7-release/llamacpp/results.md)).
- Model files, their SHA-256 and Hugging Face revisions are in [docs/measurements/2026-12-09_v0.7-release/models.md](docs/measurements/2026-12-09_v0.7-release/models.md). Unsloth replaced
  `Inkling-2-Mini-UD-IQ3_XXS.gguf` on 2026-11-23 with a file that has the same weights in a new layout; Inkwell loads
  both, llama.cpp v1.1.1 only the new one.
- Private texts were replaced by a public one (*I promessi sposi*, Project Gutenberg 45334) in the measurements the
  README quotes. How to repeat every measurement: [docs/benchmark.md](docs/benchmark.md#reproducing).

### Limits
- Needle in a haystack, fast mode: 19 of 21 (v0.6: 21 of 21). Both misses are at 32K and stopped at the 600-token limit
  while reasoning; repeated 5 times each, 28 of 30 with 0.7 and 29 of 30 with 0.6.
- Resuming a 128K-token conversation after a restart takes 9.2 s from server start to answer (v0.6: 7.9 s), mostly in
  the server start; the cause was not measured.
- With more weights in RAM the choice by frequency helps less: with 3.2 GiB forced into RAM and no copy, prompt
  reading is 8% slower than v0.6 (482 against 522).

### Tried and dropped
- A profile per task: one profile built on at least 16 mixed requests is almost as good (1.01% against 0.55% of the
  picks on experts in RAM, measurement F).
- A hybrid file with 10 layers at 3 bits, all in VRAM: 1,447 / 66.8 tokens/s but ΔNLL +0.0039 with 8-bit memory, over
  the +0.0035 limit set before measuring (measurement G).

## v0.6.0 (2026-12-05)

Faster than llama.cpp at the same number of bits, in prompt reading as well as generation
([#18](https://github.com/fullo/inkwell/pull/18)). Measured on 2026-12-05 against llama-server b12858, same file
(UD-IQ3_XXS), same card, nothing else on the GPU. Prompt / generation in tokens/s:

| memory | context | Inkwell 0.5 | Inkwell 0.6 | llama.cpp |
|---|---|---|---|---|
| 8 bits | 32K | 1,097 / 60.4 | 1,861 / 68.5 | 1,389 / 57.6 |
| 8 bits | 128K | 907 / 45.2 | 1,321 / 52.7 | 1,068 / 42.6 |
| 4 bits | 32K | 1,094 / 63.0 | 1,869 / 71.5 | 1,428 / 58.4 |
| 4 bits | 128K | 941 / 52.1 | 1,461 / 60.3 | 1,075 / 43.0 |

The Inkwell 0.5 column was measured on 2026-12-04.

### Prompt reading
- **Chunks of up to 2,048 tokens**, chosen at startup from the free VRAM (`INKWELL_PT` forces a size).
- **Expert GEMM `gemmq2`**:
  - 64 weight rows × 64 tokens per block, each thread decodes a whole 32-value group;
  - capped at 4 blocks per SM;
  - IQ2_S experts on 128-token tiles.

  The tile shape follows [InklingEngine](https://github.com/ManyGlue0/InklingEngine) (MIT).
- **Dense q8_0 projections** on `gemmq2`, bit-identical to the previous kernel.
- **Short convolution parallel over time** (`conv_b2`): 142 → 20 ms per 2,048-token chunk.
- **Small f32 matrices** (loop controller, router) on a 64×64-tile kernel (`gemm_f32b`): 92 → 43 ms per chunk.

### Generation
- **Attention on 8- and 4-bit memory with integer dot products** (`attn_split_dq`, dp4a):
  - Q is quantized to int8 per 16 dimensions, the keys are used as stored;
  - registers are capped so twice as many warps run.
- **Loop controller:**
  - one block per output row (`ctl_down2`);
  - the router also quantizes the experts' input;
  - the depth mix also runs the attention's short convolution, and runs on 9 blocks with a grid barrier (`mix3`).
- **Window layers:** 16 key splits.
- **Experts:** 4 rows per block.
- **`inkwell dbench <model> <kv> <ctx>`:** decode timing robust to a desktop in use (fastest of 24 blocks of 32
  tokens).

### Quality
- ppl ΔNLL against UD-Q8_K_XL with 8-bit / mixed / 4-bit memory: +0.0058 / +0.0056 / +0.0056. Repeated runs move
  between +0.0057 and +0.0067.
- Needle in a haystack at 128K: 3 of 3.
- GPU against the CPU reference: the same as v0.5.

### Tried and dropped
- One kernel for the whole MoE step (15.1 against 14.7 ms per token).
- Tensor-core attention for generation with f16 staging (+0.3% on window layers, 2× slower on 4-bit global layers).
- L2 prefetch of the weights before the PDL wait.

Why each one failed is in [the history](docs/history.md#7-v06-every-part-of-the-token-and-what-did-not-work).

### Targets
| target | result |
|---|---|
| prompt at 32K ≥ 1,800 tokens/s | met |
| generation at 32K ≥ 75 tokens/s | missed: 71.5 |
| generation at 128K with 8-bit memory ≥ 55 tokens/s | missed: 52.7 (60.3 with 4-bit memory) |

### Thinking loops
Inkling-2-Mini sometimes gets stuck repeating the same reasoning, especially while debugging code; its model card
says so and recommends a limit on the output. Before, a loop could run until the context was full.
- **Loop guard** (`src/loopguard.rs`): while the model writes, Inkwell counts every run of 30 consecutive tokens.
  When one run has come back 20 times in the thinking, or 40 times in the answer, the generation stops. It is like a teacher who hears a student read the same
  line for the twentieth time and closes the book. The rule is the one of the study "Wait, Wait, Wait... Why Do
  Reasoning Models Loop?" (arXiv 2512.12895), applied during generation instead of afterwards. The answer needs twice
  the repeats, because a table or a list may repeat on purpose; tool calls are not watched. In a test on the PC the
  model did not loop in its thinking, but it did in the answer: asked for a sentence 100 times, it wrote it 127 times
  until `max_tokens`.
  - `--loop-guard NGRAM:REPEATS` (default `30:20`, `off` disables it); per request `inkwell_loop_guard`
    (`"30:20"`, `"off"`, `false` or `{"ngram": 30, "repeats": 20}`).
  - The client sees a normal stop for length (`finish_reason: "length"`, `stop_reason: "max_tokens"`,
    `done_reason: "length"`); `usage.inkwell_stop_reason` (`inkwell_stop_reason` in Ollama) says `"loop"`.
- **Answer length**: a request without `max_tokens` stops at `--max-tokens` (default 32768), no longer at the end of
  the context.

## v0.5.0 (2026-12-04)

Faster attention and prompt reading, found with a kernel profiler (Nsight Compute), and reproducible benchmarks.
No new approximations: the same input values, fp32 accumulation, the same online softmax.

### Engine
- **Prompt attention** (`attn_tc_b`, [#12](https://github.com/fullo/inkwell/pull/12),
  [#13](https://github.com/fullo/inkwell/pull/13)):
  - the compressed K/V cache is read with vector loads, not byte by byte;
  - fragments go to the tensor cores through `ldmatrix`, which removes the shared-memory bank conflicts (14.7-way);
  - two blocks per SM, with no register spills;
  - 64 queries per block;
  - the full-attention layers split the keys into up to 9 slices, merged by `attn_tc_merge`.

  One full layer at about 130K keys: 90 → 28 ms.
- **Generation attention** (`attn_split`, [#12](https://github.com/fullo/inkwell/pull/12)):
  - eight lanes share a key and read it with one contiguous load;
  - the compressed memory is dequantized straight into fp32 registers;
  - the keys are split by the current length, not by the allocated context: 576 blocks, whole waves on 36 SMs.

  One full layer at 131K keys: 1.49 → 0.62 ms with 4-bit memory, 1.67 → 0.94 ms with 8-bit.
- **Prompt matrix multiplications** (`gemmq`, [#13](https://github.com/fullo/inkwell/pull/13)):
  - the weight loads are issued two steps ahead;
  - the int8 expansion is packed: sign masks, an NVFP4 table in registers, 16-bit loads.

  The NVFP4 and Q8_0 kernels are 2.2 times faster.
- `INKWELL_ATTN_SPLITS` caps the key splits, for checks. The dev commands `pprof` and `profile` can jump to a position
  without reading a prompt (`INKWELL_FAKE_CTX`), for timing only.

Speed on UD-IQ3_XXS, RTX 5060 Ti 16 GB, 4-bit memory, v0.4.1 → v0.5.0, prompt / generation in tokens/s:

| context | v0.4.1 | v0.5.0 |
|---|---|---|
| 32K | 906 / 56.1 | 1,094 / 63.0 |
| 128K | 639 / 38.6 | 941 / 52.1 |
| 256K | 462 / 27.1 | 789 / 42.7 |

Quality is unchanged within the run-to-run noise (ppl against UD-Q8_K_XL, needle in a haystack 21/21, GPU against
the CPU reference). The engine is not bit-deterministic: the same build moves by about ±0.0005 ΔNLL between runs.

### Benchmarks
- `bench/bench.sh` and `bench/bench.ps1` ([#14](https://github.com/fullo/inkwell/pull/14)):
  - a fixed corpus (llama.cpp v1.1.0, checked by commit);
  - each speed measured several times, with the median and the range;
  - a command that rebuilds the ppl reference from UD-Q8_K_XL;
  - a noise band from repeated ppl runs;
  - the GPU, driver, clocks and commit recorded with every result.
- docs: [the history of the strategies](docs/history.md) ([in Italian](docs/storia.md)), written to be studied, with
  diagrams, everyday comparisons, questions with answers, an exercise and a glossary; charts from `tools/plot_history.py`.
- docs: a bit-for-bit comparison with llama.cpp on 2026-12-04 (speed, needle in a haystack, resume after a restart,
  largest context), with llama.cpp's speeds taken from llama-server.

### Not comparable with earlier numbers
The corpus now names each file relative to the corpus folder with `/` ([#14](https://github.com/fullo/inkwell/pull/14)),
so the text is the same on every machine. Quality numbers (ppl, same top-1 token, ΔNLL) measured before v0.5.0, on
the Unsloth copy of llama.cpp with absolute paths in the text, are **not comparable** with the ones measured from now
on. Speeds are not affected.
