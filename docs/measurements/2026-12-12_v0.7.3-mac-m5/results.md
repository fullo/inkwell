# Inkwell v0.7.3 on macOS: M5 Pro, 24 GB

Measured on 2026-12-12 on a MacBook Pro with an Apple M5 Pro (20-core GPU, 24 GB of memory), macOS 27.2.1. The
code is that of commit `7eedcb7` with the version set to 0.7.3. Both models are used:
- fast `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11,663,310,784 bytes, sha256 `fd9cceda…ae311657`);
- ultra-fast `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,486,237,632 bytes, sha256 `2f953a44…fd907c544`).

Both files were downloaded from Hugging Face commit `8078d149`. Machine and model details are in
[env.json](env.json), the exact commands in [commands.sh](commands.sh).

Every command ran in the foreground under `caffeinate`, one at a time, with the Mac in normal use; the load before
each command is in [load.log](load.log). macOS lets Metal use 17.76 GiB of the 24 GB (`recommendedMaxWorkingSetSize`);
`iogpu.wired_limit_mb` was left at its default.

These are Inkwell's own numbers on this Mac, not a comparison with other engines or machines. The v0.7.2 lines were
measured on the same Mac the same morning, with the v0.7.2 binary (logs in [v0.7.2/](v0.7.2/)).

## Speed

| what | UD-IQ3_XXS (fast) | UD-IQ2_XXS (ultra-fast) | log |
|---|---|---|---|
| prompt reading, 2,000 tokens, in chunks (2,048) | **395.3 tokens/s** (5.06 s) | **398.8 tokens/s** (5.01 s) | metal-prefill-2000-*.log |
| same, v0.7.2 (chunks of 512) | 327.0 tokens/s | 329.6 tokens/s | v0.7.2/metal-prefill-2000-*.log |
| writing, 128 tokens after a 22-token prompt, median of three runs | **52.26 tokens/s** (52.22, 52.26, 52.30) | **56.43 tokens/s** (56.45, 56.43, 54.68) | metal-gen-128-*.log |
| same, v0.7.2 | 44.40 tokens/s (44.40, 44.38, 44.62) | 47.63 tokens/s (47.61, 47.63, 47.64) | v0.7.2/metal-gen-128-*.log |
| prompt read one token at a time, 2,000 tokens | 47.4 tokens/s | 50.7 tokens/s | metal-prefill-2000-*.log |

## Accuracy

| what | UD-IQ3_XXS | UD-IQ2_XXS | log |
|---|---|---|---|
| GPU against the CPU reference, one token at a time, 13 positions | same most likely token at **13 of 13**, logits within 0.0034, KL 0.00000 | **13 of 13**, within 0.0036 | gpu-check-*.log |
| prompt in chunks against one token at a time, 2,000 tokens | KL 1.26e-4, 16 of 16 greedy tokens identical | KL 5.46e-5, 16 of 16 | metal-prefill-2000-*.log |
| every kernel against the CPU (with check 8, the quantized KV: 0 values differ) | all checks passed | all checks passed | metal-test-*.log |

Perplexity of 4,000 tokens of `docs/storia.md` as it is at commit `7eedcb7` (the file changed later, with chapter
10 and the reading path near its start: with a later copy the values differ, with the v0.7.3 binary too), prompt read in chunks / one token at a time, by KV format
(`metal-ppl-4000-<model>-<kv>.log`, `mix2048` for `mix:2048`: a file name without `:`, which Windows refuses). With 4,000 tokens the default `mix` (8-bit ring of the latest 8,192 positions)
stores everything in 8 bits, like `q8`; `mix:2048` keeps only the latest 2,048 in 8 bits and the older ones in 4 bits.

| KV | UD-IQ3_XXS | UD-IQ2_XXS |
|---|---|---|
| f16 | 3.6823 / 3.6841 | 3.8833 / 3.8867 |
| q8 | 3.6875 / 3.6863 | 3.8927 / 3.8917 |
| q4 | 3.6757 / 3.6608 | 3.9016 / 3.9103 |
| mix:2048 | 3.6814 / 3.6817 | 3.8985 / 3.8826 |

## Context

`serve` start-up lines ([serve-start.log](serve-start.log); v0.7.2 in [v0.7.2/serve-start.log](v0.7.2/serve-start.log)):

| command | v0.7.3 | v0.7.2 |
|---|---|---|
| `serve` (fast mode) | 204,800 tokens, KV mix, engine 3.52 GiB | 204,800 tokens, KV f16, engine 6.78 GiB (17.64 of 17.76 GiB with the weights) |
| `serve --ctx auto` | **262,144** tokens (the most `auto` gives), KV mix, 4.01 GiB | 171,008 tokens, f16, 5.75 GiB |
| `serve --kv q8 --ctx auto` | **262,144** tokens, 5.88 GiB | 171,008 (`--kv q8` replaced by f16) |
| `serve --mode ultra_fast --ctx-ultra-fast auto` | 262,144 tokens, KV mix, 4.01 GiB | — |

Needle in a haystack (`inkwell niah`, UD-IQ3_XXS, the corpus is this repository's folder; a code hidden in the
prompt, the model asked for it):

| KV | 32,543 tokens, depths 0.1 / 0.5 / 0.9 | 261,918–261,919 tokens, depth 0.5 | log |
|---|---|---|---|
| q8 | **3 of 3** (prompt read in 114–116 s each) | **found** (prompt read in 2,703 s) | niah-32k-q8.log, niah-262k-q8.log |
| mix | **3 of 3** (114 s each) | **found** (2,694 s) | niah-32k-mix.log, niah-262k-mix.log |

Disk KV cache (`serve --ctx 32768`, a 12,375-token prompt saved, the server restarted, a longer prompt that starts
with it; [disk-cache/](disk-cache/)):

| KV | file | the longer prompt resumed from disk | same prompt without the cache | reply |
|---|---|---|---|---|
| q8 | 722,624,224 bytes | 12,375 tokens loaded in 0.09 s, request 2.03 s | 37.89 s | identical |
| mix | 763,854,544 bytes | 12,375 tokens loaded in 0.09 s, request 2.05 s | 37.96 s | identical |

## Notes

- Writing speed with each KV format, alternated three times (`metal-gen` 128 tokens): IQ3 f16 51.68 / 51.92 / 51.57,
  q8 51.69 / 51.74 / 51.63, mix 51.73 / 51.71 / 51.71 tokens/s; IQ2 f16 56.06 / 55.70 / 55.72, q8 55.68 / 55.60 / 55.52,
  mix 55.65 / 55.49 / 55.55. Prompt reading, 2,000 tokens: IQ3 f16 394.8 / 395.1 / 394.7, q8 393.9 / 394.4 / 393.7,
  mix 394.4 / 394.2 / 393.8; IQ2 f16 397.5 / 398.0 / 397.3, q8 397.2 / 396.9 / 397.1, mix 397.1 / 397.3 / 397.3. These
  runs were taken on the build of PR #49 (same kernels as `7eedcb7`), alternating f16, q8 and mix; logs in
  [kv-ab/](kv-ab/) (`gen-<model>-<kv>.txt`, `pre-<model>-<kv>-<run>.txt`).
- `gpu-check` with `INKWELL_KV=q8` (IQ3): 12 of 13 positions with the same most likely token as the CPU reference,
  which keeps the KV in f32; the other position is a near tie (p_top 0.14), KL at most 0.0024 ([gpu-check-IQ3-q8.log](gpu-check-IQ3-q8.log)).
- The perplexity one token at a time differs from the M1 Pro's (3.8796 there for IQ2, f16) with v0.7.2 too
  ([v0.7.2/metal-ppl-4000-IQ2.log](v0.7.2/metal-ppl-4000-IQ2.log)): the same kernels round differently on the two GPUs.
- `metal-test-*.log` keeps only the last lines of the output; it had no `WRONG` line. `cargo test --release`: 20
  passed ([cargo-test.log](cargo-test.log)).
- The engine changes of v0.7.3 behind these numbers are listed in the CHANGELOG.
