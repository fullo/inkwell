# Inkwell v0.7.1 on macOS: M1 Pro, 16 GB

Measured on 2026-12-11 at commit `12c2ede`, on a MacBook Pro with an Apple M1 Pro (14-core GPU, 16 GB of memory),
macOS 27.2.1, with the ultra-fast model `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,486,237,632 bytes, sha256
`2f953a44…fd907c544`, the same file Hugging Face serves today). Machine and model details are in
[env.json](env.json); the exact commands are in [commands.sh](commands.sh). Every command ran in the foreground
under `caffeinate -i`, one at a time; the Mac was in normal use (load average 3.6 at the start). The perplexity run
was repeated later under heavier load (load average 59.8), which changes only its times, not its values.

These are Inkwell's own numbers on this Mac, not a comparison with other engines or machines.

| what | result | log |
|---|---|---|
| prompt reading, 2,000 tokens, in chunks of 512 | **99.2 tokens/s** (20.17 s; one token at a time: 17.1 tokens/s, 116.77 s) | [metal-prefill-2000.log](metal-prefill-2000.log) |
| same prompt: chunks against one token at a time | KL 4.19e-5, same most likely token, 16 of 16 greedy tokens identical | [metal-prefill-2000.log](metal-prefill-2000.log) |
| writing, 128 tokens after a 22-token prompt | **18.71 tokens/s**, median of three runs (18.65, 18.71, 18.73; median time per token 53.2 ms) | [metal-gen-128.log](metal-gen-128.log) |
| context with `serve --ctx-ultra-fast auto` | **74,752 tokens** (KV cache in f16; 11.84 GiB of GPU memory free at start) | [serve-start.log](serve-start.log) |
| GPU against the CPU reference, one token at a time | same most likely token at **13 of 13** positions, logits within **0.0032**, KL 0.00000 | [gpu-check.log](gpu-check.log) |
| every kernel against the CPU | all checks passed | [metal-test.log](metal-test.log) |
| perplexity, 4,000 tokens of `docs/storia.md` | **3.8823** prompt read in chunks / **3.8796** one token at a time; mean \|dNLL\| 0.030, same top token at 3,934 of 3,999 positions (98.37%) | [metal-ppl-4000.log](metal-ppl-4000.log) |

Notes

- On a Mac the GPU shares the 16 GB with the system: macOS lets Metal use about 12.7 GB, so only the ultra-fast
  model fits.
- The GEMV for short matrices (`gemvs`) is off by default in this version: it writes about 2% faster but moves the
  perplexity of the one-token path from 3.8796 to 3.8872. `INKWELL_METAL_GEMVS=1` turns it on.
- `metal-test.log` keeps only the last lines of the output; it had no `WRONG` line.
- `cargo test --release` on this Mac: 20 passed, 0 failed.
