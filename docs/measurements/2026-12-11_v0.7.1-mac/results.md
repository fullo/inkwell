# Inkwell v0.7.1 on macOS: M1 Pro, 16 GB

Measured on 2026-12-11 at commit `99161b5`, on a MacBook Pro with an Apple M1 Pro (14-core GPU, 16 GB of memory),
macOS 27.2.1, with the ultra-fast model `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,486,237,632 bytes, sha256
`2f953a44…fd907c544`, the same file Hugging Face serves today). Machine and model details are in
[env.json](env.json); the exact commands are in [commands.sh](commands.sh). Every command ran in the foreground
under `caffeinate -i`, one at a time; the Mac was in normal use (load average 3.9 at the start).

These are Inkwell's own numbers on this Mac, not a comparison with other engines or machines.

| what | result | log |
|---|---|---|
| prompt reading, 2,000 tokens, in chunks of 512 | **98.3 tokens/s** (20.34 s; one token at a time: 17.4 tokens/s, 115.03 s) | [metal-prefill-2000.log](metal-prefill-2000.log) |
| same prompt: chunks against one token at a time | KL 2.63e-5, same most likely token, 16 of 16 greedy tokens identical | [metal-prefill-2000.log](metal-prefill-2000.log) |
| writing, 128 tokens after a 22-token prompt | **18.64 tokens/s**, median of three runs (18.61, 18.64, 19.37; median time per token 51.1 ms) | [metal-gen-128.log](metal-gen-128.log) |
| context with `serve --ctx-ultra-fast auto` | **74,752 tokens** (KV cache in f16; 11.84 GiB of GPU memory free at start) | [serve-start.log](serve-start.log) |
| GPU against the CPU reference, one token at a time | same most likely token at **13 of 13** positions, logits within **0.0034**, KL 0.00000 | [gpu-check.log](gpu-check.log) |
| every kernel against the CPU | all checks passed | [metal-test.log](metal-test.log) |
| perplexity, 4,000 tokens of `docs/storia.md` | **3.8823** prompt read in chunks / **3.8872** one token at a time; mean \|dNLL\| 0.034, same top token at 3,930 of 3,999 positions (98.27%) | [metal-ppl-4000.log](metal-ppl-4000.log) |

Notes

- On a Mac the GPU shares the 16 GB with the system: macOS lets Metal use about 12.7 GB, so only the ultra-fast
  model fits.
- The time per token of the three writing runs has a few slow outliers (slowest 87.5 and 111.1 ms in the first two
  runs) from other work on the Mac; the median is not affected by them.
- `metal-test.log` keeps only the last lines of the output; it had no `WRONG` line.
