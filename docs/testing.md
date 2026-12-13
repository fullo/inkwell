# Testing Inkwell

Inkwell is tested on several levels. The first ones run in CI on every pull request (`.github/workflows/check.yml`,
Linux, Windows and macOS, no GPU); the numerical checks need a GPU and a model and are run by hand on TELETRAN-1
(CUDA) or on a Mac (Metal).

| level | what | where | how |
|---|---|---|---|
| unit | GGUF parser, disk KV file, dequantization of every block type, access rules of the server, placement of the experts in RAM, VRAM plan, loop guard, prompt rendering | CI | `cargo test --release` |
| reference | CPU dequantization against llama.cpp's `gguf-py` (14 block types, random blocks) | CI | `quant::tests`; data from `tools/gen_dequant_golden.py` |
| damaged input | every truncation and thousands of random changes of a GGUF header and of a KV file; hand-made broken files | CI | `gguf::tests`, `kvfile::tests` |
| fuzzing | coverage-guided fuzzing of the GGUF parser | CI (60 s) | `cd fuzz && cargo +nightly fuzz run gguf` |
| server | Host, Origin, key, body limits, idle and slow connections, on a real socket with the real accept loop and `handle()` | CI | `access::tests`, `server::access_flow` |
| numerical | the GPU against the CPU reference of `model.rs`, token by token (KL of the two distributions, top token) | by hand, GPU | `inkwell gpu-check MODEL TOKENS N`, `inkwell pcheck MODEL TOKENS N`; macOS: `inkwell metal-test --model F` |
| quality | perplexity, needle in a haystack, against a saved reference | by hand, GPU | `inkwell ppl`, `inkwell niah` (`bench/`) |
| speed | prompt reading and generation per release | by hand, GPU | `bench/bench.sh`, `bench/bench.ps1`; results in `docs/measurements/` |

## Rule for kernel changes
Every change to a GPU kernel, or to the host code that prepares its inputs, comes with a numerical correctness test,
not only a benchmark: the output of `gpu-check` / `pcheck` (CUDA) or `metal-test` (Metal) goes in the pull request
(see the template). A speed gain with a wrong result is a regression.

`gpu-check` and `pcheck` print the KL divergence and the top token of the GPU and of the CPU at every step; they do
not stop at a threshold yet. The thresholds will be written here from the first runs of the 0.8 measurements, so that
the checks can say pass or fail by themselves.

## Reference comparison with llama.cpp (once)
Decided by Francesco (13/12): the tokens and logits of Inkwell are compared once with llama.cpp, on the same model
file and prompt, to have the reference data; the comparison is not repeated afterwards. It needs the GPU and is done
with the 0.8 measurements; the data will go in `docs/measurements/`.

## Model files
`inkwell verify [FILE...]` computes the SHA-256 of the model files and compares it with the files Inkwell was
measured with (`docs/measurements/2026-12-09_v0.7-release/models.md`), then checks the GGUF header. It reads the whole
file.
