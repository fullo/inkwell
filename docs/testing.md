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
| agent work | the same five-step coding task (C firmware and a web page, up to a green CI) for Claude Code with the `inkwell` skill, Claude Code with Inkling as its model, and pi with Inkpen | by hand, GPU | `tests/regress-codegen/`; results in `tests/regress-codegen/results/` |
| agent rules (replay) | when Inkpen's checks on repeated reads would warn or block, replayed on recorded pi sessions, without a model | by hand, no GPU | `tests/regress-codegen/reread-sim/` |

## Agent work: the fixed coding task
`tests/regress-codegen` checks whether a new version of Inkwell, of Inkpen or of the way they are driven writes code
worse than before. The task, the starting commit and the five briefs are always the same (see its README); every run
records the steps done, the time, the requests, the tokens, the stops of the loop guard and the repaired tool calls in
a `metrics.json`. A run is one try, not a success rate: on 2026-12-21 the same pi + Inkpen setup failed once (3 of 5,
a cycle of rereads) and succeeded on the repeat (5 of 5)
([results](../tests/regress-codegen/results/2026-12-21.md)). Since 0.9.0 the pi setup takes the latest Inkpen `main`
unless `RG_INKPEN_REF` names another commit, and writes both versions into `metrics.json`.

## Rule for kernel changes
Every change to a GPU kernel, or to the host code that prepares its inputs, comes with a numerical correctness test,
not only a benchmark: the output of `gpu-check` / `pcheck` (CUDA) or `metal-test` (Metal) goes in the pull request
(see the template). A speed gain with a wrong result is a regression.

`gpu-check` and `pcheck` print, at every step, the KL divergence KL(CPU || GPU) of the two distributions, the
probability the CPU gives to its top token, and the top token of each. `gpu-check` feeds the prompt one token at a
time (decode path), `pcheck` reads it in one batch (prompt path) and then decodes; both then follow the CPU's top
token for N steps. With limits they end with a summary, `PASS` or `FAIL`, and exit 1 on `FAIL`:

```
inkwell gpu-check MODEL TOKENS 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6
inkwell pcheck    MODEL TOKENS 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6
```

| option | fails when | value | highest seen without a fault |
|---|---|---|---|
| `--max-kl` | the KL of any step is over it | 0.35 | 0.173 (`pcheck`, fast file, 8-bit KV, step 0) |
| `--max-mean-kl` | the mean KL over the steps is over it | 0.03 | 0.0116 (same run) |
| `--min-agree` | the share of steps with the same top token is under it | 0.85 | lowest 0.909 (`pcheck`, fast, mixed KV: 30 of 33) |
| `--confident` | the top tokens differ at a step where the CPU gives its own at least this probability | 0.6 | where it was printed (every `gpu-check`, the second series of `pcheck`), every difference was at a step where the CPU's top token had 0.44 or less |

Source of the values: 31 runs without a fault on 2026-12-13 (`docs/measurements/2026-12-13_v0.8-cuda`, `raw/check` and
`raw/check_limits`): the fast, ultra-fast and precise files, KV f16, q8 and mixed, both commands, the 82-token prompt
of `scripts/check_prompt.txt`, 32 steps. The KL limits are at least twice the worst run; the agreement limit allows
15% of different steps against 9.1% at worst. The same values hold for every file and KV type: the precise file is
closer to the CPU than the fast one in `gpu-check` (largest KL 0.042 against 0.118), but its `pcheck` step 0 went from
0.013 to 0.099 between two runs of the same command (up to 0.8.1 the prompt path was not bit-for-bit repeatable;
`gpu-check` gave the same digits every time), so a tighter limit for it would fail on noise. Since 0.8.2 the split-K
sums of prompt reading are added in a fixed order, and two runs of `pcheck` and of `gpu-check` give the same bytes
([data](measurements/2026-12-21_splitk/results.md)); the limits were not changed. With a kernel left out on purpose
(`INKWELL_SKIP=pos_add` in `pcheck`, `INKWELL_SKIP=rmsnorm` in `gpu-check`) every limit failed. The values come from
one prompt and should be revised if a different prompt or a longer run gives larger values without a fault. The CPU
reference keeps the KV cache in f32, so the KV type of the GPU is part of what is measured.

## Reference comparison with llama.cpp (once)
Decided by Francesco (13/12): the tokens and logits of Inkwell are compared once with llama.cpp, on the same model
file and prompt, to have the reference data; the comparison is not repeated afterwards. Done on 2026-12-13 with
llama.cpp b13171, the fast and the precise files, f16 KV in both, temperature 0, three ~500-token prompts (code,
Italian prose, English prose): `docs/measurements/2026-12-13_v0.8-cuda/results.md`, section "Comparison with
llama.cpp". `inkwell logprobs --model F --tokens a,b,c [--top 10] [--gen N]` prints the top-k log-probabilities per
position that the comparison uses.

## Model files
`inkwell verify [FILE...]` computes the SHA-256 of the model files and compares it with the files Inkwell was
measured with (`docs/measurements/2026-12-09_v0.7-release/models.md`), then checks the GGUF header. It reads the whole
file.
