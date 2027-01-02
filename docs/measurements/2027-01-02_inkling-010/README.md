# Inkling unchanged from 0.9.0 to 0.10.0

**Measured on 2027-01-02 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8), one process at a time, about 2.0 GB of
VRAM held by the desktop before each run (`runs/*.gpu0`). Harness `run.sh`, raw output in `runs/`.

## Question

Release 0.10.0 adds the Qwen4-35B-A3B and Mistral 5 Nano engines. It is not meant to change the Inkling-2-Mini
engine, so its numerical output on Inkling should be byte for byte that of 0.9.0.

## Setup

| | binary | sha256 of `inkwell.exe` |
|---|---|---|
| 0.9.0 | release asset `inkwell-v0.9.0-x86_64-pc-windows-msvc.zip` (zip sha256 `eabe05e1…3148`, as in its `SHA256SUMS.txt`) | `cfe2063e…506b02` |
| 0.10.0 | `cargo build --release` of main `3fdff8635b686fdc96ce5cacf6b1f2553dae470b` (tag v0.10.0), local build | `cf480433…3610da` |

`cargo test --release` on that commit: 129 passed, 0 failed, 1 ignored.

Model: fast mode, `Inkling-2-Mini-UD-IQ3_XXS.gguf` (sha256 `fd9cceda…311657`, revision main on Hugging Face).

Three runs per binary:

- `gpu-check` (decode path, the prompt one token at a time) and `pcheck` (prompt read in one batch, then decode),
  32 steps, `INKWELL_KV=q8`, the token list of `../2026-12-21_splitk/scripts/check_tokens.txt` and the limits of
  `docs/testing.md` (`--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`);
- `logprobs`: 373 prompt tokens, top 5, 32 generated tokens. It is the same command as `q4.sh inkling` in
  `../2026-12-28_qwen4-determinism`.

## Result

| output | 0.9.0 | 0.10.0 | verdict |
|---|---|---|---|
| `gpu-check` | `33485262…3c28` | `33485262…3c28` | identical, PASS (114 steps, max KL 0.10811 at step 51, mean 0.00741, agreement 113/114) |
| `pcheck` | `2e67ad4f…6e0` | `2e67ad4f…6e0` | identical, PASS (33 steps, max KL 0.01665 at step 25, mean 0.00472, agreement 31/33) |
| `logprobs` | `cdd03caf…3c28` | `cdd03caf…3c28` | identical |

Full hashes in `runs/sha256.txt`. The `logprobs` output also matches, byte for byte, the Inkling reference that the
Qwen4 work took on 2026-12-28 (`F:/Claude-Data/F--GitHub-Inference/qwen4b/base/inkling.out`, same sha256).

**Conclusion:** on these checks, 0.10.0 gives the same bytes as 0.9.0 for Inkling-2-Mini.

## Commands

```
bash run.sh <0.9.0 inkwell.exe> <0.10.0 inkwell.exe>
```
