# Qwen4 on Metal, step 2: fewer waits per generated token

**Measured on 2026-12-28 on slipstream** (MacBook Pro M5 Pro, 24 GB). Before: `af663ed`. Raw output in `runs/`,
harness `../2026-12-28_qwen4-metal-prefill/q4.sh` (`speed`: "The capital of France is", greedy, 128 tokens).

## What changed

- **One recording per conversation.** The kernels of a token read their position and token from a small buffer
  (`par`: [pos, token]) instead of their arguments, and the QSA block selection runs on the GPU
  (`q4_qsa_score`, `q4_qsa_select`: no read-back of the scores to the CPU). So every token runs the same kernels
  with the same arguments: they are recorded once into an indirect command buffer and replayed
  (`INKWELL_Q4_NO_ICB=1`: launched one by one, as before).
- **Kernels side by side.** The engine's encoder is concurrent; a barrier separates a kernel from the previous ones
  unless they are independent. Now the independent products of a step go without a barrier between them: the PLE
  key, value and query norms; the delta net's qkvz and beta/alpha; the full attention's q, k, v and indexer q and k;
  the router with the shared expert's gate and its gate/up; the routed and the shared down projections.
  `INKWELL_Q4_SERIAL=1`: a barrier before every kernel, as before.
- **Gate, up and SwiGLU in one kernel** (`q4_gemv2_*`, for the routed experts and the shared expert): both matrices
  over the same input in threadgroup memory, the SwiGLU on the two results. Kernels per token (`kernels per token`
  in the runs): 1205 before, 1235 with the selection on the GPU, 1075 with the fused gate/up.
  `INKWELL_Q4_FFN_FUSED=0` turns it off.

## Speed (tok/s; alternated, Mac idle, after a warm-up)

| | run 1 | run 2 | run 3 | median |
|---|---|---|---|---|
| before (`af663ed`) | 58.0 | 58.3 | 58.2 | 58.2 |
| new, everything on (default) | 62.3 | 62.7 | 62.6 | **62.6** |
| new, `INKWELL_Q4_SERIAL=1 INKWELL_Q4_FFN_FUSED=0` | 57.2 | 58.2 | 58.2 | 58.2 |
| new, kernels side by side only (`INKWELL_Q4_FFN_FUSED=0`) | 61.6 | 61.8 | 61.4 | 61.6 |
| new, fused gate/up only (`INKWELL_Q4_SERIAL=1`) | 59.6 | 58.9 | 58.8 | 58.9 |
| new, no recording (`INKWELL_Q4_NO_ICB=1`) | 61.7 | 60.7 | 61.2 | 61.2 |

+7.6% in all: most of it from the kernels that no longer wait for one another (the GPU was idle at every barrier
between some 1200 small kernels per token); the recording adds 1.4 tok/s now, but alone, with a barrier before
every kernel, it gave nothing (`icb1-3`, an earlier build: 54.3, 57.8, 57.6 against 55.9, 57.7, 58.1 before). The
fused gate/up gives 0.7 tok/s alone, 1.0 with the rest.

All 22 generated texts are the same bytes (md5 `95b33eacb68fb4e5f0a37f81605bbd8c`): same kernels, same sums, only
the order of independent kernels changes.

## Quality

GPU vs CPU, 93 tokens (`kld`): mean KLD 0.000558, 93/93, max 1.3134, as before (`../2026-12-28_qwen4-metal-prefill/
runs/kld93_s3`). Inkling `logprobs`: byte for byte the baseline's (kernels.metal is unchanged).

## Not done

`q4_hc_down` (the CUDA kernel that ends the hyper-connection down product and starts the mix in the last
threadgroup) needs a grid-wide fence that Metal does not give inside one kernel; with the barriers gone the two
kernels cost little, so it stays two kernels.
