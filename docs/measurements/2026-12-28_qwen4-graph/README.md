# Qwen4 on CUDA, step 2: one CUDA graph per generated token, QSA selection on the GPU

**Measured on 2026-12-28 on TELETRAN-1** (RTX 5060 Ti 16 GB, PCIe Gen4 x8). Before: step 1 (commit "experts placed
one by one by frequency", `docs/measurements/2026-12-28_qwen4-expert-lru`). Raw output in `runs/`, harness `q4.sh`.

## What changed

- The step no longer takes the position or the token as kernel arguments: they are in device memory (`Bufs::par`,
  `[pos, token]`, followed by the PLE rows of the token), filled with one copy from a pinned buffer before each
  step. So the whole step (about 1100 kernels) is captured once as a CUDA graph and launched as one;
  `INKWELL_NO_GRAPH=1` launches kernel by kernel as before.
- The raw indexer key goes through a small buffer and `q4_qk_post` stores it at its row; `q4_qsa_pool` runs every
  step and does nothing unless the token completes a block.
- QSA selection on the GPU (`q4_qsa_select`): instead of copying the block scores to the CPU, sorting and sending
  back the cell list (one synchronization per full-attention layer past 2052 tokens), one CTA finds the keep-th
  largest score bit by bit (scores are sums of relus, so their bits order as integers), takes the blocks above it and
  the lowest-indexed ones equal to it (the same tie rule as the reference's sort), and lists the cells with a scan.
  `q4_qsa_score` strides over the blocks with a fixed grid. `q4_attn` reads the cell count from device memory.
- `INKWELL_QSA_TOPK=N` lowers the QSA budget (CPU reference and GPU alike) to check the selection on a short text;
  `INKWELL_Q4_SELCHECK=1` with `INKWELL_NO_GRAPH=1` compares every GPU selection with the reference's sort of the
  same scores.

## Results

| | step 1 | step 2 |
|---|---|---|
| GPU vs CPU, 93 tokens (`kld`) | KLD 0.000079, 93/93, max 1.12 | the same digits |
| perplexity, 387 tokens (`ppl`) | 4.086 (NLL 1.4076) | 4.086 (NLL 1.4076) |
| NLL from 2052 of the 2300-token text, QSA choosing (`qsa`) | 0.8754 (ppl 2.400, base binary) | 0.8754 (ppl 2.400) |
| Inkling IQ3 `logprobs` | | byte for byte the baseline's |

QSA selection with a budget of 16 tokens (4 blocks) from position 19 on (`kldqsa`): the GPU selection is the same
as the reference's sort of the GPU scores at every position and layer (`selcheck`: no difference reported). Against
the CPU reference with the same budget the mean KLD is 0.001577 (92/93): with 4 blocks out of up to 23, a small
difference in the scores flips which block is kept; the baseline binary has no such budget to compare with, and
with the real budget (2048) the long-text NLL above is the same to four decimals.

Speed, "The capital of France is", greedy 128 tokens, alternated:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| `INKWELL_NO_GRAPH=1` | 41.8 | 45.2 | 45.1 tok/s |
| graph (default) | 65.0 | 64.6 | 64.1 tok/s |

The generated tokens are the same as in step 1. The 2300-token text is now read at 63.8 tok/s, still one token at
a time (step 3 is the prompt in chunks); before it took 107.6 s (21.4 tok/s).
