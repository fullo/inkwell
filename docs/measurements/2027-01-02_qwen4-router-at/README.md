# Qwen4: where the GPU and the CPU reference pick a different expert

**Measured on 2027-01-02 on TELETRAN-1** (RTX 5060 Ti 16 GB). Diagnostic branch `claude/project-thread-aukvv2-router`,
started from main `3fdff86` (v0.10.0), not meant to be merged. Harness `run.sh`, comparison `cmp.py`, raw output
in `runs/` (`*.err` holds the router lines, `*.cmp.txt` the comparison).

## Why

On the 93-token GPU-vs-CPU check (`INKWELL_Q4_CHECK=93`) UD-Q3_K_XL gives a mean KLD of 0.001291 and UD-IQ4_XS
0.000079 (`../2027-01-02_qwen4-ud35`). In both files the two engines agree to |dlogit| ≈ 0.001 up to one position
(39 for UD-Q3_K_XL, 69 for UD-IQ4_XS), jump there, and never come back to zero. The runs are repeatable byte for
byte, and the chunked and token-by-token GPU paths agree with each other. The question was whether, at that
position, the GPU routes a layer to a different expert from the CPU.

## What the branch adds

`INKWELL_Q4_ROUTER_AT=P` (with `INKWELL_NO_GRAPH=1` for the GPU): at position P, for every layer, both engines
print the router's 9 highest logits and the gap between the 8th (the last used expert) and the 9th
(`qwen4::router_at`, called from `Model::moe` on the CPU and from `Engine::moe` on the GPU after the router GEMV).
When the variable is unset, the code does what main does: the CPU function returns at once, and the GPU branch is
never entered.

## Result

| file, position | first layer with a different top-8 | 8th − 9th logit there (CPU / GPU) | swap (CPU → GPU) | largest CPU–GPU difference among the top-9 router logits, layers before it |
|---|---|---|---|---|
| UD-Q3_K_XL, 39 | 24 | 0.000013 / 0.000051 | expert 134 → 72 | 0.00027 |
| UD-IQ4_XS, 69 | 33 | 0.000002 / 0.000045 | expert 147 → 154 | 0.00014 |

At layer 24 the CPU puts expert 134 at −4.407644 and 72 at −4.407657; the GPU puts 72 at −4.407579 and 134 at
−4.407630. Among the top-9 logits of layers 0-24 the two engines differ by at most 0.00027, which is the usual float noise of a different
summation order. That is enough to swap two experts whose logits are 0.000013 apart. After the first swap, the
layers further down differ by more (UD-Q3_K_XL at position 39: top-8 differs in 8 of the 17 layers from 24 to 40),
and the effect persists in the recurrent and KV state, which is why the KLD does not return to zero after that
position.

Layer 24 is the first layer of UD-Q3_K_XL whose experts are IQ4_XS: layers 0-23 are IQ3_S. The swap happens
downstream of the IQ3_S layers, not in one of them. Before position 39 the GPU matches the CPU to
|dlogit| ≤ 0.0011, so the IQ3_S dequantization and products agree with the CPU reference, which is tested against
llama.cpp (`quant::tests::dequant_iq3_s_matches_llama_cpp`).

**Conclusion:** the higher mean KLD of UD-Q3_K_XL comes from one router near-tie (a gap of 1.3e-5) that float
noise flips at position 39, earlier in the sample than UD-IQ4_XS's flip at position 69. It is not a fault of the
IQ3_S kernels. A mean over 93 positions with one such flip says little; the 387-token check gives a larger
sample.

## Commands

```
bash run.sh <inkwell.exe> <UD-Q3_K_XL part 1> 39 runs/q3kxl_p39
bash run.sh <inkwell.exe> <UD-IQ4_XS part 1>  69 runs/iq4xs_p69
python cmp.py runs/q3kxl_p39.err
```
