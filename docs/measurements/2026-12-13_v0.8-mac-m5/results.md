# v0.8 on the Mac: ICB, attention on the matrix units, per-kernel profile, console, 2026-12-13

MacBook Pro, Apple M5 Pro (20-core GPU, 24 GB, Metal working set 17.76 GiB), macOS 27.2.1 (26B131). `main` at
00cec59 ([env.json](env.json)), built with `cargo build --release`. Fast `UD-IQ3_XXS` and ultra-fast `UD-IQ2_XXS`
models. Every command ran in the foreground, one at a time, under `caffeinate -i`; the load before each one is in
[load.log](load.log). Claude, Firefox and WhatsApp stayed open (the user's apps). The scripts are in this folder:
[icb.sh](icb.sh), [attn_t.sh](attn_t.sh), [profile.sh](profile.sh), [console.py](console.py).

Points 2 and 3 ran on the `main` build ([inkwell-main.sha256](inkwell-main.sha256)); points 4 and 5 on the build of
this change, with the attention on the matrix units on by default ([inkwell-branch.sha256](inkwell-branch.sha256)).

## 1. metal-test

`inkwell metal-test` without a model and with `--model models/Inkling-2-Mini-UD-IQ3_XXS.gguf`: all checks passed
([metal-test](metal-test)), check 9 (attention on the matrix units) within 2.31e-7 of the largest value. Again with
the build of this change: passed.

## 2. One token recorded once and replayed (`INKWELL_METAL_ICB=1`, #66): stays off

Writing 128 tokens after a prompt of 22 (`metal-gen`), tokens/s, A/B alternated (off/on, on/off, off/on):

| | off | on | median |
|---|---|---|---|
| IQ3 | 51.95 / 52.25 / 51.76 | 51.11 / 51.03 / 49.45 | −1.8% |
| IQ2 | 56.00 / 56.36 / 55.23 | 53.77 / 55.09 / 55.05 | −1.7% |

The NLL of every position of 2,000 tokens of `docs/storia.md`, read one token at a time (`metal-ppl`,
`INKWELL_METAL_PPL_DUMP`), is the same bits with and without, and so is the top token, for both models
([icb](icb), `nll-*.tsv`): perplexity 4.4929 (IQ3) and 4.6690 (IQ2) in both. The one-token reading also took longer
with the recording: 44.6 against 43.3 s (IQ3), 41.3 against 40.5 s (IQ2). The recording is made once (1,745
kernels) and then replayed. On this Mac, encoding the kernels of every token again is not slower than replaying
them, so the switch stays off.

## 3. Prompt attention on the matrix units (`INKWELL_METAL_ATTN_T`, #65): on by default

Tokens/s of the chunked reading, A/B alternated (off/on, on/off, off/on):

| | off | on | medians |
|---|---|---|---|
| IQ3, 2,000 tokens | 509.9 / 535.8 / 548.5 | 540.2 / 549.7 / 567.4 | +2.6% |
| IQ2, 2,000 tokens | 546.9 / 556.6 / 535.6 | 534.7 / 577.2 / 564.6 | +3.2% |
| IQ3, 32,000 tokens (`INKWELL_METAL_CHUNKED_ONLY=1`) | 348.7 / 363.2 / 359.9 | 402.1 / 398.4 / 400.3 | **+11.2%** |

Quality against the reading one token at a time ([attn_t](attn_t)):

| | off | on |
|---|---|---|
| IQ3, 2,000 tokens: KL, 16 greedy tokens | 8.81e-5, 16 of 16 | 1.77e-4, 16 of 16 |
| IQ2, same | 3.93e-5, 16 of 16 | 1.58e-5, 16 of 16 |
| IQ3, perplexity of 4,000 tokens of `docs/storia.md` in chunks (one token at a time: 3.7459) | 3.7430 (98.00%, 4.01e-2) | 3.7495 (97.82%, 4.33e-2) |
| IQ3, perplexity of 32,000 tokens of `docs/storia.md` + `docs/history.md`, chunks only | 3.4399 | 3.4403 |
| IQ3, 32,000 tokens: 16 greedy tokens after the prompt | same tokens in all six runs | |

In brackets: share of positions whose top token is the same as one token at a time, mean |ΔNLL|. The differences
are of the size already seen between the two paths in
[2026-12-12_metal-tensor-gemm](../2026-12-12_metal-tensor-gemm/results.md) (chunked minus one token: −0.0025 to +0.0081;
here −0.0029 off, +0.0036 on; top token 97.5-98.8%), and at 32,000 tokens the perplexity moves by 0.0004. So it is
on by default on M5 and later; `INKWELL_METAL_ATTN_T=0` runs `attn_mma_b` as before. Checked after the change: the
default build gives KL 1.77e-4 at 2,000 tokens (IQ3), as `INKWELL_METAL_ATTN_T=1` did
([attn_t/prefill2k-IQ3-newdefault.log](attn_t/prefill2k-IQ3-newdefault.log)).

## 4. Per-kernel profile against the real time (#61)

`INKWELL_METAL_PROFILE=1` with `metal-gen` (32 tokens after the 128 timed) and `metal-prefill` in chunks only
([profile](profile)). Each kernel has its own encoder, timed by the GPU.

| | real time without profile | sum of the kernels | wall time with profile |
|---|---|---|---|
| IQ3, one token of writing | 19.2 ms (median, 52.07 tok/s) | 23.72 ms (1,745 kernels) | 36.14 ms |
| IQ2, same | 17.7 ms (56.35 tok/s) | 22.20 ms | 34.45 ms |
| IQ3, prompt of 2,000 tokens | 3.71 s | 3.52 s (95%) | 3.54 s |
| IQ2, same | 3.60 s | 3.45 s (96%) | 3.47 s |
| IQ3, prompt of 32,000 tokens | 79.82 s | 78.17 s (98%) | 78.36 s |
| IQ2, same | 77.00 s | 76.96 s (100%) | 77.16 s |

For a prompt the sum of the kernels is the real time within 2-5%. For one token of writing it is 23-25% more than
the real time: 1,745 short kernels, each in an encoder of its own, lose the overlap they have in one encoder. The
shares between kernels are the useful part there, not the milliseconds.

Heaviest kernels, IQ3:

| writing one token | ms | prompt of 2,000 tokens | s | prompt of 32,000 tokens | s |
|---|---|---|---|---|---|
| gemv_nvfp4 2304x1152 x8 (experts) | 2.89 (12.2%) | gemmt_iq3_xxs experts | 0.69 (19.6%) | gemmt_attn_b global | 21.37 (27.3%) |
| gemv_iq3_xxs 2304x2304 x8 (experts) | 2.57 (10.8%) | gemmt_nvfp4 experts | 0.56 (16.0%) | gemmt_iq3_xxs experts | 10.99 (14.1%) |
| gemv_q8_0 3072x2304 (dense) | 2.32 (9.8%) | gemmt_attn_b window | 0.49 (13.9%) | gemmt_attn_b window | 10.16 (13.0%) |
| mix (KV) | 1.60 (6.7%) | gemmt_iq2_s experts | 0.47 (13.4%) | gemmt_nvfp4 experts | 8.95 (11.4%) |
| gemv_iq2_s 2304x2304 x8 (experts) | 1.51 (6.4%) | gemmt_q8_0 dense 3072x2304 | 0.24 (6.9%) | gemmt_iq2_s experts | 7.52 (9.6%) |
| gemv_q5_k 201024x2304 (output head) | 1.44 (6.1%) | conv_b | 0.17 (4.9%) | gemmt_q8_0 dense 3072x2304 | 3.92 (5.0%) |

At 32,000 tokens the attention of the 8 global visits is again the largest item, even on the matrix units.

## 5. Console on the Mac (#60)

`inkwell serve --host 127.0.0.1 --port 8096 --mode fast --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf
--kv-cache-gb 0 --ctx 32768`, with `--kv mix`, `--kv q8` and no `--kv` ([console](console), `check-*.json`). The page
`/console` is served (31,615 bytes); the script polls `/v1/inkwell/telemetry` every second as the page does.

| | `--kv mix` | `--kv q8` | no `--kv` |
|---|---|---|---|
| expert map, prompt (1,342 tokens × 48 visits × 8) | 515,328 | 515,328 | 515,328 |
| expert map, writing (64 × 48 × 8) | 24,576 | 24,576 | 24,576 |
| token path: experts per token (48 visits × 8) and weights | 384, 384 | 384, 384 | 384, 384 |
| token by token: alternatives per token | 5 | 5 | 5 |
| KV label | `Mix(8192)` | `Q8` | `Mix(8192)` |
| GPU panel | Apple M5 Pro, working set 19.07 GB, allocated 13.86 GB | same, 13.98 GB | same |

In the cumulative view the list of alternatives is empty: they are computed only token by token.

**Cost**, fast mode, `--kv mix --ctx 32768`, the first 4,000 characters of `docs/storia.md` (1,342 tokens), 256
tokens, median of 3 requests after one warm-up ([console/cost.jsonl](console/cost.jsonl)):

| | writing, tokens/s | median | prompt, tokens/s |
|---|---|---|---|
| console closed | 44.74 / 44.68 / 44.57 | 44.68 | 570 / 569 / 569 |
| open, cumulative | 44.46 / 44.47 / 44.44 | 44.46 (−0.5%) | 569 / 565 / 555 |
| open, token by token, no pause | 43.86 / 43.83 / 43.86 | 43.86 (−1.8%) | 549 / 533 / 532 |
| closed again | 44.65 / 44.63 / 44.64 | 44.64 | 565 / 551 / 535 |

## 6. Precise mode on the Mac (#63): not measured

`Inkling-2-Mini-official-NVFP4.gguf` was to be copied from windblade over the local network. On 2026-12-13
windblade.local resolved to 192.168.68.22 but answered neither ping nor SSH, SMB or the Inkwell port, and this Mac
has no SSH entry for it, so the file was not copied and nothing of the precise mode was measured.
