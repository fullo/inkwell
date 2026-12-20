# Inkwell 0.8.0 and Strata on the same card, 2026-12-20

TELETRAN-1, RTX 5060 Ti 16 GB, driver 621.47, Windows 11. One engine ran at a time. Every desktop program that uses
the GPU was closed before the runs counted here; `raw/run.log` gives the VRAM in use before each run (715 to 1,043 MiB,
the Windows desktop alone). Every number below comes from the raw files named next to it. llama.cpp was not measured
again.

## 0. What ran

| | version | file |
|---|---|---|
| Inkwell | 0.8.0, the release binary (`inkwell-v0.8.0-x86_64-pc-windows-msvc.zip`, SHA-256 of the zip 5b342202…; `inkwell.exe` 4337ae6d…) | official NVFP4 precise GGUF (aab292a2…) and UD-Q4_K_XL (e6427665…, Unsloth main) |
| Strata | [github.com/Niko1221/Strata](https://github.com/Niko1221/Strata): terminal 0.1.85, server 0.2.35, engine `strata-inkling` 0.1.83 for CUDA 13 (`strata-inkling.exe` 1a8a00e1…); sources read at commit 1503ce9 (2026-12-19) | its packs `Inkling-2-Mini-SQv2-20.strata` (SQ-20, 429671f8…) and `Inkling-2-Mini-SQ-15.strata` (SQ-15, 2ea32eed…), and the same UD-Q4_K_XL GGUF |

The full hashes are in `models.sha256.txt` and `requests.sha256.txt`. Strata's server (`serve.server`, OpenAI API)
was started with a run config of our own (`configs/`), not with its launcher. The launcher passed
`--vram-experts-gb`, which turns Strata's fast mode off. Every config has the drafter off (`--draft off`) and the
disk conversation cache off (`conversation_cache_gb 0`), so that no request reuses an earlier prompt. The `cached`
column of every record is 0.

**The same bits.** Inkwell's 8-bit KV (`q8`) is compared with Strata's `fp8` and `k8v8`. Inkwell's 4-bit KV (`q4`, K
and V at 4 bits) is compared with Strata's `k8v4` (K at 8 bits, V at 4), which is the closest Strata has: Strata has no
4-bit K.

**Strata's modes on this card.** Strata's fast mode for the 5060 Ti 16 GB (COMPACT, every SQ-20 expert on the card)
asks for 15,534 MiB free. Windows leaves 15,158 MiB free with only the desktop open
(`raw/engine-sq20-compact-fp8-32k.log`, line `COMPACT check`). So Strata always runs COMPACT_HYBRID on this PC: the
same compact weights, all 3,072 experts still placed on the card, and 355 to 433 MiB left free. With
`--kv-offload off` the start then sizes the context down to 10,240 tokens. With `--kv-offload auto` part of the KV
goes to the PC's memory (at 32K: 12,544 tokens on the card, 21,248 in host memory). The rows "SQ-20" below use
`--kv-offload auto` unless they say otherwise.

## 1. Requests like real use (`raw/clean.jsonl`)

`scripts/client.py`: 7 requests, 2 runs each, temperature 0, `max_tokens` from the request (512, 67 for the tool
call, 128 for the long code), context 33,792 on Strata and 32,768 on Inkwell. Five are the public requests of the 0.7
measurements (`a-python-review`, `b-c-function`, `d-translation`, `e-table-reasoning`, `f-tools-multiturn`), plus
`public-c` and `code-32k` (29,990 tokens of llama.cpp v1.1.0 sources, `scripts/build_code.py`). Speeds are the
server's own timings, the median over the runs. "Short" is the 6 requests of 1,946 to 4,752 tokens. `scripts/table.py`
prints this table.

| engine, weights, KV | short: prompt (min-max) | short: generation | code-32k: prompt | code-32k: generation |
|---|---|---|---|---|
| Inkwell, official NVFP4, q8 | 1,368 (1,128-1,448) | 69.0 | 1,380 | 60.5 |
| Inkwell, official NVFP4, q4 | 1,425 (1,207-1,497) | 69.7 | 1,415 | 63.9 |
| Strata, SQ-20, fp8 | **2,092** (936-2,235) | 66.9 | **1,626** | 59.3 |
| Strata, SQ-20, k8v8 | 1,576 (1,439-1,711) | 66.7 | 871 | 58.2 |
| Strata, SQ-20, k8v4 | **2,037** (1,406-2,153) | 64.7 | **1,622** | 57.8 |
| Strata, SQ-20, fp8, `--kv-offload off` (10,240 tokens) | 1,912 (392-1,982) | 59.8 | does not fit | |
| Strata, SQ-20, fp8, old path (`--vram-experts-gb 10`) | 480 | 35.0 | 466 | 26.6 |
| Strata, SQ-15, fp8 (`STRATA_INK_SM120_COMPACT_HYBRID=1`) | 1,441 | 34.8 | 1,236 | 33.0 |
| Strata, SQ-15, k8v8 | 1,446 | 33.8 | 1,248 | 33.3 |
| Strata, SQ-15, k8v4 | 1,465 | 33.8 | 1,262 | 33.2 |
| Inkwell, UD-Q4_K_XL, q8 | 728 | 60.6 | 701 | 53.2 |
| Inkwell, UD-Q4_K_XL, q4 | 765 | 62.4 | 727 | 55.2 |
| Strata, UD-Q4_K_XL, fp8 | 518 | 40.4 | 448 | 16.2 |
| Strata, UD-Q4_K_XL, k8v4 | 517 | 40.5 | 489 | 19.6 |

- With the official weights Strata reads prompts 1.2 to 1.5 times faster (fp8 and k8v4). Inkwell generates 3 to 8%
  faster on the short requests and 2 to 11% on the 30K code.
- Strata's k8v8 reads the 30K code at about half the speed of its fp8 (871 against 1,626).
- With the same GGUF file Inkwell is faster in every column. Strata keeps 984 of the 3,072 experts in the PC's memory
  with that file (`raw/engine-q4kxl-fp8-32k.log`), Inkwell 660 (`raw/inkwell-clean-q4kxl-q8-32k.log`).
- SQ-15 is smaller, yet Strata kept 304 of its experts in host memory (`raw/engine-sq15-fp8-32k.log`) and generated at
  half the speed of SQ-20.
- Inkwell's precise mode kept 392 experts (1.64 GiB) in the PC's memory at 32K
  (`raw/inkwell-clean-nvfp4-q8-32k.log`); Strata SQ-20 kept none.

`raw/bench-clean-*.log` are Strata's own `--bench` runs (4,096 prompt tokens, 128 generated). They gave much lower
prompt speeds than the server (192 to 638 tokens/s) and are not used above.

The early runs with desktop programs open (`raw/req32k-*.jsonl`, `raw/req32k.jsonl`, `raw/smoke.jsonl`,
`raw/inkwell-nvfp4-*-h35.log`) are kept but not used: the VRAM those programs held made both engines page memory
(Strata printed `VRAM pressure`), and the first Strata run also reused its conversation cache.

## 2. Quality (`quality/`)

The same reference for both engines: UD-Q8_K_XL with 16-bit KV, 32,768 tokens of the llama.cpp v1.1.0 corpus, the
file `ref_q8xl_32k.bin` of the earlier measurements (for each position: the top token and the NLL of the next token).
Inkwell scores itself with `inkwell ppl --ref ... --save`. Strata's `--kld-eval` wants a reference of full logit rows,
so `scripts/make_ref.py` writes one (4,096 rows, every 8th position): it tokenizes the corpus as Inkwell's `eval::corpus`
does, and builds each row so that its top token and its NLL of the next token are those of `ref_q8xl_32k.bin` (largest
error 1.9e-6 nats, no top-token mismatch). Only Top-1 and ΔNLL are meaningful on such rows; the KLD that Strata prints
is not. The 3.3 GB reference is not committed: `make_ref.py` rebuilds it. Strata printed a reference PPL of 2.795 on
these rows; Inkwell's own NLLs on the same rows give 2.797 to 2.799, so the two engines read the same tokens. Inkwell's
rows are taken from its `--save` output (`quality/inkwell-nvfp4-*.bin`, the same 4,096 positions).

| engine, weights, KV | same top-1 token | ΔNLL (nats per token) |
|---|---|---|
| Inkwell, official NVFP4, q8 | **97.83%** | **+0.0013** |
| Inkwell, official NVFP4, q4 | **97.36%** | **+0.0006** |
| Inkwell, official NVFP4, f16 | 97.44% | +0.0009 |
| Strata, SQ-20, fp8 | 95.53% | +0.0051 |
| Strata, SQ-20, k8v4 | 94.04% | +0.0135 |
| Strata, SQ-20, fp16 | 95.80% | +0.0021 |
| Strata, SQ-15, fp8 | 96.07% | +0.0055 |
| Strata, SQ-15, k8v4 | 94.07% | +0.0197 |

On all 32,767 positions Inkwell gives 97.33% / +0.0014 (q8), 96.88% / +0.0020 (q4) and 97.27% / +0.0013 (f16)
(`quality/inkwell-nvfp4-*.log`). Three earlier runs of the same Inkwell measurement differed by up to 0.0008 in ΔNLL,
so differences below about 0.001 are noise. Strata ran with `--kv-offload auto` and a context of 33,792.

## 3. Long context (`raw/long.jsonl`)

Context 131,072, one run each: `public-long` (*I promessi sposi*, 99,206 tokens, 512 generated) and `code-128k`
(120,014 tokens of llama.cpp sources on Inkwell, 120,026 on Strata because of its chat template; 128 generated).

| engine, KV | promessi sposi: prompt / generation | code-128k: prompt / generation |
|---|---|---|
| Inkwell, q8 | **819 / 48.2** | **553 / 43.6** |
| Inkwell, q4 | **1,090 / 58.3** | **1,067 / 53.7** |
| Strata SQ-20, fp8 | 381 / 36.6 | 325 / 32.4 |
| Strata SQ-20, k8v4 | 375 / 38.3 | 321 / 34.8 |

At 128K Strata's KV grows into the experts' memory: by 98K tokens 508 experts had moved to the PC's memory
(`raw/engine-sq20-fp8-128k.log`, lines `[InkElastic]`). Inkwell's precise mode at 131,072 tokens keeps 770 experts
(3.21 GiB) in the PC's memory from the start (`raw/inkwell-long-nvfp4-q8-128k.log`).

## 4. Largest context (`raw/maxctx.jsonl`)

Each engine was started with a large context and asked one short request (`e-table-reasoning`, 2,115 tokens), to see
that it starts and what a large reservation costs on a short prompt. A long prompt was not run at these sizes.

| engine, KV, context | starts | short request: prompt / generation |
|---|---|---|
| Inkwell, q8, 131,072 | yes | 887 / 64.6 |
| Inkwell, q8, 262,144 | yes | 485 / 57.9 |
| Inkwell, q4, 131,072 | yes | 1,194 / 67.8 |
| Inkwell, q4, 262,144 | yes | 860 / 65.9 |
| Strata, fp8, 262,144 | yes | 1,440 / 68.4 |
| Strata, k8v4, 262,144 | yes | 1,509 / 70.8 |
| Strata, fp8, 393,216 | yes | 555 / 58.4 |
| Strata, k8v4, 393,216 | yes | 628 / 60.5 |

The same request at 32K (`raw/clean.jsonl`, median of 2 runs): Inkwell `q8` 1,243 / 69.4, `q4` 1,379 / 70.6, Strata
`fp8` 2,010 / 70.1. Inkwell's precise mode places its experts for the whole context at the start, so a large context
costs speed on every request (at 262,144 tokens, `q8`: -61% prompt speed). Strata at 262,144 tokens lost 28%. Strata's elastic pool starts the KV at 256 tokens and takes the experts' room only as the conversation grows,
up to 262,144 tokens (`STRATA_INK_ELASTIC_COMPACT_MAX_CTX`); above that the pool is off and the KV beyond the card
goes to host memory (`raw/engine-sq20-fp8-384k.log`). Inkwell's fast and ultra-fast modes and its longer contexts
(up to 393,216 tokens) were not measured here; their numbers are in `../2026-12-12_v0.7.4-release`.

## 5. What Strata does differently (sources at 1503ce9)

This is a reading of the code and of Strata's own documents (`docs/INKLING_SM120.md`, `docs/INKLING_KV.md`), not a
measurement, except where a number above is named.

1. **FP4 tensor cores for the experts.** `engine/src/inkling2/cuda/ink_moe_fp4_sm120.cu` multiplies the NVFP4
   experts with Blackwell's block-scaled FP4 instruction
   (`mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64...e2m1.e2m1.f32.ue4m3`), and quantizes the
   activations to FP4 too (16 values per FP8 scale, plus one FP32 scale per 64). Inkwell's prompt kernels decode the
   weights to int8 and use the int8 tensor cores (`mma ... .s8.s8`) with 8-bit activations. FP4 activations are a
   likely cause of Strata's lower agreement in section 2. How much of Strata's prompt speed comes from this path
   alone was not measured.
2. **Every expert on the card.** The compact trunk keeps attention and the output head in 8 bits (Q8_ROW) and the
   token-embedding table in mapped host memory (1.10 GiB on the card), and the KV in FP8. The MXFP8 experts of layers
   20-23 are converted to NVFP4, as Inkwell's precise file does.
3. **An elastic expert pool.** The KV is a range of virtual memory that grows with the conversation; when the card is
   full, 2 MiB pieces of the coldest experts move to the PC's memory, and they come back when the conversation ends.
4. **Other parts** of the fast set: one pass per layer over the whole prompt for the layers in host memory, a CUDA
   graph for the looped core, prompt-lookup drafting and the DFlash2 drafter. Strata turns the first three off when it
   falls back to COMPACT_HYBRID, which is the mode that ran here. The drafters were off.

What is the model and what is the engine: SQ-20 is the official NVFP4 checkpoint laid out again for Strata's kernels
(sequential FP4 pairs, 16-byte rows); SQ-15 is a smaller re-quantization. With the same GGUF file Strata is slower than
Inkwell (section 1), so Strata's prompt speed on SQ-20 comes from its engine path for that layout.

## 6. Files

- `scripts/`: `client.py` (the client), `table.py`, `show.py`, `build_code.py` (code requests), `make_ref.py`
  (quality reference), `sserve.ps1`/`sserve.sh` (Strata server), `iserve.sh` (Inkwell server), `sbench.sh`,
  `stop.sh`, and the run scripts `run_c.sh` to `run_f.sh` (`run_d.sh` is the round of sections 1 and 2, `run_e.sh` of
  section 3, `run_f.sh` of section 4).
- `configs/`: Strata's run configs.
- `requests/`: the requests, with `requests.sha256.txt`.
- `raw/`: client records (`*.jsonl`, the answers in `*.jsonl.answers`), engine and server logs (converted from UTF-16
  to UTF-8), `run.log`.
- `quality/`: `ids32k.txt` (the corpus tokens), Strata's `--kld-eval` logs, Inkwell's `ppl` logs and `--save` files.
