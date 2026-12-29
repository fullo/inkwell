# Mistral 5 Nano on CUDA: quantized KV and checkpoints (29/12/2026)

TELETRAN-1 (RTX 5060 Ti 16 GB, Ryzen 5 3600, 48 GB), `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, release build of
branch `claude/project-thread-tk9bba` (commit 6278176 for the KV and the checkpoints). One heavy process at a time, no
other compute process on the GPU.

## What changed

- `INKWELL_KV=f16|q8|q4|mix[:N]` now works for `mistral5-gpu` too (as for Qwen4, `KvMode` in `shared.rs`): the 8
  attention layers keep their single KV head (head_dim 256) either in f16 (as before), in an 8-bit ring of the last N
  positions with position tags (`q8`: every position), or in a 4-bit store of every position (groups of 32 with an f16
  scale), or both (`mix`, N 8192 by default). The indexer keys stay in f32. Default of `mistral5-gpu`: f16; default
  of `serve`: mix.
- In prompt chunks only the last token of the chunk that maps to a ring row writes it, and that token writes the tag
  (`n5_kv_store_b`).
- The f16 path is bit for bit what it was: the logits of the 371-token prompt still hash `919cd4d0…` (chunks of 512)
  and `f508b453…` (token by token).
- Checkpoints: `Engine::snapshot(kv)` / `restore(&Snap)` in `mistral5_gpu.rs`, in the `Snap` format of Qwen4 (header
  with the signature, tokens, recurrent state, KV rows). The state is the DeltaProduct state and conv history of the 32
  recurrent layers; the KV rows are the f16 rows (or the q4 rows and the ring with its tags) and the indexer keys up to
  the position.
- `INKWELL_N5_REF_KV=q8|q4` rounds K and V in the CPU reference (`mistral5-ref`) the way the GPU stores them
  (`qwen4::kv_sim`), so that the kernels can be checked apart from the rounding.
- `inkwell mistral5-snapcheck <gguf> <ids|@FILE> <split> [n_gen]`: generation straight vs restored in place (state
  only), from memory after other tokens, and from a file, plus a file with another signature, which must be refused.

## Quality: KLD against the CPU oracle

371-token prompt (`2026-12-28_nano-oracle/prompt-ids.txt`), 370 positions, `kld.py` of that folder; `oracle_final.bin`
is the CPU oracle in f32 (`2026-12-28_nano-oracle`). Full output: `runs/kld.txt`.

| KV | prompt in chunks of 512 | token by token | same top-1 (chunks / token) |
|---|---|---|---|
| f16 | 0.00004 | 0.00012 | 99.7% / 99.7% |
| q8 | 0.00050 | 0.00042 | 99.7% / 99.7% |
| mix (8192) | 0.00050 (= q8 at 371 tokens) | | 99.7% |
| mix:64 | 0.00325 | 0.00195 | 96.5% / 98.4% |
| q4 | 0.00339 | 0.00355 | 96.5% / 96.2% |

mix:64 puts the positions older than 64 in the 4-bit store. In a chunk every token reads the ring as the chunk's last
token left it, so in chunks more positions come from the 4-bit store than token by token; that is why the chunked run
is closer to q4.

The kernels against the CPU reference that rounds the same way (`INKWELL_N5_REF_KV`):

| | chunks of 512 | token by token | same top-1 |
|---|---|---|---|
| GPU q8 vs CPU q8 | 0.00021 | 0.00003 | 100% / 100% |
| GPU q4 vs CPU q4 | 0.00035 | 0.00004 | 99.7% / 100% |

Token by token the GPU matches the reference with the same rounding as closely as f16 matches the f32 oracle
(0.00003-0.00004): the quantized loads and stores are right, and what q8/q4 cost is the rounding itself.

q8 is repeatable: two runs `b31084da…` and `b31084da…`.

## Speed at 32K

`n5speed.sh`: `INKWELL_CTX=32768`, "The capital of France is", greedy 64 tokens, f16 / mix / q8 alternated ×3.

| KV | run 1 | run 2 | run 3 | experts in VRAM slots |
|---|---|---|---|---|
| f16 | 5.84 (first run, cold page cache) | 15.16 | 15.18 | 2819 |
| mix | 15.53 | 15.21 | 15.29 | 2866 |
| q8 | 14.48 | 15.12 | 15.11 | 2857 |

tok/s of generation. The three are level: decode is bound by the expert copies from RAM (on the 6-token prompt 57% of the
picks are copied), not by the 8 attention layers. What the quantized KV buys is VRAM: at 32K f16 takes 2819 expert slots,
mix 2866 (47 more). The engine takes 13.82 GiB of VRAM in all three. Raw lines: `runs/speed-32k*.txt`.

## Checkpoints

`mistral5-snapcheck` at split 200 of the prompt, 16 generated tokens, context 4096 (`runs/snapcheck-*.txt`):

| KV | snapshot | straight | restore in place | from memory | from file | other signature |
|---|---|---|---|---|---|---|
| f16 | 34,111,488 bytes | `85a1ee31…` | same | same | same | refused |
| mix:64 | 33,214,464 bytes | `09804d9f…` | same | same | same | refused |

About 31.7 MB of the snapshot is the recurrent state, whatever the position; the KV rows add about 12 KB per token in
f16. The server signs the files with the model name, the file bytes, the adapter (none), the KV mode and the context
(`2026-12-29_nano-server`).

## Inkling and Qwen4

Same build: Inkling IQ3 `logprobs` sha256 `cdd03caf…` (as before); Qwen4 prompt logits, 93 tokens, `c2b496ef…` ×3 (as
in `2026-12-28_qwen4-determinism`); Nano f16 `919cd4d0…` ×2.

## How to run

```
kvq.sh       # GPU dumps for q8, q4, mix, mix:64 (chunks and token by token)
kvref.sh     # CPU reference with INKWELL_N5_REF_KV=q8 and q4
n5speed.sh   # speed at 32K, f16 / mix / q8 alternated x3
inkwell mistral5-snapcheck <gguf> @prompt-ids.txt 200 16     # with INKWELL_KV=f16 or mix:64
```
