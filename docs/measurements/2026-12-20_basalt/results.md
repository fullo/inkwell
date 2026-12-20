# Inkwell 0.8.0 and basalt v0.10.0 on the same card, 2026-12-20

TELETRAN-1, RTX 5060 Ti 16 GB (power limit 180 W, PCIe 4.0 x8), driver 621.47, Windows 11, Ryzen 5 3600, 48 GB RAM.
One engine ran at a time; versions and hashes are in `env.json`, commands in `commands.md`. Every number below comes
from the raw file named next to it.

**Read this first: the two sides are not measured under the same conditions.** The table puts them side by side
because they are the only numbers we have, not because they are a fair head-to-head. See "What is not equal" below.

## 1. Numbers

Inkwell: `scripts/client.py`, our requests, 2 runs, median of the two (server timings, `raw/req.jsonl`).
basalt: its own `basalt-bench --community` preset `community-1`, one cold run per test (engine timings,
`raw/basalt/basalt-bench-community.txt`, `raw/basalt/6384ee0b2c00.json`, `raw/basalt/engine*.log`).

| test | Inkwell 0.8.0, official NVFP4 GGUF, KV q8, no draft | basalt v0.10.0, `Inkling-2-Mini-NVFP4-MX8.basalt`, KV int8, drafter on |
|---|---|---|
| prompt ~16K | `code-16k`, 15,011 tokens: **1,280 t/s** (1,259 / 1,300) | `pp16384`, 15,810 tokens: **3,535 t/s** (wall 3,445) |
| prompt ~64K | `code-64k`, 59,989 tokens: **1,217 t/s** (1,221 / 1,213) | `pp65536`, 63,189 tokens: **3,039 t/s** (wall 3,008) |
| generation, long prompt | after 15K: 59.7 t/s; after 60K: 58.7 t/s (128 tokens) | not measured (pp tests generate 32 and 1 tokens) |
| generation, short prompt | `e-table-reasoning` (2,115 tokens in, 512 out): 68.5 t/s | `conv` 59.1 t/s (38 in, 1,200 out, 51.8 % drafts accepted, draft length 2.85); `struct` 198.0 t/s (112 in, 8,192 out, 89.0 %, 7.05); `prose` 76.1 t/s (21 in, 877 out, 37.8 %, 1.88) |
| basalt's summary decode | | 140.3 t/s (10,269 tokens in 73.2 s, token-weighted over the three; dominated by `struct`) |

Context was 63,233 tokens on both (basalt: `--max-context 63233 --kv int8`, as `basalt-bench` chose; Inkwell:
`iserve.sh nvfp4-q8-63233 q8 63233`). Both place part of the experts in RAM: Inkwell 506 of 3,072 (2.11 GiB,
`raw/inkwell-nvfp4-q8-63233.log`), basalt 1,297 of 3,072 (6.58 GiB) with an "elastic spill" that copies 286 to 728 of
them back to the card while VRAM allows (`raw/basalt/engine.log`).

## 2. What is not equal

- **Different prompts.** Inkwell read our fixtures (llama.cpp v1.1.0 sources, `scripts/build_code.py`, hashes in
  `requests.sha256.txt`); basalt-bench reads its own built-in prompts. Token counts differ (15,011 vs 15,810 and
  59,989 vs 63,189) and the text differs. For prefill this matters little; for generation it matters a lot.
- **Draft on in basalt, off in Inkwell.** basalt's generation numbers include its DSpark drafter (speculative
  decoding, 0.43 GiB on the GPU). Its speed depends on how predictable the text is: 198 t/s on the repetitive
  `struct` test with 89 % accepted, 59 t/s on `conv` with 52 %. Inkwell's numbers have no draft. The generation rows
  are therefore **not** comparable; we did not run basalt with the drafter off, nor Inkwell's draft path.
- **Different weights.** basalt uses its own pack (NVFP4 experts with MX8 parts, 17.0 GiB, sha256 28ec7072…);
  Inkwell uses the official NVFP4 GGUF. The quality of the two quantizations was not compared here.
- **Generation lengths and positions differ.** basalt's decode tests start from 21 to 112 tokens of prompt; Inkwell's
  short request starts from 2,115 and the long ones from 15K and 60K.
- **Runs.** basalt: one cold run per test (its preset). Inkwell: two runs, median.
- **Timings.** Both are the engine's own prompt timing; basalt also prints wall time, which is 1 to 3 % lower.

## 3. What can be said

- Prompt reading on this card: basalt is about **2.8 times** faster at ~16K (3,535 vs 1,280 t/s) and **2.5 times** at
  ~64K (3,039 vs 1,217 t/s). Different text, same order of length, same KV width and context: this is the one row that
  is close to like-for-like.
- Generation: no conclusion from these numbers. Without the drafter basalt was not measured; with it, the result
  ranges from below Inkwell (`conv`, 59.1 vs Inkwell's 68.5 on a different request) to almost three times it
  (`struct`).
