# Measurements v0.8 (CUDA), 2026-12-13

TELETRAN-1, RTX 5060 Ti 16 GB, driver 621.47. Binary built from branch `measure/v0.8-cuda` at 192340b (main 7209c90
plus the #84 changes to `src/check.rs`/`src/main.rs`: the `--max-kl`, `--max-mean-kl`, `--min-agree` and `--confident`
limits of `gpu-check`/`pcheck` and the `logprobs` dev command). The first check runs (`raw/check`) used the build at
cdffa3c. Each `env.json` gives the commit, the binary hash, the driver, the VRAM used by other programs before the run,
and the other processes on the GPU. One heavy GPU process ran at a time (`scripts/common.sh`, `guard`). llama.cpp was
not measured again for speed: the b13171 and Unsloth b13146 numbers of `../2026-12-12_v0.7.4-release` still hold.
Every number below comes from the raw files named next to it.

## 0. Model files (`raw/verify`)
`inkwell verify` on fast UD-IQ3_XXS, ultra UD-IQ2_XXS, precise official NVFP4 (and UD-Q8_K_XL): every file is
**OK**, its SHA-256 matches the measured files (Unsloth revision 8078d14, `raw/verify/hf_main.txt`), and the GGUF
headers are valid.

## 1. gpu-check / pcheck thresholds (#84) (`raw/check`, `raw/check_limits`)
Prompt: 82 tokens (`scripts/check_prompt.txt`, its ids in `scripts/check_tokens.txt` from `inkwell tokenize`), 32
steps. `gpu-check` covers the decode path (114 steps: 82 prompt tokens plus 32 generated), `pcheck` covers the prompt
path (33 steps). Files: fast, ultra, precise. KV: f16, q8 and mixed.

| file | KV | gpu-check max KL / agreement | pcheck max KL / agreement |
|---|---|---|---|
| fast | f16 | 0.118 / 111 of 114 | 0.072 / 33 of 33 |
| fast | q8 | 0.108 / 113 of 114 | **0.173** / 32 of 33 |
| fast | mix | 0.108 / 113 of 114 | 0.101 / **30 of 33** |
| ultra | f16 | 0.043 / 108 of 114 | 0.016 / 33 of 33 |
| ultra | q8 | 0.127 / 110 of 114 | 0.017 / 32 of 33 |
| ultra | mix | 0.127 / 110 of 114 | 0.012 / 33 of 33 |
| precise | f16 | 0.032 / 112 of 114 | 0.006 / 32 of 33 |
| precise | q8 | 0.042 / 110 of 114 | 0.009 / 32 of 33 |
| precise | mix | 0.042 / 110 of 114 | 0.013 / 32 of 33 |

`raw/check_limits` ran the same cases again with the limits (13 runs without a fault, all **PASS**). `gpu-check` gave
the same digits as in `raw/check` every time. `pcheck` did not: its step 0 changed between two runs of the same
command (precise mix 0.013 → 0.099, fast q8 0.173 → 0.066).

The limits chosen are `--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6`, the same for every file
and KV type. The KL limits are at least twice the worst run without a fault (0.173, mean 0.0116). The agreement
limit allows 15% of steps with a different top token, against 9.1% in the worst run. `docs/testing.md` and
`docs/testing.it.md` give the values and name these runs as their source.

Faults put in on purpose (`scripts/check_fault.sh`, `INKWELL_SKIP=kernel`, fast file, f16 KV):

| kernel dropped | command | result |
|---|---|---|
| `rmsnorm` | gpu-check | **FAIL**: max KL 10.1, mean 2.55, agreement 30 of 114 |
| `pos_add` | pcheck | **FAIL**: max KL 4.76, mean 0.58, agreement 23 of 33 |
| `moe_combine` | gpu-check | PASS, digits identical to the clean run |
| `attn_decode` | gpu-check | PASS, digits identical to the clean run |
| `sink` (not a kernel name) | gpu-check | PASS, digits identical to the clean run |

Dropping `moe_combine` or `attn_decode` gave the clean run's digits exactly, so on this path the skip did not remove
the kernel. The limits were never shown a wrong result there. Why the skip had no effect was not looked into.

## 2. Comparison with llama.cpp, once (#84) (`raw/llamacmp`)
Official llama-server b13171 (88405c1, the binary of the 0.7.4 measurements):
`-ngl 999 -fa on -ctk f16 -ctv f16 -c 4096 -np 1`, plus `-ncmoe 1` for the precise file. Inkwell used f16 KV.
Temperature 0. Three prompts of about 480 tokens, committed in `scripts/`: `code.txt`, `it.txt` (Italian prose) and
`en.txt` (`make_prompts.py`). Each prompt was run with the fast file (the one the brief asked for) and with the
precise file. Each case covers (a) the token ids of llama-server `/tokenize` against `inkwell tokenize`, (b) greedy
generation of 128 tokens in each engine and the length of the identical prefix, and (c) teacher forcing: Inkwell
reads llama.cpp's 128 generated tokens one by one (`inkwell logprobs`), and its log-probabilities are compared with
llama.cpp's (`n_probs`). Scripts: `llamacmp.sh`, `llama_side.py`, `compare.py`. Full output: `compare.txt` and
`compare.json` in each folder.

| file | prompt | (a) tokens | (b) identical greedy prefix | (c) Inkwell top-1 = llama token | (c) \|Δ logprob\| of llama token, mean / max |
|---|---|---|---|---|---|
| fast | code (492) | identical | 36 of 128 | 126 of 128 | 0.022 / 0.372 |
| fast | it (499) | identical | 3 of 128 | 127 of 128 | 0.025 / 0.279 |
| fast | en (473) | identical | 128 of 128 | 128 of 128 | 0.033 / 0.369 |
| precise | code (492) | identical | 1 of 128 | 124 of 128 | 0.017 / 0.282 |
| precise | it (499) | identical | 66 of 128 | 126 of 128 | 0.043 / 0.368 |
| precise | en (473) | identical | 47 of 128 | 126 of 128 | 0.031 / 0.283 |

The tokenizers match in all six cases, with and without special tokens. Where the greedy outputs part, both engines
put the same two tokens on top with log-probabilities less than 0.25 apart, in opposite order (precise,
`compare.txt`, "at the first difference"). From there each engine continues its own text. On the same tokens, the
top-1 matches in 96.9-100% of the positions.

## 3. API key, pi and Inkpen (`raw/auth`)
`inkwell serve --host 0.0.0.0 --port 8097 --api-key KEY` (fast file). The key was 48 random hex characters, made at run
time and replaced by `KEY` in every saved file. A search for it in the raw files finds nothing. Results from
`raw/auth/curl.txt`:

| request | status |
|---|---|
| `/v1/models` without a key, or with a wrong key | 401 |
| `/v1/models` with `Authorization: Bearer KEY` | 200 |
| `/v1/models` with `x-api-key: KEY` | 200 |
| `/v1/models` with the key and `Origin: https://evil.example` | 403 |
| the same over the LAN address, without / with the key | 401 / 200 |
| `POST /v1/chat/completions` without a key / with the key and Origin evil | 401 / 403 |
| `/` and `/console` without a key | 200 (HTML) |
| `--local-no-key`: 127.0.0.1 without a key / LAN without a key / `X-Forwarded-For` without a key | 200 / 401 / 401 |
| `--host 0.0.0.0` without `--api-key` | refuses to start (`nokey_start.log`) |

pi with Inkpen at 8cc907a (`raw/auth/inkpen-commit.txt`; it contains c0217f0; `npm test` passes,
`inkpen-npm-test.txt`), with `INKWELL_URL` and `INKWELL_API_KEY`:

- Inkpen reads the profile through the key. `pi --list-models inkwell` with the key lists
  `inkling-2-mini-fast` with a 32.8K context, the server's `--ctx 32768`. Without the key, Inkpen falls back to its
  defaults (204.8K) (`raw/auth/pi/list_models_*.txt`).
- One short prompt was answered: "Read calc.py and tell me in one sentence what bug it has". pi read the file and
  answered that `add` returns `a - b` instead of `a + b` (`raw/auth/pi/pi_task.*`, exit 0).
- The `/inkpen` command did not run. In the first try (`raw/auth/pi/pi_inkpen.*`), Git Bash rewrote the argument
  `/inkpen` into `C:/Program Files/Git/inkpen`. pi got a path as the prompt, and the run hit its 600 s timeout. The
  second try ran with `MSYS_NO_PATHCONV=1` (`scripts/auth_pi2.sh`, `raw/auth/pi2`), but `pi -p "/inkpen"` prints
  nothing in print mode. The `/inkpen` panel is interactive, so this check stands on the `--list-models` result above.

## 4. Speed, Inkwell only (`raw/speed`)
These runs used the scripts of `../2026-12-12_v0.7.4-release/scripts` (`scripts/speed.sh` calls them). Each cell
gives prompt / generation in tok/s. The 0.7.4 numbers are the published ones from 2026-12-12 (`raw/speed/table.md`,
made by `speed_table.py`).

| case | 0.7.4 | 0.8 | change prompt / gen |
|---|---|---|---|
| precise NVFP4, q8, 32K code (A) | 1,268 / 59.8 (n=3) | 1,257 / 59.8 (n=3) | -0.8% / -0.0% |
| fast IQ3, q8, 32K (C) | 1,885 / 68.0 (n=1) | 1,884 / 67.9 (n=1) | -0.1% / -0.1% |
| fast IQ3, q4, 32K (C) | 1,896 / 71.1 (n=1) | 1,893 / 70.9 (n=1) | -0.2% / -0.3% |
| fast IQ3, mix, 32K (C) | 1,891 / 70.3 (n=1) | 1,890 / 70.2 (n=1) | -0.0% / -0.1% |
| fast IQ3, q8, 128K (C) | 1,336 / 52.5 (n=1) | 1,333 / 52.5 (n=1) | -0.2% / -0.1% |
| fast IQ3, q4, 128K (C) | 1,476 / 60.0 (n=1) | 1,476 / 59.9 (n=1) | +0.0% / -0.2% |
| fast IQ3, mix, 128K (C) | 1,473 / 58.7 (n=1) | 1,472 / 58.6 (n=1) | -0.0% / -0.1% |
| fast IQ3, q8, 256K (C) | 788 / 37.8 (n=3) | 784 / 37.8 (n=3) | -0.5% / -0.1% |
| fast IQ3, q4, 256K (C) | 931 / 50.5 (n=1) | 927 / 50.5 (n=1) | -0.5% / -0.0% |
| fast IQ3, mix, 256K (C) | 929 / 48.8 (n=1) | 934 / 48.6 (n=1) | +0.6% / -0.3% |
| public requests a,b,d,e,f, mean (B) | 1,340 / 68.8 (n=3) | 1,285 / 66.6 (n=3) | -4.1% / -3.2% |
| public-c, I promessi sposi (B) | 1,352 / 68.0 (n=3) | 1,307 / 65.7 (n=3) | -3.4% / -3.4% |

The public requests were 3-4% slower than the published 0.7.4 numbers. To tell the engine from the state of the PC,
`scripts/b_ab.sh` then ran the published v0.7.4 binary (release zip, `inkwell.exe` sha256 7f69fcd4...) and the 0.8
binary on the same afternoon, alternating them (`raw/speed/B_ab`):

| binary | a,b,d,e,f mean | public-c |
|---|---|---|
| v0.7.4 | 1,227 / 65.1 (n=10, 2 rounds) | 1,300 / 65.9 (n=2) |
| 0.8 | 1,270 / 66.6 (n=10, 2 rounds) | 1,306 / 65.6 (n=2) |

On the same afternoon, 0.8 is as fast as 0.7.4 or faster: the gap to the published numbers comes from the PC, not
from the engine. A third round was started and stopped with `CUDA_ERROR_OUT_OF_MEMORY` when the server loaded
(`fail1_*`, `v074_3.*`, kept). Only two rounds per binary count.

**Resuming the 128K conversation after a restart** (disk cache, fast file, `rel.sh` stage `resume`). The answer time
includes reading the KV file and its new checksums:

| run | server start | answer from the cache | total |
|---|---|---|---|
| 0.7.4 published (2026-12-12), q8 | 7.24 s | 2.9 s | 10.1 s |
| 0.8 (`raw/speed/resume`), q8 | 53.62 s | 11.78 s | 65.4 s |
| 0.8 (`raw/speed/resume`), q4 | 52.71 s | 19.72 s | 72.4 s |
| same afternoon, v0.7.4 binary, q8, 2 runs (`resume_ab/v074_*`) | 58.35 / 62.15 s | 13.22 / 11.67 s | 71.6 / 73.8 s |
| same afternoon, 0.8 binary, q8, 2 runs (`resume_ab/v08_*`) | 55.39 / 56.08 s | 16.26 / 14.20 s | 71.7 / 70.3 s |

Run on the same afternoon (`scripts/resume_ab.sh`), the v0.7.4 binary is just as slow, so the jump from 10.1 s to 65
s is not the engine's doing. Its start took 58-62 s. The time goes into reading the weights from disk: today the
upload of the 10.61 GiB took 42 s in every run (`raw/check_limits/*.err`, `raw/auth/pi/serve.log`). In the 0.7.4 logs
of 2026-12-12 the same upload took between 4.3 s and 29 s, depending on how much of the file was in the OS file cache
(`grep -r "uploaded" ../2026-12-12_v0.7.4-release`). On the same afternoon, 0.8 answers from the cache about 2.5 s later than 0.7.4 (mean 15.2 s against 12.4
s, 2 runs each). This difference includes the new KV checksums: xxh64 runs at 6.2 GB/s on this PC
(`raw/speed/xxh64_speed.txt`), about 0.5 s for the 3.04 GB file. These two runs do not separate the checksums from the
reading of the file.

## What failed or was skipped
- The `/inkpen` command in pi did not run (section 3). The check rests on Inkpen's model list.
- The third A/B round of the public requests stopped with a CUDA out-of-memory error. Two rounds remain.
- `INKWELL_SKIP=moe_combine` and `attn_decode` did not change the result, so the limits were not tested against
  those faults.
- The brief asked for a ~300-token prompt and 64 greedy tokens. The comparison used three prompts of about 480 tokens
  and 128 tokens.
