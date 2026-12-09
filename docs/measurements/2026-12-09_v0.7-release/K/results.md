# New requests outside the expert profile, Inkwell 0.7 against llama.cpp (measure K), 2026-12-09

Measurement J compared the engines on two requests that had also been used to build Inkwell's expert profile. Here are six
new ones, not among the 48 of the profile nor derived from them. They were written and hashed (`requests/sha256.txt`)
before any engine was started. rust-1 and corso-1 of J ran again in the same session as controls.

Official NVFP4 file, KV q8, context 33,792, 512 answer tokens, temperature 0, no prompt cache, same request body.
Inkwell `perf/stage-experts` at f4d8d76 with default settings (392 experts in RAM, 1.64 GiB, 2 x 130 MB of buffers);
llama-server b12858 with `-ncmoe 2`. VRAM held by the desktop: 1,599 MiB before llama.cpp, 1,283 MiB before Inkwell.
Speeds in tokens/s from each server's `timings`, both runs shown; percentages compare the means.

| request | prompt tokens | llama.cpp prompt | Inkwell prompt | | llama.cpp generation | Inkwell generation | | picks on experts in RAM |
|---|---|---|---|---|---|---|---|---|
| a. review of a Python script | 4,752 | 1,184 / 1,276 | 1,286 / 1,282 | +4% | 51.5 / 52.0 | 60.9 / 60.3 | +17% | 2.34% |
| b. C function from a specification | 4,323 | 1,279 / 1,265 | 1,309 / 1,308 | +3% | 52.0 / 52.1 | 65.1 / 65.8 | +26% | 1.18% |
| c. analysis of a book chapter (Italian) | 4,657 | 1,234 / 1,221 | 1,258 / 1,259 | +3% | 52.0 / 52.2 | 63.6 / 63.6 | +22% | 1.50% |
| d. translation, Italian to English | 1,946 | 1,163 / 1,203 | 1,358 / 1,355 | +15% | 52.3 / 52.5 | 64.5 / 64.1 | +23% | 1.40% |
| e. reasoning on a CSV table | 2,115 | 1,207 / 1,247 | 1,294 / 1,299 | +6% | 52.6 / 52.5 | 64.8 / 64.9 | +23% | 1.39% |
| f. several turns with tools | 3,854 | 1,160 / 1,143 | 1,152 / 1,142 | 0% | 52.2 / 52.0 | 62.7 / 57.6 | +15% | 2.89% |
| **mean of the six new requests** | | **1,215** | **1,275** | **+5%** | **52.2** | **63.1** | **+21%** | **1.78%** |
| rust-1 (in the profile) | 3,640 | 1,219 / 1,215 | 1,235 / 1,236 | +2% | 52.2 / 52.2 | 65.5 / 66.5 | +26% | 1.26% |
| corso-1 (in the profile) | 2,124 | 1,117 / 1,105 | 1,228 / 1,230 | +11% | 52.7 / 52.6 | 63.7 / 63.6 | +21% | 1.69% |
| **mean of the two in the profile** | | **1,164** | **1,232** | **+6%** | **52.4** | **64.8** | **+24%** | **1.47%** |

**Request c and corso-1 are private texts and cannot be repeated by others.** Mean of the five public requests (a, b, d, e,
f), from the same raw data: **llama.cpp 1,213 / 52.2, Inkwell 1,278 / 63.1** (+5% prompt reading, +21% generation), 1.84% of
the picks on experts in RAM. A public request in place of c is in `../public/results.md`.

Mean time of a whole new request: 12.8 s with llama.cpp, 11.0 s with Inkwell.

## Reading
- **The advantage in generation holds outside the profile**: +21% on average (+15% to +26%), against +24% for the two
  requests in the profile.
- **Prompt reading is close**: +5% on average, from equal (tools) to +15% (translation).
- In J Inkwell read rust-1 and corso-1 12% and 16% faster. Here it is 2% and 11%: llama.cpp read them at 1,105-1,219
  instead of 1,023-1,151, while Inkwell hardly changed. The J figures for prompt reading overstate the difference.
- The two requests with the most picks on experts in RAM (f, a) are the ones where Inkwell generates slowest.

## Limits
- Six requests of 1.9K-4.8K tokens. They say nothing about long prompts: on 32K tokens of source code llama.cpp was
  ahead, 1,336 / 49.2 against 1,258 / 46.5 (different sessions).
- Every answer reached the 512-token limit. Speed only: the quality of the answers was not compared.
- The translation text was meant to be about 3K tokens and came out at 1,946 for the whole request.

## Files
`requests/` (request c is private: only its hash and token count are published), `raw/`, `scripts/`. The share of picks
comes from a separate pass with telemetry on (`raw/share.jsonl`), not from the timed runs. In that file `n_host_experts`
is wrongly named: it is the size in bytes of the experts in RAM.

## How to reproduce
Model files and revisions: `../models.md`. Start one server, send the requests, stop it, then do the same with the other.
From this folder:

```bash
llama-server -m <NVFP4.gguf> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096
python ../public/scripts/replay.py http://127.0.0.1:8096 llama.cpp out.jsonl 2 requests/a-python-review.json requests/b-c-function.json requests/d-translation.json requests/e-table-reasoning.json requests/f-tools-multiturn.json
inkwell serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python ../public/scripts/replay.py http://127.0.0.1:8099 inkwell out.jsonl 2 requests/a-python-review.json requests/b-c-function.json requests/d-translation.json requests/e-table-reasoning.json requests/f-tools-multiturn.json
```
`requests/sha256.txt` has the hashes of the files with LF line endings; a Git checkout that converts to CRLF changes them,
but not the text that is sent.

The scripts in `scripts/` are the record of what ran on the measurement PC and keep its fixed paths. To run them elsewhere
replace: `F:/claude/b-*/release/inkwell.exe` (the binary), `F:/GitHub/Inference/models/...` and `F:/Claude/Unsloth/hub/...`
(the model files), `F:/GitHub/Inference-bench` (a clone of this repository where `bench/bench.ps1 corpus` has been run),
`F:/claude/v07pre/...` (a working folder) and the Python path. The commands below need none of them.
