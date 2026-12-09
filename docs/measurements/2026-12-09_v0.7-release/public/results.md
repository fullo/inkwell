# Public text: I promessi sposi (2026-12-09)

Two measurements of this release used private texts: a 99K-token book (`../results.md`, 1c) and request c of `../K/results.md`.
Here are the same kinds of request on a text that anyone can download: *I promessi sposi* by Alessandro Manzoni, in Italian,
[Project Gutenberg ebook 45334](https://www.gutenberg.org/ebooks/45334). The text is not in this repository:
`scripts/prepare_promessi.py` downloads it, checks its SHA-256 and cuts the chapters.

Official NVFP4 file, KV q8, 512 answer tokens, temperature 0, no prompt cache. Inkwell `perf/stage-experts` at f4d8d76,
default settings. Speeds in tokens/s from each server's `timings`.

## An opening of chapter I, Inkwell and llama.cpp

`public-c`: the first 11 paragraphs of chapter I and a question about them, 4,348 prompt tokens, context 33,792, two runs.

| | prompt reading | generation | whole request |
|---|---|---|---|
| llama.cpp (Unsloth b12858, `-ncmoe 2`) | 1,212 / 1,214 | 51.4 / 51.6 | 13.6 / 13.5 s |
| Inkwell 0.7 | 1,322 / 1,324 | 51.1 / 54.7 | 13.3 / 12.7 s |
| difference of the means | +9% | +3% | -4% |

**Generation is almost equal here**, while on the five public requests of K Inkwell was 21% faster on average (from +15% to
+26%). So the advantage in generation depends on the text. The cause was not measured: the share of picks on experts in RAM was not
recorded for this request.

## The book, with and without the block copy of the experts in RAM

`public-long`: the Introduction and chapters I-IX and a request for a summary in 10 points, 99,206 prompt tokens, context
131,072, two runs. "Without" is `INKWELL_NO_STAGE_EXPERTS=1`.

| | prompt reading | generation | whole request |
|---|---|---|---|
| with the copy (default) | 768 / 774 | 33.7 / 33.0 | 144.6 / 143.9 s |
| without | 421 / 420 | 32.1 / 35.0 | 251.9 / 251.3 s |

With the copy the prompt is read 1.8 times as fast and the whole request takes 144 s instead of 252 s. Generation shows no clear
difference: the two runs without the copy are further apart than the two means.

These are the second runs. During the first ones (`raw/public.jsonl`: 764 / 31.8 with the copy, 417 / 34.3 without) another
program was updating itself on the PC, so they were repeated; they are not in the table.

## Limits
- One book, one author, nineteenth-century Italian. Two runs per row.
- `public-c` is not a whole chapter. The shortest chapter has 7,441 tokens, more than request c of K (4,657), so the opening was cut at
  the last whole paragraph below that length.
- Every answer reached the 512-token limit. Speed only: the answers were not judged.
- The model has probably seen this famous book in training. That does not change the amount of work per token, but it can
  change which experts are used.

## How to reproduce
Model files and llama.cpp build: `../models.md`. Python 3.9 or later, no packages. From this folder:

```bash
python scripts/prepare_promessi.py chapters              # compare with raw/chapters.sha256.txt
python scripts/public_requests.py build chapters requests   # compare with raw/requests.sha256.txt

inkwell serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python scripts/public_requests.py run requests public-c http://127.0.0.1:8099 inkwell out.jsonl 2

llama-server -m <NVFP4.gguf> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096
python scripts/public_requests.py run requests public-c http://127.0.0.1:8096 llama.cpp out.jsonl 2

inkwell serve --mode precise --kv q8 --ctx-precise 131072 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS.gguf> --model-precise <NVFP4.gguf>
python scripts/public_requests.py run requests public-long http://127.0.0.1:8099 copy out.jsonl 2
```
Run one server at a time. For the rows without the copy, set the environment variable `INKWELL_NO_STAGE_EXPERTS=1` before
starting Inkwell. If Project Gutenberg changes the file, the script stops: the SHA-256 of the copy used here is
`4cdd962f1910a49091b945eff4233798b8c13f74b011cee75a8cccc7467d3612` (1,472,526 bytes, downloaded on 2026-12-09).

`scripts/p_run.sh` and `scripts/p_rerun_long.sh` are the record of what ran on the measurement PC, with its paths. `scripts/replay.py` sends the
published requests of K and J.
