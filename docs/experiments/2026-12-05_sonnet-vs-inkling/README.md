# Claude Sonnet and Inkling-2-Mini on Inkwell: two small coding tasks (2026-12-05)

*[Leggi in italiano](README.it.md)*

Two small tasks, the same prompt for both models, then a check of the results by Claude Opus. One run per model
and per task: the comparison is about these samples, not an average. Every number below was measured in this run.

## Setup

- **Prompts** (identical for both models, in [prompts/](prompts/)):
  - pelican: `Generate an SVG of a pelican riding a bicycle` (Simon Willison's pelican test);
  - website: an English instruction (one self-contained HTML file with inline CSS, only information from the
    README, no invented number, feature, benchmark, link or claim), followed by the whole README.md of main
    `d766c6e`.
- **Inkling-2-Mini**: Inkwell **v0.6.0** (tag f6434e1), `inkwell serve --port 8085`, mode **auto**, which chose
  the **precise** mode (official NVFP4, context 65,536, mixed KV memory, 1.78 GiB of experts in system memory).
  Requests through `/v1/chat/completions` with [run_ink.py](run_ink.py), `max_tokens` 32000, the model's default
  sampling and the default reasoning effort (medium). One request at a time; 775 MiB of VRAM held by other programs
  before the run ([inkling/env.json](inkling/env.json)).
- **Sonnet**: one Claude Code subagent per task with the `sonnet` model, no research tools; it wrote its answer to a
  file ([prompts/sonnet_wrapper.txt](prompts/sonnet_wrapper.txt)). The exact model version was not recorded.

## Time

| task | Inkling-2-Mini (Inkwell v0.6.0, precise) | Sonnet |
|---|---|---|
| pelican | 58.1 s; 28 prompt tokens; 2,583 tokens generated (reasoning included) at 44.8 tokens/s | 14.4 s (total time of the subagent) |
| website | 258.7 s; 18,339 prompt tokens read at 727 tokens/s; 9,968 tokens generated at 42.7 tokens/s | 69.8 s (total time of the subagent) |

Inkwell's numbers are its own `timings` and `usage` ([inkling/runs.jsonl](inkling/runs.jsonl)). The service gives
no tokens/s for Sonnet; its time includes reading the prompt file and writing the answer with a tool.

## Results

| | Inkling-2-Mini | Sonnet |
|---|---|---|
| pelican | ![Inkling pelican](inkling/pelican.svg) | ![Sonnet pelican](sonnet/pelican.svg) |
| website | [inkling/site.html](inkling/site.html), [screenshot](screenshots/inkling_site.jpg) | [sonnet/site.html](sonnet/site.html), [screenshot](screenshots/sonnet_site.jpg) |

## Checks

| check | Inkling-2-Mini | Sonnet |
|---|---|---|
| SVG is valid (XML parser) | yes | yes |
| SVG in a browser | a recognisable pelican on a bicycle, both feet on the pedals, wing, beak with pouch | a recognisable pelican on a bicycle, wing on the handlebar, one foot on a pedal and one in the air |
| SVG: lines / bytes | 51 / 3,357 | 54 / 2,883 |
| HTML: the answer is only the file, as asked | yes | yes |
| HTML: bytes / lines of CSS | 19,405 / 87 | 29,987 / 167 |
| HTML: scripts, external resources | none | none (links only) |
| broken internal anchors, duplicate ids | 0, 0 | 0, 0 |
| 375 px wide: does the page overflow? | no (tables scroll in their own box) | no (same) |
| distinct numbers in the text | 152 | 183 |
| numbers not found in the README | 0 | 0 |
| external links not found in the README | no external links | 0 (5 links, all taken from the README) |

The sentences with numbers that the script did not find in a single README line or paragraph were checked by hand:
all of them are in the README, in different places (for example 26.4B / 3.4B, 1.42 GiB, layers 0-19).

Content errors found by hand:

- Inkling: the footer says "Every number on this page was measured with Inkwell v0.6.0", but the page also has the
  llama.cpp numbers. The README says "every number about Inkwell ... unless the sentence says otherwise". Sonnet
  kept the correct sentence.
- Inkling: the closing line "Read less. Read once. Read the whole thing." is not in the README (it reuses two
  section titles). It carries no data.
- Both write "reads 24–36% faster and generates 19–40% faster" than llama.cpp: correct ranges of the README's
  values (34/31/24/36 and 19/22/24/40).

## Comparison

- **Faithfulness to the data:** no invented numbers in either page. Sonnet copies the README almost word for word
  (17.7 KB of text, 6 tables, installation and app setup included); Inkling selects and summarises (8.6 KB of text,
  2 tables), with one imprecise sentence in the footer.
- **HTML/CSS:** both clean, with CSS variables, one `@media` rule, one `h1`, tables with `th`. Inkling: dark theme,
  cards and highlighted figures, closer to a product page; on a phone its menu takes three lines at the top.
  Sonnet: light theme, closer to documentation, with buttons to Releases.
- **Pelican:** both correct and readable. Inkling's drawing is larger and more detailed (spokes, cranks, saddle,
  feet on both pedals); Sonnet's pelican holds the handlebar with its wing but has one foot off the pedal.
- **Time:** Sonnet finished in about a quarter of the time (14 s against 58 s; 70 s against 259 s).

## Files

- `prompts/`: the two prompts and the instructions given to the Sonnet subagents.
- `inkling/`: answers, reasoning (`*_thinking.md`), raw responses (`*_raw.json`), timings (`runs.jsonl`), server log,
  `env.json`.
- `sonnet/`: answers.
- `screenshots/`: the four results in the browser.
