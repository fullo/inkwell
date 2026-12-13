# The history in pictures: a page written by pi on Inkwell (2026-12-13)

*[Leggi in italiano](README.it.md)*

[docs/index.html](../../index.html) (English) and [docs/index.it.html](../../index.it.html) (Italian) tell
[history.md](../../history.md) / [storia.md](../../storia.md) with diagrams, charts and step-by-step animations.
Each one is a single HTML file, with its CSS, JavaScript and SVG inline and no external resource. The two files
link to each other.

## How it was made

- **Who wrote it.** pi, with Inkpen's supervisor (the verification loop: a task, a check command, `deliver`,
  `ask_supervisor`), on Inkwell in fast mode with 8-bit KV. Inkwell ran on a Mac (M5 Pro) on the local network, pi
  on the PC. Claude was the master: it wrote the tasks and the checks, reviewed every delivery, and fixed or sent back
  what was wrong.
- **What the page contains.** The page is organized by topic, not as a copy of the document. The appendix content
  is placed where it is cited, so the page has few repeats.
- **Where the numbers come from.** Every number in the page comes from storia.md, history.md, the READMEs or the
  measurement files. Each task pasted the text of its piece, and pi read nothing else.
- **The steps.** There were 19 Italian tasks: the page shell plus 18 pieces. Then there were 18 English tasks, each
  one a translation of an accepted Italian piece. The terms and link targets come from history.md and README.md.
- **The checks.** These run on every piece. [check.mjs](check.mjs) checks the page contract in
  [CONTRATTO.md](CONTRATTO.md): every visible number must be in the documents, every link must go to the repository,
  and no external resource is allowed. [en-compare.mjs](en-compare.mjs) checks that the English piece has the same
  structure and numbers as the Italian one, writes numbers the English way, and leaves no Italian word. A headless
  browser render ([render.mjs](render.mjs)) checks the page at desktop and phone width and in the dark theme. No
  piece may scroll sideways, and none may log a console error.

## What the master had to fix

[registro.md](registro.md) is the log, in Italian, with one line per piece. It records the time, the pi turns, the
tool errors and every fix.

- **Italian pieces.** The first eight went back to pi at least once with a list of fixes. After that, to save time, the
  master fixed the pieces with small scripts. Typical problems were these:
  - claims or "why" reasons not in the text;
  - figures out of scale or with overlapping labels;
  - animation steps that piled up;
  - tables too wide for a phone;
  - llama.cpp and Inkwell bars swapped.
- **English pieces.** Most went through with no fix or one wording fix. Twice pi got stuck emitting `bash`
  calls instead of `edit`. Each time the piece was restarted, and from then on the tasks asked for edits of at most
  15 lines.
- **The checker.** en-compare.mjs flagged `0.001` and `v0.1.926` as Italian thousands by mistake. Both are fixed in
  the copy here.
- **Known checker error.** check.mjs reports one error that is accepted: the question label "13.1" is a new label,
  so it is not a number from the documents.

## Files

- [gen-tasks.mjs](gen-tasks.mjs) builds the Italian tasks from line ranges of the documents.
  [gen-en-tasks.mjs](gen-en-tasks.mjs) builds the English tasks.
- [assemble.mjs](assemble.mjs) joins the shell and the pieces into the two pages.
- These are copies for reference. The working folder, with the shell, the pieces and every delivery, stayed outside
  the repository.
