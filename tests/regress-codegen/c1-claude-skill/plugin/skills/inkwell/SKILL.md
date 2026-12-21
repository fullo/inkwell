---
name: inkwell
description: Delegate code writing to Inkling-2-Mini running locally in Inkwell, with ask.py. Use when a task says that Inkling writes the code and Claude coordinates.
---

# Inkwell: Inkling writes, you coordinate

(Reconstructed on 21/12 for tests/regress-codegen from what Inkpen does; the original is in the Mac repo.)

You are the coordinator. Inkling-2-Mini, a local model served by Inkwell, writes the code. You read the files,
split the work into small requests, send them with `ask.py`, check the result with the tests and send corrections.

## How to ask

```bash
python "$RG_ASK" --file src/a.mjs --file test/a.test.mjs --write src/a.mjs <<'EOF'
What to change in src/a.mjs, precisely: the functions, the exact output, the tests that must pass.
EOF
```

- `$RG_ASK` is the absolute path of this skill's ask.py (set by the run script).
- `--file` puts a file in the request (send the file to change and the tests or code it must match).
- `--write PATH` writes Inkling's answer (one code block = the whole file) to PATH. Without it the answer is printed.
- One request per file. Long files: say exactly which part changes and that the rest must stay identical.
- A request takes from a few seconds to a few minutes; run it with a Bash timeout of 600000 ms.

## Rules

1. Inkling writes every code change. After each `--write`, look at `git diff` and run the tests.
2. When the tests fail, send Inkling the failing output and the file again, with a precise correction. Up to 3 rounds per file.
3. If after 3 rounds it still fails, or for a one-line fix that is quicker to do than to explain, you may edit the file
   yourself: each time, append one line to the file named by `$RG_INTERVENTIONS` (`echo "<file>: <why>" >> "$RG_INTERVENTIONS"`).
   These lines are counted as interventions.
4. Git, test commands, push and CI are yours: they are not code.
