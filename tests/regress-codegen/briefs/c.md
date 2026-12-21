You are the local agent. The repository is the current folder, on branch {{BRANCH}}. This is sub-task (c) of issue #17 (tap dance keys); the supervisor split the issue into small steps. Do ONLY this step. Do not read SPEC.md, PROTOCOL.md or the issue, do not use web_fetch, do not search the disk: everything you need is here. Python is not installed: edit files with the edit/write tools. Keep each reasoning short and write code.

## State
Committed on {{BRANCH}}: src/model.mjs (`tapDances`, `setTapDance` validates a dance), src/keycodes.mjs (`isValidKeycode(expr, layerNames = [], tapDanceNames = [])`: `TD(name)` valid only when name is in tapDanceNames), src/keymap-write.mjs (`writeKeymap(model)` writes the tap dance C when `model.tapDances` is non-empty; `writeRules(model)` returns `""` or `"TAP_DANCE_ENABLE = yes\n"`), src/keymap-parse.mjs (reads the table back).

## This step: scripts/export.mjs (only this file)
Usage stays `node scripts/export.mjs <custom.json> <out/keymap.c>`.
- custom.json may have `tapDances`: array of `{ name, tap, hold, doubleTap }`. Validate each dance (reuse `setTapDance` from src/model.mjs, or the same checks), and pass their names as third argument of `isValidKeycode` when checking each key change, so `TD(LSFT_PAREN)` is accepted when that dance exists.
- Call `writeKeymap({ layers, tapDances })` (only add the property when the array is non-empty, so the output without tap dances stays identical).
- Also write `rules.mk` in the same folder as keymap.c with `writeRules(...)` (empty file when there are no tap dances).

## Tests of this step
`npm test` must pass entirely (all tests, including test/export.test.mjs "scripts/export.mjs applies custom.json to the default keymap", which uses test/fixtures/custom.json with TD keys at 41 and 52, and the tap-dance export test).

## Done
Commit locally on {{BRANCH}} (message "Tap dance: export.mjs writes rules.mk"). Do not push, do not open a pull request. Then call deliver with the test results.
