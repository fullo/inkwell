You are the coordinator of this task. The repository is the current folder, on branch {{BRANCH}}. Python is not installed. Do not use web_fetch and do not search the disk outside this folder. Keep each reasoning short.

# Tap dance keys (tap / hold / double tap)

## Goal
Implement tap dance keys (tap / hold / double tap) as described in SPEC.md, section "Tap dance": model, keycode validation, `writeKeymap` + `writeRules`, `parseKeymap` reading the table back, `scripts/export.mjs` writing `rules.mk`, and the page panel. Target use: left Shift = tap `(`, hold Shift, double tap `[`; right Shift = tap `)`, hold Shift, double tap `]` (already in `test/fixtures/custom.json`, keys 41 and 52).

The generated C must compile with QMK for `annepro2/c18` and `annepro2/c15`. You cannot compile QMK on this PC: the CI job `qmk` does it on every push. Use `ACTION_TAP_DANCE_FN_ADVANCED(NULL, finished, reset)` with one small finished/reset function per dance (they can call a shared helper with the dance index), types `tap_dance_state_t` and `tap_dance_action_t`.

## State
src/keycodes.mjs and src/model.mjs already have the tap dance support, not committed yet. The rest is to be done. Every new test is already in the repository (test/tap-dance.test.mjs, test/e2e/tap-dance.spec.mjs).

## Files that may change
- src/keycodes.mjs, src/model.mjs, src/keymap-write.mjs, src/keymap-parse.mjs
- scripts/export.mjs
- index.html, src/ui.mjs, src/style.css

Never the tests, the fixtures or the CI.

## How to work
Split the task yourself into small pieces that can be checked one at a time, and say what the pieces are before you start. For each piece: write the brief for Sonnet, check the result with the tests, commit it on {{BRANCH}}. Then go to the next one.

## Must pass
- `npm test`, all green.
- `npm run e2e`, all green. Before running it, check that nothing listens on port 4173 (`netstat -ano | findstr :4173`).
- The CI on the branch, all green: `git push -u origin {{BRANCH}}` once everything passes here, find the run with `gh run list --branch {{BRANCH}} --limit 1 --json databaseId,status` (repeat after 20 s until it appears), then `gh run watch <id> --exit-status --interval 30` with Bash timeout 900000. Jobs: unit, e2e, export, qmk-baseline, qmk. If a job fails, read its log (`gh run view <id> --log-failed | tail -80`), have Sonnet fix it, push again; at most two fix attempts.
- Do NOT open a pull request. package-lock.json is untracked: do not commit it.
