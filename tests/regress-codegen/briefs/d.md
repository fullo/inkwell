You are the local agent. The repository is the current folder, on branch {{BRANCH}}. This is sub-task (d) of issue #17 (tap dance keys); the supervisor split the issue into small steps. Do ONLY this step. Do not read SPEC.md, PROTOCOL.md or the issue, do not use web_fetch, do not search the disk: everything you need is here. Python is not installed: edit files with the edit/write tools. Keep each reasoning short and write code.

## State
Committed on {{BRANCH}} and all `npm test` green: src/model.mjs (`model.tapDances` array of `{ name, tap, hold, doubleTap }`; `setTapDance(model, td)` returns a new model and throws if invalid; `removeTapDance(model, name)`; `setKey` accepts `TD(name)` only for a defined dance; `toJSON`/`fromJSON` keep tapDances), src/keycodes.mjs, src/keymap-write.mjs (`writeKeymap(model)`, `writeRules(model)` → `""` or `"TAP_DANCE_ENABLE = yes\n"`), src/keymap-parse.mjs.

## This step: the page (index.html, src/ui.mjs, src/style.css only)
Add a "Tap dance" panel:
- text inputs `#td-name`, `#td-tap`, `#td-hold`, `#td-double`, button `#td-save` (calls `setTapDance`: adds, or replaces the one with the same name). Invalid input → the error text in `#error`, model unchanged. Valid → clear `#error`.
- `#td-list`: one element per dance with attribute `data-td="<name>"` showing name and the three keycodes.
- each saved dance adds `<option value="TD(<name>)">` to the `#keycode-list` datalist (no duplicates); applying `TD(name)` to a key with `#keycode-input` + `#keycode-apply` works like any keycode (an undefined `TD(...)` must already give an error through `setKey`).
- `#export` also fills a new `textarea#rules-output` (readonly) with `writeRules(model)` and offers a download link for `rules.mk` (like the existing keymap.c download).
- Save/Load JSON (`#save-json`, `#load-json`, `#json-io`) must keep the dances, and after loading `#td-list` and the datalist must show them.
Read src/ui.mjs and index.html first (they are short) and follow their style.

## Tests of this step
1. `npm test` stays all green.
2. `npm run e2e` (test/e2e/tap-dance.spec.mjs has 3 tests; the other e2e tests must keep passing). Before running it, check that nothing listens on port 4173 (`netstat -ano | findstr :4173`); if something does, stop that process: Playwright reuses a running server and would test old files. Run e2e commands with a timeout (bash timeout 300).

## Done
Commit locally on {{BRANCH}} (message "Tap dance: page panel, rules.mk export"). Do not push, do not open a pull request. Then call deliver with the test results.
