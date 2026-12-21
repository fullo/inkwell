You are the local agent. The repository is the current folder, on branch {{BRANCH}}. This is sub-task (b) of issue #17 (tap dance keys); the supervisor split the issue into small steps. Do ONLY this step. Do not read SPEC.md, PROTOCOL.md or the issue, do not use web_fetch, do not search the disk: everything you need is here. Python is not installed: edit files with the edit/write tools. Keep each reasoning short and write code.

## State
Committed on {{BRANCH}}: the model has `model.tapDances` (array of `{ name, tap, hold, doubleTap }`, keycode strings, in insertion order) and `writeKeymap(model)` in src/keymap-write.mjs writes, before `keymaps`, this C (example with two dances; keycodes may be wrappers like `S(KC_0)` or `RALT(KC_RBRC)`):

```c
enum ap2_tap_dances { LSFT_PAREN, RSFT_PAREN };

static const uint16_t ap2_td_keys[][3] = {
    [LSFT_PAREN] = { KC_LPRN, KC_LSFT, KC_LBRC },
    [RSFT_PAREN] = { S(KC_0), KC_RSFT, RALT(KC_RBRC) },
};

static void ap2_td_finished(tap_dance_state_t *state, uint8_t i) { ... }
static void ap2_td_reset(tap_dance_state_t *state, uint8_t i) { ... }
void lsft_paren_finished(tap_dance_state_t *state, void *user_data) { ap2_td_finished(state, LSFT_PAREN); }
...
tap_dance_action_t tap_dance_actions[] = {
    [LSFT_PAREN] = ACTION_TAP_DANCE_FN_ADVANCED(NULL, lsft_paren_finished, lsft_paren_reset),
    ...
};
```
Keys in the keymap use `TD(LSFT_PAREN)`.

## This step: src/keymap-parse.mjs (and src/model.mjs only if fromKeymap does not yet copy tapDances)
- `parseKeymap(text)` also returns `tapDances` when the text has the `ap2_td_keys` table: one `{ name, tap, hold, doubleTap }` per row, in row order (row = `[NAME] = { tap, hold, doubleTap }`; split the three items at commas outside parentheses, trim them). Without the table: no `tapDances` property at all (existing tests compare objects exactly).
- The new C before `keymaps` (enum, functions, actions table) must not disturb what the parser already reads (layers, keys).
- `fromKeymap(parsed)` must keep `tapDances` so that `fromKeymap(parseKeymap(writeKeymap(m)))` deep-equals `m`.

## Tests of this step
`node --test test/tap-dance.test.mjs`: "writeKeymap with tap dances: C for QMK, and the round trip" must now pass; only the export test may still fail (step c). `npm test`: everything that passed before still passes (failing now only: the two export tests).

## Done
Commit locally on {{BRANCH}} (message "Tap dance: parseKeymap reads the table back"). Do not push, do not open a pull request. Then call deliver with the test results.
