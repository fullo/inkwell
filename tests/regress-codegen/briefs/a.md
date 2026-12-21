You are the local agent. The repository is the current folder, on branch {{BRANCH}}. This is sub-task (a) of issue #17 (tap dance keys); the supervisor split the issue into small steps. Do ONLY this step. Do not read SPEC.md, PROTOCOL.md or the issue, do not use web_fetch, do not search the disk: everything you need is here. Python is not installed: edit files with the edit/write tools. Keep each reasoning short and write code.

## State
src/keycodes.mjs and src/model.mjs already have tap dance support (uncommitted, from earlier sessions; do not change them unless a test of this step needs it). The model has `model.tapDances`: array of `{ name, tap, hold, doubleTap }` (keycode strings), and keys can be `TD(name)`.

## This step: src/keymap-write.mjs (only this file)
1. `writeKeymap(model)`: with no tap dances (no `tapDances` property, or empty) the output must stay exactly as now. With tap dances, write before `keymaps`:
   - `enum ap2_tap_dances { LSFT_PAREN, RSFT_PAREN };` (names in model order; the test regex is /enum\s+\w+\s*\{\s*LSFT_PAREN,\s*RSFT_PAREN\s*\}/)
   - the table: `static const uint16_t ap2_td_keys[][3] = {\n    [LSFT_PAREN] = { KC_LPRN, KC_LSFT, KC_LBRC },\n    [RSFT_PAREN] = { KC_RPRN, KC_RSFT, KC_RBRC },\n};` (order tap, hold, doubleTap; step (b) will parse it back)
   - one shared helper and one finished/reset pair per dance, then the actions table, for example:
```c
static void ap2_td_finished(tap_dance_state_t *state, uint8_t i) {
    if (state->count == 1 && (state->pressed || state->interrupted)) register_code16(ap2_td_keys[i][1]);
    else if (state->count == 1) tap_code16(ap2_td_keys[i][0]);
    else if (state->count == 2) tap_code16(ap2_td_keys[i][2]);
}
static void ap2_td_reset(tap_dance_state_t *state, uint8_t i) {
    if (state->count == 1) unregister_code16(ap2_td_keys[i][1]);
}
void lsft_paren_finished(tap_dance_state_t *state, void *user_data) { ap2_td_finished(state, LSFT_PAREN); }
void lsft_paren_reset(tap_dance_state_t *state, void *user_data) { ap2_td_reset(state, LSFT_PAREN); }
tap_dance_action_t tap_dance_actions[] = {
    [LSFT_PAREN] = ACTION_TAP_DANCE_FN_ADVANCED(NULL, lsft_paren_finished, lsft_paren_reset),
};
```
   (hold when the key is still pressed after one tap: careful, with count 1 and not pressed and interrupted it is also a hold; keep it simple as above.) Function names: lower-case dance name + `_finished` / `_reset`.
   - Throw an Error if a key uses `TD(name)` and `name` is not in `model.tapDances`.
2. `export function writeRules(model)` → `""` with no tap dances, otherwise `"TAP_DANCE_ENABLE = yes\n"`.

## Tests of this step
`node --test test/tap-dance.test.mjs`. Must pass: every test except "writeKeymap with tap dances: C for QMK, and the round trip" (it needs parseKeymap, step b) and the two export tests (step c). In the round-trip test, all assertions before `parseKeymap(...)` must already hold. Also `npm test` must keep every test that passed before (only tap-dance tests may fail).

## Done
Commit locally on {{BRANCH}} (src/keycodes.mjs, src/model.mjs, src/keymap-write.mjs; message "Tap dance: model, keycodes, writeKeymap and writeRules"). Do not push, do not open a pull request. Then call deliver with the test results.
