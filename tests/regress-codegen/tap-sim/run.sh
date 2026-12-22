#!/usr/bin/env bash
# run.sh <keymap.c>...: presses the tap dance keys of generated keymaps on the PC, without a keyboard (needs gcc and curl).
# The tap dance code is QMK's own process_tap_dance.c (downloaded at a fixed commit); stub/ and sim.c stand in for the
# rest of QMK (modifiers, reports, clock). keymap.c comes from: node scripts/export.mjs test/fixtures/custom.json <out>/keymap.c
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
QMK=8994cbebf5
for f in process_tap_dance.c process_tap_dance.h; do
	curl -fsS "https://raw.githubusercontent.com/qmk/qmk_firmware/$QMK/quantum/process_keycode/$f" -o "$W/$f"
done
for k in "$@"; do
	echo "##### $k"
	sed -n '/^enum .*LSFT_PAREN/,/PROGMEM keymaps/p' "$k" | sed '$d' > "$W/gen.h"
	gcc -w -I"$HERE/stub" -I"$W" -DGEN='"gen.h"' -o "$W/sim" "$HERE/sim.c" "$W/process_tap_dance.c"
	"$W/sim"
done
