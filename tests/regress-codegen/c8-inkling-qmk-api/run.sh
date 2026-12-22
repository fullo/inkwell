#!/usr/bin/env bash
# Configuration 8: configuration 6 plus one thing, the real lines of the QMK tap dance API (qmk-api.md) at the end of task.md.
CFG=c8
source "$(dirname "$0")/../common/lib.sh"
STEPS=all; RG_MAX_TURNS=200
brief() { sed "s#{{BRANCH}}#$BR#g" "$ROOT/c6-inkling-splits/task.md" "$ROOT/c8-inkling-qmk-api/qmk-api.md"; printf '\n'; cat "$2"; }
begin
source "$HERE/inkling-director.sh"
meta claude_code="$(claude --version | head -1)"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
FOOTER="$ROOT/c5-inkling-sonnet/footer.md"
source "$HERE/claude-steps.sh"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
finish
node "$HERE/sonnet-metrics.mjs" "$RUN"
