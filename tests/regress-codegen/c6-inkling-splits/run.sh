#!/usr/bin/env bash
# Configuration 6: as 5, but Inkling gets the whole task in one session and splits it itself (task.md, from issue #17).
CFG=c6
source "$(dirname "$0")/../common/lib.sh"
STEPS=all; RG_MAX_TURNS=200
brief() { sed "s#{{BRANCH}}#$BR#g" "$ROOT/c6-inkling-splits/task.md"; printf '\n'; cat "$2"; }
begin
source "$HERE/inkling-director.sh"
meta claude_code="$(claude --version | head -1)"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
FOOTER="$ROOT/c5-inkling-sonnet/footer.md"
source "$HERE/claude-steps.sh"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
finish
node "$HERE/sonnet-metrics.mjs" "$RUN"
