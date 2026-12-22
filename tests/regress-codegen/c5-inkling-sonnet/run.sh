#!/usr/bin/env bash
# Configuration 5, the mirror of configuration 1: Inkling coordinates (same five briefs, one session per step), Claude Sonnet writes.
CFG=c5
source "$(dirname "$0")/../common/lib.sh"
begin
source "$HERE/inkling-director.sh"
meta claude_code="$(claude --version | head -1)"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
FOOTER="$ROOT/c5-inkling-sonnet/footer.md"
source "$HERE/claude-steps.sh"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
finish
node "$HERE/sonnet-metrics.mjs" "$RUN"
