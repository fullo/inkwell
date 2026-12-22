#!/usr/bin/env bash
# Configuration 7, the control of configuration 6: same task.md, same footer, same tools and limits, Claude Sonnet writes as there;
# only the coordinator changes, Claude (the model of configuration 1) instead of Inkling. Inkwell is not used.
# --bare does not work with the PC's Claude Code login: --setting-sources project,local keeps the user's plugins and hooks out.
CFG=c7
source "$(dirname "$0")/../common/lib.sh"
STEPS=all
brief() { sed "s#{{BRANCH}}#$BR#g" "$ROOT/c6-inkling-splits/task.md"; printf '\n'; cat "$2"; }
begin
export RG_SONNET="$HERE/sonnet.mjs" RG_SONNET_LOG="$RUN/sonnet.jsonl" BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=900000
meta claude_code="$(claude --version | head -1)" claude_model="${RG_CLAUDE_MODEL:=claude-opus-5-5}"
CLAUDE_ARGS=(--model "$RG_CLAUDE_MODEL" --setting-sources project,local --strict-mcp-config --permission-mode acceptEdits
	--tools "Bash,Read,Glob,Grep" --allowedTools "Bash,Read,Glob,Grep" --max-turns 200)
(cd "$RUN/repo" && node "$RG_SONNET" --check)
FOOTER="$ROOT/c5-inkling-sonnet/footer.md"
source "$HERE/claude-steps.sh"
(cd "$RUN/repo" && node "$RG_SONNET" --check)
finish
node "$HERE/sonnet-metrics.mjs" "$RUN"
