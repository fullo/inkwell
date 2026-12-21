#!/usr/bin/env bash
# Configuration 1: Claude Code non-interactive (claude -p, Claude as the model) coordinates Inkwell with the inkwell
# skill: Inkling writes the code through ask.py (to Inkwell's /v1/messages via the logging proxy), Claude reads,
# tests, fixes the requests. Claude's own edits to code are logged by the skill in interventions.log.
# Uses the PC's Claude Code login. --setting-sources project,local keeps the user's plugins and hooks out.
CFG=c1
source "$(dirname "$0")/../common/lib.sh"
begin
P="$(cd "$(dirname "$0")" && pwd)/plugin"
export INKWELL_URL="http://127.0.0.1:$RG_PROXY_PORT" RG_ASK_LOG="$RUN/ask.jsonl" RG_INTERVENTIONS="$RUN/interventions.log" RG_ASK="$P/skills/inkwell/ask.py"
: > "$RG_INTERVENTIONS"
meta claude_code="$(claude --version | head -1)" claude_model="${RG_CLAUDE_MODEL:-default}"
CLAUDE_ARGS=(--plugin-dir "$P" --setting-sources project,local --strict-mcp-config --permission-mode acceptEdits
	--allowedTools "Bash,Read,Edit,Write,Glob,Grep,Skill" --max-turns 120)
[ -n "${RG_CLAUDE_MODEL:-}" ] && CLAUDE_ARGS+=(--model "$RG_CLAUDE_MODEL")
FOOTER="$(dirname "$0")/footer.md"
source "$(dirname "$0")/../common/claude-steps.sh"
n=$(grep -c . "$RG_INTERVENTIONS" || true)
meta interventions="${n:-0}" intervention_notes="$(node -e 'console.log(JSON.stringify(require("fs").readFileSync(process.argv[1],"utf8").split("\n").filter(Boolean)))' "$RG_INTERVENTIONS")"
finish
