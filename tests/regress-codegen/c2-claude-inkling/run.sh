#!/usr/bin/env bash
# Configuration 2: Claude Code non-interactive (claude -p) with Inkling as its model: ANTHROPIC_BASE_URL points to
# Inkwell's /v1/messages (through the logging proxy, which forwards to 127.0.0.1:8085 unchanged).
# --bare: no hooks, plugins, CLAUDE.md or auto-memory of this PC, so the prompt is Claude Code's own and the brief.
CFG=c2
source "$(dirname "$0")/../common/lib.sh"
begin
export ANTHROPIC_BASE_URL="http://127.0.0.1:$RG_PROXY_PORT" ANTHROPIC_API_KEY=inkwell
export ANTHROPIC_DEFAULT_HAIKU_MODEL=inkling-2-mini-fast ANTHROPIC_DEFAULT_SONNET_MODEL=inkling-2-mini-fast \
	ANTHROPIC_DEFAULT_OPUS_MODEL=inkling-2-mini-fast CLAUDE_CODE_SUBAGENT_MODEL=inkling-2-mini-fast
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1
unset ANTHROPIC_AUTH_TOKEN
meta claude_code="$(claude --version | head -1)"
CLAUDE_ARGS=(--bare --model inkling-2-mini-fast --strict-mcp-config --permission-mode acceptEdits
	--allowedTools "Bash,Read,Edit,Write,Glob,Grep" --max-turns 80)
FOOTER="$(dirname "$0")/footer.md"
source "$(dirname "$0")/../common/claude-steps.sh"
finish
