# Inkling as the coordinator (claude -p with Inkwell behind /v1/messages, as in configuration 2) without edit tools;
# Claude Sonnet writes the code through common/sonnet.mjs. Sourced by c5 and c6 after lib.sh.
export RG_SONNET="$HERE/sonnet.mjs" RG_SONNET_LOG="$RUN/sonnet.jsonl"
export ANTHROPIC_BASE_URL="http://127.0.0.1:$RG_PROXY_PORT" ANTHROPIC_API_KEY=inkwell
export ANTHROPIC_DEFAULT_HAIKU_MODEL=inkling-2-mini-fast ANTHROPIC_DEFAULT_SONNET_MODEL=inkling-2-mini-fast \
	ANTHROPIC_DEFAULT_OPUS_MODEL=inkling-2-mini-fast CLAUDE_CODE_SUBAGENT_MODEL=inkling-2-mini-fast
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1
export BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=900000
unset ANTHROPIC_AUTH_TOKEN
CLAUDE_ARGS=(--bare --model inkling-2-mini-fast --strict-mcp-config --permission-mode acceptEdits --autocompact 130000
	--tools "Bash,Read,Glob,Grep" --allowedTools "Bash,Read,Glob,Grep" --max-turns "${RG_MAX_TURNS:-80}")
