#!/usr/bin/env bash
# Configuration 4: pi + Inkpen + Inkwell, as on 9/12 (modalita.md): one pi session per step, run-pi.mjs with the
# file supervisor (deliver / ask_supervisor), thinking medium, model inkwell/inkling-2-mini-fast.
# Needs: pi 1.7.0 installed globally, the supervisor (RG_SUPERVISOR) and Inkpen: the latest main by default, see inkpen.sh
# (RG_INKPEN_REF=7cb45ec for the one of 9/12). Its version and commit go to meta.json and metrics.json (pi.inkpen).
CFG=c4
source "$(dirname "$0")/../common/lib.sh"
RG_SUPERVISOR=${RG_SUPERVISOR:-F:/claude/supervisor/inkpen-sup/supervisor/run-pi.mjs}
source "$ROOT/c4-pi-inkpen/inkpen.sh"
T0=$(date +%s) # the first npm ci of a new Inkpen is not part of the 30 minutes
PI_AGENT_SRC=${PI_AGENT_SRC:-$HOME/.pi/agent}

begin
# A private pi agent folder, so the user's ~/.pi/agent is not touched: the compaction settings of 9/12
# (reserveTokens 31,130 = 20% of 155,648, keepRecentTokens 8,000) and no extra packages.
AG="$RUN/pi-agent"; mkdir -p "$AG"
for f in auth.json models.json models-store.json; do [ -f "$PI_AGENT_SRC/$f" ] && cp "$PI_AGENT_SRC/$f" "$AG/"; done
cat > "$AG/settings.json" <<'EOF'
{
  "defaultModel": "inkling-2-mini-fast",
  "defaultProvider": "inkwell",
  "compaction": { "modelOverrides": { "inkwell/inkling-2-mini-fast": { "reserveTokens": 31130, "keepRecentTokens": 8000 } } }
}
EOF
export PI_CODING_AGENT_DIR="$(cygpath -w "$AG" 2>/dev/null || echo "$AG")"
export INKPEN_HEAD_SHARE=0.1 INKPEN_LOOP_LOG="$RUN/loops.jsonl" INKWELL_URL="http://127.0.0.1:$RG_PROXY_PORT"
unset INKPEN_SUPERVISOR_ISSUE
PI_VER=$(node -e 'const p=require("path");const r=require("child_process").execSync("npm root -g").toString().trim();console.log(require(p.join(r,"@earendil-works","pi-coding-agent","package.json")).version)')
meta pi="{\"version\":\"$PI_VER\",\"inkpen\":\"$INKPEN_VER\",\"supervisor\":\"$(git -C "$(dirname "$RG_SUPERVISOR")" rev-parse --short HEAD 2>/dev/null || echo n/a)\"}"

TIMED_OUT=false
for s in $STEPS; do
	D="$RUN/steps/$s"; mkdir -p "$D"
	[ -f "$D/step.json" ] && continue
	brief "$s" > "$D/task.md"
	t1=$(now)
	node "$RG_SUPERVISOR" "$D" "$RUN/repo" --inkpen "$RG_INKPEN" --model inkwell/inkling-2-mini-fast --thinking medium \
		> "$D/run-pi.log" 2> "$D/run-pi.err.log" &
	P=$!
	while kill -0 $P 2>/dev/null && [ ! -f "$D/delivery.json" ] && [ "$(left)" -gt 0 ]; do sleep 5; done
	sleep 3; touch "$D/stop"
	for i in $(seq 1 40); do kill -0 $P 2>/dev/null || break; sleep 1; done
	kill $P 2>/dev/null || true
	[ -f "$D/delivery.json" ] || { [ "$(left)" -le 0 ] && TIMED_OUT=true; }
	node -e 'const fs=require("fs");const d=process.argv[1];const st=fs.existsSync(d+"/status.json")?JSON.parse(fs.readFileSync(d+"/status.json")):{};
		fs.writeFileSync(d+"/step.json",JSON.stringify({start:process.argv[2],end:new Date().toISOString().replace(/\.\d+Z/,"Z"),delivered:fs.existsSync(d+"/delivery.json"),...st},null,1))' "$D" "$t1"
	$TIMED_OUT && break
done
meta timed_out=$TIMED_OUT
finish
