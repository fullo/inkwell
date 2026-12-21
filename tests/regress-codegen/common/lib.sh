#!/usr/bin/env bash
# Shared pieces of the run scripts. Source it after setting CFG (c1, c2, c4).
# Environment (defaults for TELETRAN-1):
#   RG_RUNS     where the runs go          F:/Claude-Data/F--GitHub-Inference/regress-codegen/runs
#   RG_SERVE_LOG  Inkwell's stderr log      F:/Claude-Data/F--GitHub-Inference/regress-codegen/server/serve.log
#   RG_INKWELL_BIN  the inkwell.exe used (only for its SHA-256 in meta.json)
#   RG_UPSTREAM Inkwell                     http://127.0.0.1:8085
#   RG_PROXY_PORT the logging proxy         8086
#   RG_LIMIT_S  stop the run after          1800 (30 minutes)
#   RG_STAMP    run id (reuse it to resume: finished runs are skipped)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RG_RUNS=${RG_RUNS:-F:/Claude-Data/F--GitHub-Inference/regress-codegen/runs}
RG_SERVE_LOG=${RG_SERVE_LOG:-F:/Claude-Data/F--GitHub-Inference/regress-codegen/server/serve.log}
RG_INKWELL_BIN=${RG_INKWELL_BIN:-F:/Claude-Data/F--GitHub-Inference/release-0.8.2/bin/inkwell-v0.8.2-x86_64-pc-windows-msvc/inkwell.exe}
RG_UPSTREAM=${RG_UPSTREAM:-http://127.0.0.1:8085}
RG_PROXY_PORT=${RG_PROXY_PORT:-8086}
RG_LIMIT_S=${RG_LIMIT_S:-1800}
RG_STAMP=${RG_STAMP:-$(date -u +%Y%m%d-%H%M)}
RUN="$RG_RUNS/$CFG-$RG_STAMP"
BR="regress/$CFG-$RG_STAMP"
STEPS="a b c d e"
export TMP=${TMP_RG:-F:/Claude-Data/F--GitHub-Inference/tmp}; export TEMP=$TMP TMPDIR=$TMP
mkdir -p "$TMP"

if [ -f "$RUN/metrics.json" ]; then echo "already done: $RUN/metrics.json"; exit 0; fi
mkdir -p "$RUN/steps"

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
T0=$(date +%s)
left() { echo $(( RG_LIMIT_S - ($(date +%s) - T0) )); }

# meta.json: a small JSON object rewritten with node
meta() { node -e 'const fs=require("fs");const f=process.argv[1];const m=fs.existsSync(f)?JSON.parse(fs.readFileSync(f)):{};
	for(const kv of process.argv.slice(2)){const i=kv.indexOf("=");let v=kv.slice(i+1);try{v=JSON.parse(v)}catch{};m[kv.slice(0,i)]=v}
	fs.writeFileSync(f,JSON.stringify(m,null,1))' "$RUN/meta.json" "$@"; }

begin() {
	local health; health=$(curl -s "$RG_UPSTREAM/v1/inkwell/profile" | head -c 2000 || true)
	meta config="$CFG" branch="$BR" start="$(now)" \
		inkwell="$(node -e 'console.log(JSON.stringify({bin:process.argv[1],sha256:process.argv[2]}))' "$RG_INKWELL_BIN" "$(sha256sum "$RG_INKWELL_BIN" | cut -d' ' -f1)")"
	echo "$health" > "$RUN/inkwell-profile.json"
	wc -c < "$RG_SERVE_LOG" > "$RUN/.serve-offset"
	bash "$HERE/prepare.sh" "$RUN" "$BR" > "$RUN/prepare.log" 2>&1
	node "$HERE/proxy.mjs" "$RG_PROXY_PORT" "$RG_UPSTREAM" "$RUN/requests.jsonl" > "$RUN/proxy.log" 2>&1 &
	PROXY_PID=$!
	sleep 1
}

# brief <step> <footer file or empty> -> stdout
brief() { sed "s#{{BRANCH}}#$BR#g" "$ROOT/briefs/$1.md"; if [ -n "${2:-}" ]; then printf '\n'; cat "$2"; fi; }

finish() {
	meta end="$(now)"
	tail -c +$(( $(cat "$RUN/.serve-offset") + 1 )) "$RG_SERVE_LOG" > "$RUN/serve-slice.log" || true
	kill "$PROXY_PID" 2>/dev/null || true
	# CI on the branch head, if the branch was pushed (step e)
	local sha; sha=$(git -C "$RUN/repo" rev-parse HEAD)
	if git -C "$RUN/repo" ls-remote --exit-code origin "refs/heads/$BR" >/dev/null 2>&1; then
		local id="" i
		for i in $(seq 1 30); do
			id=$(gh run list -R fullo/annepro2-configurator --branch "$BR" --json databaseId,headSha -q "[.[]|select(.headSha==\"$sha\")][0].databaseId" 2>/dev/null || true)
			[ -n "$id" ] && break; sleep 20
		done
		if [ -n "$id" ]; then
			timeout 900 gh run watch "$id" -R fullo/annepro2-configurator --interval 30 >/dev/null 2>&1 || true
			gh run view "$id" -R fullo/annepro2-configurator --json databaseId,status,conclusion,url,headSha,jobs > "$RUN/ci.json" || true
		fi
	fi
	node "$HERE/metrics.mjs" "$RUN"
}
