#!/usr/bin/env bash
# Runs the five steps with claude -p, one non-interactive session per step (like one pi session per step).
# Called by c1 and c2 after lib.sh's begin; uses CLAUDE_ARGS (array) and FOOTER (file appended to each brief).
TIMED_OUT=false
for s in $STEPS; do
	D="$RUN/steps/$s"; mkdir -p "$D"
	[ -f "$D/step.json" ] && continue
	brief "$s" "$FOOTER" > "$D/task.md"
	t1=$(now); lim=$(left); export RG_STEP=$s
	[ "$lim" -le 0 ] && { TIMED_OUT=true; break; }
	set +e
	( cd "$RUN/repo" && timeout "$lim" claude -p "$(cat "$D/task.md")" --output-format stream-json --verbose \
		"${CLAUDE_ARGS[@]}" > "$D/claude.jsonl" 2> "$D/claude.err.log" )
	rc=$?
	set -e
	[ $rc -eq 124 ] && TIMED_OUT=true
	node -e 'const fs=require("fs");const [d,t1,rc]=process.argv.slice(1);let r=null;
		for(const l of fs.readFileSync(d+"/claude.jsonl","utf8").split("\n")){try{const o=JSON.parse(l);if(o.type==="result")r=o}catch{}}
		fs.writeFileSync(d+"/step.json",JSON.stringify({start:t1,end:new Date().toISOString().replace(/\.\d+Z/,"Z"),exit:+rc,
		  delivered:!!r&&!r.is_error,turns:r?.num_turns??null,result:(r?.result??"").slice(0,4000)},null,1))' "$D" "$t1" "$rc"
	$TIMED_OUT && break
done
meta timed_out=$TIMED_OUT
