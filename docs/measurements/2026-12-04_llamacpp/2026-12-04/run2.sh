#!/usr/bin/env bash
# Same-bit comparison Inkwell vs llama.cpp (KV q8 vs q8_0, q4 vs q4_0). Results in F:\claude\perf\samebit.
# usage: run.sh [speed|niah|resume|maxctx|all]
set -u
S=/f/claude/perf/samebit
cd "$S"
export TMP='F:\claude\perf\tmp' TEMP='F:\claude\perf\tmp'
export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"   # CUDA for llama.cpp
INK=/f/claude/b-bench/release/inkwell.exe
LB=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-bench.exe
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
M='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'
export INKWELL_CORPUS='F:\GitHub\Inference-bench\bench\corpus\llama.cpp'
sub() { awk "BEGIN{printf \"%.2f\", $1 - $2}"; }
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$S/run.log"; }
others() { tasklist 2>/dev/null | grep -ciE 'llama-server|ollama'; }

PID=""
stop_srv() {
    [ -n "$PID" ] || return 0
    local w; w=$(cat /proc/$PID/winpid 2>/dev/null)
    kill "$PID" 2>/dev/null; sleep 2
    [ -n "$w" ] && taskkill //F //PID "$w" >/dev/null 2>&1
    wait "$PID" 2>/dev/null; PID=""; sleep 3
}
wait_up() {  # url, timeout s
    local t=0
    # -f: a server still loading the model answers 503, which is not ready
    until curl -sf -o /dev/null "$1/v1/models"; do sleep 2; t=$((t + 2)); [ $t -gt "$2" ] && return 1; kill -0 "$PID" 2>/dev/null || return 1; done
}
ink_srv() {  # kv ctx logfile [extra args...]
    local kv=$1 ctx=$2 lf=$3; shift 3
    "$INK" serve --model "$M" --mode fast --kv "$kv" --ctx "$ctx" --port 8095 "$@" > "$lf" 2>&1 &
    PID=$!; wait_up http://127.0.0.1:8095 600
}
ll_srv() {  # kv ctx logfile [extra args...]
    local kv=$1 ctx=$2 lf=$3; shift 3
    "$LS" -m "$M" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$ctx" -np 1 --port 8096 "$@" > "$lf" 2>&1 &
    PID=$!; wait_up http://127.0.0.1:8096 600
}

speed() {
    log "speed: inkwell"
    for kv in q8 q4; do for ctx in 32768 131072 262144; do for r in 1 2; do
        local b=$(others)
        local line; line=$("$INK" matrix "$M" "$kv" "$ctx" "ink_$kv" 2>>"$S/speed_ink.err" | grep '^{') || line="{\"kv\":\"$kv\",\"ctx\":$ctx,\"error\":true}"
        echo "${line%\}},\"run\":$r,\"other\":$((b + $(others)))}" >> "$S/speed_inkwell.jsonl"
    done; done; done
    log "speed: llama.cpp"
    for kv in q8_0 q4_0; do for ctx in 32768 131072 262144; do
        if [ "$kv" = q8_0 ] && [ "$ctx" = 262144 ]; then
            echo "{\"kv\":\"$kv\",\"ctx\":$ctx,\"skipped\":\"prompt reading at 256K with q8_0 KV runs at about 60 tok/s: over an hour per run\"}" >> "$S/speed_llama.jsonl"; continue
        fi
        "$LB" -m "$M" -ngl 999 -fa on -ctk $kv -ctv $kv -ub 512 -b 2048 -p "$ctx" -n 0 -r 2 -o jsonl 2>>"$S/speed_llama.err" | sed "s/^{/{\"kind\":\"prompt\",\"kv\":\"$kv\",\"ctx\":$ctx,/" >> "$S/speed_llama.jsonl"
        "$LB" -m "$M" -ngl 999 -fa on -ctk $kv -ctv $kv -ub 512 -b 2048 -p 0 -n 128 -d "$ctx" -r 2 -o jsonl 2>>"$S/speed_llama.err" | sed "s/^{/{\"kind\":\"gen\",\"kv\":\"$kv\",\"ctx\":$ctx,/" >> "$S/speed_llama.jsonl"
    done; done
}

niah() {
    for kv in; do
        local cx="32768,65536,131072" c=140000
        [ $kv = q4 ] && { cx="32768,65536,131072,262144"; c=270000; }
        log "niah: inkwell $kv ($cx)"
        ink_srv $kv $c "$S/niah_ink_$kv.log" --kv-cache-gb 0 && python niah_both.py http://127.0.0.1:8095 "inkwell-$kv" "$S/niah.jsonl" "$cx" >> "$S/niah_run.log" 2>&1
        stop_srv
    done
    for kv in q8_0 q4_0; do
        local cx="32768,65536,131072" c=140000
        [ $kv = q4_0 ] && { cx="32768,65536,131072,262144"; c=270000; }
        log "niah: llama.cpp $kv ($cx)"
        ll_srv $kv $c "$S/niah_ll_$kv.log" && python niah_both.py http://127.0.0.1:8096 "llamacpp-$kv" "$S/niah.jsonl" "$cx" >> "$S/niah_run.log" 2>&1
        stop_srv
    done
}

t_req() {  # url q -> json line with seconds
    python resume_req.py "$1" "$2"
}
resume() {
    for kv in; do
        local d="$S/kvcache_$kv"; rm -rf "$d"
        log "resume: inkwell $kv first request"
        ink_srv $kv 140000 "$S/resume_ink_$kv.1.log" --kv-cache-dir "$d" || { log "inkwell $kv did not start"; stop_srv; continue; }
        echo "{\"engine\":\"inkwell\",\"kv\":\"$kv\",\"step\":\"first\",\"r\":$(t_req http://127.0.0.1:8095 0)}" >> "$S/resume.jsonl"
        sleep 20; stop_srv
        local t0=$(date +%s.%N)
        ink_srv $kv 140000 "$S/resume_ink_$kv.2.log" --kv-cache-dir "$d"
        local t1=$(date +%s.%N)
        local r; r=$(t_req http://127.0.0.1:8095 1)
        echo "{\"engine\":\"inkwell\",\"kv\":\"$kv\",\"step\":\"after_restart\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"cache_bytes\":$(du -sb "$d" | cut -f1),\"r\":$r}" >> "$S/resume.jsonl"
        stop_srv
    done
    for kv in q8_0 q4_0; do
        local d="$S/slots_$kv"; rm -rf "$d"; mkdir -p "$d"
        log "resume: llama.cpp $kv first request + save"
        ll_srv $kv 140000 "$S/resume_ll_$kv.1.log" --slot-save-path "$d/" || { log "llama $kv did not start"; stop_srv; continue; }
        echo "{\"engine\":\"llama.cpp\",\"kv\":\"$kv\",\"step\":\"first\",\"r\":$(t_req http://127.0.0.1:8096 0)}" >> "$S/resume.jsonl"
        local a=$(date +%s.%N)
        local sv; sv=$(curl -s -X POST "http://127.0.0.1:8096/slots/0?action=save" -H 'content-type: application/json' -d '{"filename":"hay.bin"}')
        local b=$(date +%s.%N)
        echo "{\"engine\":\"llama.cpp\",\"kv\":\"$kv\",\"step\":\"save\",\"seconds\":$(awk "BEGIN{printf \"%.2f\", $b - $a}"),\"bytes\":$(stat -c %s "$d/hay.bin" 2>/dev/null || echo null),\"reply\":$sv}" >> "$S/resume.jsonl"
        stop_srv
        # restart with restore
        local t0=$(date +%s.%N)
        ll_srv $kv 140000 "$S/resume_ll_$kv.2.log" --slot-save-path "$d/"
        local t1=$(date +%s.%N)
        local rs; rs=$(curl -s -X POST "http://127.0.0.1:8096/slots/0?action=restore" -H 'content-type: application/json' -d '{"filename":"hay.bin"}')
        local t2=$(date +%s.%N)
        local r; r=$(t_req http://127.0.0.1:8096 1)
        echo "{\"engine\":\"llama.cpp\",\"kv\":\"$kv\",\"step\":\"restart_restore\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"restore_s\":$(awk "BEGIN{printf \"%.2f\", $t2 - $t1}"),\"restore_reply\":$rs,\"r\":$r}" >> "$S/resume.jsonl"
        stop_srv
        # restart without restore: full re-read
        t0=$(date +%s.%N)
        ll_srv $kv 140000 "$S/resume_ll_$kv.3.log"
        t1=$(date +%s.%N)
        r=$(t_req http://127.0.0.1:8096 1)
        echo "{\"engine\":\"llama.cpp\",\"kv\":\"$kv\",\"step\":\"restart_reread\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"r\":$r}" >> "$S/resume.jsonl"
        stop_srv
    done
}

maxctx() {
    for kv in; do for ctx in 327680 393216; do
        log "maxctx: inkwell $kv $ctx"
        if ink_srv $kv $ctx "$S/max_ink_${kv}_$ctx.log" --kv-cache-gb 0; then
            local g; g=$(curl -s http://127.0.0.1:8095/v1/chat/completions -H 'content-type: application/json' -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}')
            echo "{\"engine\":\"inkwell\",\"kv\":\"$kv\",\"ctx\":$ctx,\"started\":true,\"reply\":$g}" >> "$S/maxctx.jsonl"
        else
            echo "{\"engine\":\"inkwell\",\"kv\":\"$kv\",\"ctx\":$ctx,\"started\":false}" >> "$S/maxctx.jsonl"
        fi
        stop_srv
    done; done
    for x in "q8_0 262144" "q8_0 327680"; do set -- $x
        log "maxctx: llama.cpp $1 $2"
        if ll_srv $1 $2 "$S/max_ll_$1_$2.log"; then
            local g; g=$(curl -s http://127.0.0.1:8096/v1/chat/completions -H 'content-type: application/json' -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}')
            echo "{\"engine\":\"llama.cpp\",\"kv\":\"$1\",\"ctx\":$2,\"started\":true,\"reply\":$g}" >> "$S/maxctx.jsonl"
        else
            echo "{\"engine\":\"llama.cpp\",\"kv\":\"$1\",\"ctx\":$2,\"started\":false}" >> "$S/maxctx.jsonl"
        fi
        stop_srv
    done
}

case "${1:-all}" in
    speed) speed ;; niah) niah ;; resume) resume ;; maxctx) maxctx ;;
    all) speed; niah; resume; maxctx ;;
esac
log "done2 ${1:-all}"
