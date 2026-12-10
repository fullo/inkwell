#!/usr/bin/env bash
# Second part of the suite: run.sh with only IQ2 left in stage 4 (the first part stopped on 2026-12-09 at 21:27 when the app that had started it restarted).
# stage 0 added, llama.cpp (5) and the card checks (9) not repeated.
# One heavy GPU process at a time. usage: run.sh <stage> [stage...]   stages: 0 1 2 3 4 6 7 8 10 11
set -u
D=/f/claude/v07suite
H=/f/claude/v06doc   # helper scripts and haystack texts of v0.6, unchanged
cd "$D"
export TMP='F:\claude\v07suite\tmp' TEMP='F:\claude\v07suite\tmp' TMPDIR='F:\claude\v07suite\tmp'
INK='F:\claude\b-stage\release\inkwell.exe'
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'   # revision 8078d14, sha256 fd9cceda...
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
BENCH='F:\GitHub\Inference-bench'
CORPUS='F:\GitHub\Inference-bench\bench\corpus\llama.cpp'
export INKWELL_CORPUS="$CORPUS"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
# before every measurement: no other inkwell / llama-server / Ollama, and little VRAM held by other programs
guard() {
    local p; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    local v; v=$(vram)
    log "guard[$1]: VRAM used by others ${v} MiB; other engines: ${p:-none}"
    if [ -n "$p" ]; then log "STOP: another engine is running ($p)"; exit 3; fi
    if [ "$v" -gt 2600 ]; then log "STOP: other programs hold ${v} MiB of VRAM"; nvidia-smi >> "$D/run.log"; exit 3; fi
    echo "$v"
}
envjson() {  # dir label
    mkdir -p "$1"
    local v; v=$(vram)
    printf '{"inkwell_branch":"perf/stage-experts","inkwell_commit":"f4d8d767a1c51cd88a21728ee10c758fcbdb37e1","binary":"F:/claude/b-stage/release/inkwell.exe","binary_md5":"%s","gpu":"%s","vram_used_by_others_mib":%s,"other_compute_apps":"%s","iq3_sha256":"fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","date":"%s","measure":"%s"}\n' \
        "$(md5sum /f/claude/b-stage/release/inkwell.exe | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" \
        "$v" "$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | grep -v 'N/A' | tr '\r\n' ';;')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"
}
bps() {  # bench.ps1 args...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Set-Location '$BENCH'; .\bench\bench.ps1 $*"
}

PID=""
stop_srv() {
    [ -n "$PID" ] || return 0
    local w; w=$(cat /proc/$PID/winpid 2>/dev/null)
    kill "$PID" 2>/dev/null; sleep 2
    [ -n "$w" ] && taskkill //F //PID "$w" >/dev/null 2>&1
    wait "$PID" 2>/dev/null; PID=""; sleep 3
}
wait_up() {  # url timeout
    local t=0
    until curl -sf -o /dev/null "$1/v1/models"; do sleep 1; t=$((t + 1)); [ $t -gt "$2" ] && return 1; kill -0 "$PID" 2>/dev/null || return 1; done
}
ink_srv() {  # kv ctx logfile [extra...]
    local kv=$1 ctx=$2 lf=$3; shift 3
    "$INK" serve --model "$IQ3" --mode fast --kv "$kv" --ctx "$ctx" --port 8095 "$@" > "$lf" 2>&1 &
    PID=$!; wait_up http://127.0.0.1:8095 600
}

s0() {  # speed of the fast mode at 32K and 128K
    local O=$D/0-same-bit-iq3; guard "speed iq3" >/dev/null; envjson "$O" "speed iq3"
    log "speed iq3"
    bps speed -Model "'$IQ3'" -Inkwell "'$INK'" -Kvs "'q8 mix q4'" -Ctxs "'32768 131072'" -Repeat 3 -Out "'$(cygpath -w "$O")'" > "$O/run.log" 2>&1
    cat "$O/speed.jsonl" | tee -a "$D/run.log"
    mv "$O/env.json" "$O/env.bench.json"; envjson "$O" "speed iq3 (written after the runs)"
}

s1() {  # quality + noise
    local O=$D/1-quality
    for m in "iq3:$IQ3" "iq2:$IQ2" "nvfp4:$NV"; do
        local n=${m%%:*} f=${m#*:}
        guard "quality $n" >/dev/null; envjson "$O/$n" "quality $n"
        log "quality $n"
        bps quality -Model "'$f'" -Inkwell "'$INK'" -Kvs "'f16 q8 mix q4'" -Out "'$(cygpath -w "$O/$n")'" > "$O/$n/run.log" 2>&1
        cat "$O/$n/quality.jsonl" | tee -a "$D/run.log"
    done
    guard "noise" >/dev/null; envjson "$O/noise_iq3" "noise iq3 q4"
    log "noise iq3"
    bps noise -Model "'$IQ3'" -Inkwell "'$INK'" -Noise 3 -NoiseKv q4 -Out "'$(cygpath -w "$O/noise_iq3")'" > "$O/noise_iq3/run.log" 2>&1
    cat "$O/noise_iq3/noise.jsonl" | tee -a "$D/run.log"
}

s2() {  # KV cost at long context, IQ3
    local O=$D/2-kvcost N=49152
    guard kvcost >/dev/null; envjson "$O" "kv cost IQ3 $N"
    cd "$BENCH"
    log "kvcost f16 save ($N)"
    "$INK" ppl --model "$IQ3" --corpus bench/corpus/llama.cpp --n $N --kv f16 --save "F:\\claude\\v07suite\\2-kvcost\\ref_iq3_f16_$N.bin" > "$O/f16.log" 2>&1
    for kv in q8 mix q4 q4 q4; do
        local i=1; while [ -e "$O/$kv.$i.log" ]; do i=$((i + 1)); done
        log "kvcost $kv run $i"
        "$INK" ppl --model "$IQ3" --corpus bench/corpus/llama.cpp --n $N --kv $kv --ref "F:\\claude\\v07suite\\2-kvcost\\ref_iq3_f16_$N.bin" > "$O/$kv.$i.log" 2>&1
        grep -h "reference" "$O/$kv.$i.log" | tee -a "$D/run.log"
    done
    cd "$D"
}

s3() {  # speed at 256K, IQ3
    local O=$D/3-speed256k; mkdir -p "$O"
    envjson "$O" "matrix 262144 IQ3"
    cd "$BENCH"
    for kv in q8 mix q4; do for r in 1 2 3; do
        guard "256K $kv $r" >/dev/null
        local line; line=$("$INK" matrix "$IQ3" $kv 262144 "iq3_$kv" 2>>"$O/matrix.err" | grep '^{') || line="{\"kv\":\"$kv\",\"error\":true}"
        echo "${line%\}},\"run\":$r}" | tee -a "$O/runs.jsonl" >> "$D/run.log"
    done; done
    cd "$D"
}

s4() {  # speed of the precise and ultra-fast modes
    local O=$D/4-speed-modes
    for m in "iq2:$IQ2"; do
        local n=${m%%:*} f=${m#*:}
        guard "speed $n" >/dev/null; envjson "$O/$n" "speed $n"
        log "speed $n"
        bps speed -Model "'$f'" -Inkwell "'$INK'" -Kvs "'mix q8'" -Ctxs "'32768 131072'" -Repeat 3 -Out "'$(cygpath -w "$O/$n")'" > "$O/$n/run.log" 2>&1
        cat "$O/$n/speed.jsonl" | tee -a "$D/run.log"
        mv "$O/$n/env.json" "$O/$n/env.bench.json"; envjson "$O/$n" "speed $n (written after the runs)"
    done
}

s6() {  # resume after a restart at 128K
    local O=$D/6-resume; mkdir -p "$O"
    envjson "$O" "resume 128K IQ3"
    for kv in q8 q4; do
        local d="$O/kvcache_$kv"; rm -rf "$d"
        guard "resume $kv" >/dev/null
        log "resume $kv first request"
        ink_srv $kv 140000 "$O/ink_$kv.1.log" --kv-cache-dir "$d" || { log "inkwell $kv did not start"; stop_srv; continue; }
        echo "{\"kv\":\"$kv\",\"step\":\"first\",\"r\":$(python "$H/resume_req.py" http://127.0.0.1:8095 0)}" | tee -a "$O/resume.jsonl" >> "$D/run.log"
        sleep 20; stop_srv
        local t0; t0=$(date +%s.%N)
        ink_srv $kv 140000 "$O/ink_$kv.2.log" --kv-cache-dir "$d"
        local t1; t1=$(date +%s.%N)
        local r; r=$(python "$H/resume_req.py" http://127.0.0.1:8095 1)
        echo "{\"kv\":\"$kv\",\"step\":\"after_restart\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"cache_bytes\":$(du -sb "$d" | cut -f1),\"r\":$r}" | tee -a "$O/resume.jsonl" >> "$D/run.log"
        stop_srv
    done
}

s7() {  # needle in a haystack, through the server (same texts and requests as on 2026-12-04)
    local O=$D/7-niah; mkdir -p "$O"
    envjson "$O" "niah IQ3"
    for kv in q8 q4; do
        local cx="32768,65536,131072" c=140000
        [ $kv = q4 ] && { cx="32768,65536,131072,262144"; c=270000; }
        guard "niah $kv" >/dev/null
        log "niah $kv ($cx)"
        ink_srv $kv $c "$O/ink_$kv.log" --kv-cache-gb 0 && python "$H/niah_both.py" http://127.0.0.1:8095 "inkwell-$kv" "$O/niah.jsonl" "$cx" >> "$O/niah_run.log" 2>&1
        stop_srv
    done
}

s8() {  # largest context with every layer on the GPU
    local O=$D/8-maxctx; mkdir -p "$O"
    envjson "$O" "max context IQ3"
    for kv in q4 q8; do for ctx in 327680 393216; do
        guard "maxctx $kv $ctx" >/dev/null
        log "maxctx $kv $ctx"
        if ink_srv $kv $ctx "$O/ink_${kv}_$ctx.log" --kv-cache-gb 0; then
            local g; g=$(curl -s http://127.0.0.1:8095/v1/chat/completions -H 'content-type: application/json' -d '{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}')
            echo "{\"kv\":\"$kv\",\"ctx\":$ctx,\"started\":true,\"reply\":$g}" >> "$O/maxctx.jsonl"
        else
            echo "{\"kv\":\"$kv\",\"ctx\":$ctx,\"started\":false}" >> "$O/maxctx.jsonl"
        fi
        stop_srv
    done; done
}

s10() {  # cost of an open teaching console on generation
    local O=$D/10-console; mkdir -p "$O"
    envjson "$O" "console cost IQ3"
    guard console >/dev/null
    log "console cost"
    ink_srv mix 32768 "$O/ink.log" --kv-cache-gb 0 && python "$H/console_cost.py" http://127.0.0.1:8095 "$O/console.jsonl" 3 >> "$O/console_run.log" 2>&1
    stop_srv
}

s11() {  # speed with the largest context full, IQ3 q4
    local O=$D/11-speed393k; mkdir -p "$O"
    envjson "$O" "matrix 393216 IQ3 q4"
    cd "$BENCH"
    for r in 1 2 3; do
        guard "393K q4 $r" >/dev/null
        local line; line=$("$INK" matrix "$IQ3" q4 393216 iq3_q4 2>>"$O/matrix.err" | grep '^{') || line='{"kv":"q4","error":true}'
        echo "${line%\}},\"run\":$r}" | tee -a "$O/runs.jsonl" >> "$D/run.log"
    done
    cd "$D"
}

for s in "$@"; do log "=== stage $s start"; s$s; log "=== stage $s done"; done
