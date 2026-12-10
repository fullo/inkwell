#!/usr/bin/env bash
# Check: the same speed tests as llama.sh with the Unsloth build of llama.cpp (b13075), q8_0 only, -ncmoe 2 only, plus the public requests.
# usage: llama.sh <stage> [stage...]   stages: speed speed256 nvfp4 requests resume maxctx niah
set -u
D=/f/claude/v07suite/llamacpp-unsloth; H=/f/claude/v06doc; mkdir -p "$D"; cd "$D"
export TMP='F:\claude\v07suite\tmp' TEMP='F:\claude\v07suite\tmp' TMPDIR='F:\claude\v07suite\tmp'
LS=/f/claude/llama-unsloth-b13075/llama-server.exe; export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
IQ3='F:/GitHub/Inference/models/Inkling-2-Mini-UD-IQ3_XXS.gguf'
NV='F:/GitHub/Inference/models/Inkling-2-Mini-official-NVFP4.gguf'
CORPUS='F:/GitHub/Inference-bench/bench/corpus/llama.cpp'
R=/f/claude/wt-stage/docs/measurements/2026-12-09_v0.7-release
U=http://127.0.0.1:8096; PID=""
log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
now() { date +%s.%N; }
sub() { awk "BEGIN{printf \"%.2f\", $1 - $2}"; }
stop_srv() { [ -n "$PID" ] || return 0; taskkill //F //IM llama-server.exe >/dev/null 2>&1; wait "$PID" 2>/dev/null; PID=""; sleep 5; }
srv() {  # folder/name model kv ctx [extra...]
    local n=$1 m=$2 kv=$3 c=$4; shift 4; mkdir -p "$(dirname "$n")"
    local p v t=0; p=$(tasklist | grep -iE 'ollama|llama-server|inkwell' | cut -d' ' -f1 | tr '\r\n' '  '); v=$(vram)
    [ -n "$p" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; exit 3; }
    echo "cmd: llama-server -m $(basename "$m") -ngl 999 -fa on -ctk $kv -ctv $kv -c $c -np 1 --port 8096 $* vram_before_mib=$v start=$(date -u +%T)" | tee "$n.cmd" >> "$D/run.log"
    "$LS" -m "$m" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$c" -np 1 --port 8096 "$@" > "$n.log" 2>&1 &
    PID=$!
    until curl -sf -o /dev/null $U/health; do sleep 1; t=$((t + 1)); [ $t -gt 600 ] && return 1; kill -0 "$PID" 2>/dev/null || return 1; done
    echo "vram_ready_mib=$(vram)" >> "$n.cmd"
}
spd() { python "$H/ll_speed.py" $U "$CORPUS" "$1" "$2" "$3" "$4" 2>&1 | tee -a "$D/run.log"; }
speed() { for kv in q8_0; do for c in 32768 131072; do srv 0-same-bit-iq3/${kv}_$c "$IQ3" $kv $((c + 1024)) && spd $c 3 0-same-bit-iq3/llama.jsonl $kv; stop_srv; done; done; }
speed256() { srv 3-speed256k/q4_0 "$IQ3" q4_0 263168 && spd 262144 3 3-speed256k/llama.jsonl q4_0; stop_srv; }
nvfp4() { for n in 2; do srv 5b-llama-ncmoe/ncmoe$n "$NV" q8_0 33792 -ncmoe $n && spd 32768 3 5b-llama-ncmoe/llama.jsonl nvfp4_q8_0_ncmoe$n; stop_srv; done; }
requests() {  # the five public requests of K and the chapter of I promessi sposi; NCMOE = fastest value of stage nvfp4
    local n=${NCMOE:?set NCMOE}; srv requests/ncmoe$n "$NV" q8_0 33792 -ncmoe $n &&
    python "$R/public/scripts/replay.py" $U llama-unsloth-b13075-ncmoe$n requests/llama.jsonl 2 "$R"/K/requests/[abdef]-*.json F:/claude/v07pre/P/requests/public-c.json 2>&1 | tee -a "$D/run.log"; stop_srv; }
resume() { local O=6-resume kv; for kv in q8_0 q4_0; do
    local d="$D/$O/slots_$kv" a b r sv; rm -rf "$d"; mkdir -p "$d"
    srv $O/$kv.1 "$IQ3" $kv 140000 --slot-save-path "$(cygpath -m "$d")/" || { log "$kv did not start"; stop_srv; continue; }
    echo "{\"kv\":\"$kv\",\"step\":\"first\",\"r\":$(python "$H/resume_req.py" $U 0)}" | tee -a $O/resume.jsonl
    a=$(now); sv=$(curl -s -X POST "$U/slots/0?action=save" -H 'content-type: application/json' -d '{"filename":"hay.bin"}'); b=$(now)
    echo "{\"kv\":\"$kv\",\"step\":\"save\",\"seconds\":$(sub $b $a),\"reply\":$sv}" | tee -a $O/resume.jsonl; stop_srv
    a=$(now); srv $O/$kv.2 "$IQ3" $kv 140000 --slot-save-path "$(cygpath -m "$d")/"; b=$(now)
    sv=$(curl -s -X POST "$U/slots/0?action=restore" -H 'content-type: application/json' -d '{"filename":"hay.bin"}'); local c; c=$(now); r=$(python "$H/resume_req.py" $U 1)
    echo "{\"kv\":\"$kv\",\"step\":\"restart_restore\",\"start_s\":$(sub $b $a),\"restore_s\":$(sub $c $b),\"reply\":$sv,\"r\":$r}" | tee -a $O/resume.jsonl; stop_srv
    a=$(now); srv $O/$kv.3 "$IQ3" $kv 140000; b=$(now); r=$(python "$H/resume_req.py" $U 1)
    echo "{\"kv\":\"$kv\",\"step\":\"restart_reread\",\"start_s\":$(sub $b $a),\"r\":$r}" | tee -a $O/resume.jsonl; stop_srv; done; }
maxctx() { local x; for x in "q8_0 262144" "q8_0 327680" "q4_0 327680" "q4_0 393216"; do set -- $x
    if srv 8-maxctx/$1_$2 "$IQ3" $1 $2; then
        echo "{\"kv\":\"$1\",\"ctx\":$2,\"started\":true,\"reply\":$(curl -s -m 300 $U/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}')}" | tee -a 8-maxctx/maxctx.jsonl
    else echo "{\"kv\":\"$1\",\"ctx\":$2,\"started\":false}" | tee -a 8-maxctx/maxctx.jsonl; fi; stop_srv; done; }
niah() { local kv; for kv in q8_0 q4_0; do local cx=32768,65536,131072 c=140000; [ $kv = q4_0 ] && { cx=$cx,262144; c=270000; }
    srv 7-niah/$kv "$IQ3" $kv $c && python "$H/niah_both.py" $U "llamacpp-$kv" 7-niah/niah.jsonl $cx 2>&1 | tee -a "$D/run.log"; stop_srv; done; }
"$LS" --version > "$D/llama-version.txt" 2>&1
for s in "$@"; do log "=== $s start"; $s; log "=== $s done"; done
