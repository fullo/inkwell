#!/usr/bin/env bash
# Release measurements of the expert cache managed by the GPU (main a03ef48): every CUDA number of the README again,
# Inkwell against the newest public llama.cpp builds. Reuses the scripts of ../2026-12-09_v0.7-release (suite, llamacpp,
# K, public) and the alternation / PAUSE logic of ../2026-12-12_expert-lru/scripts/queue.sh.
#
# Rules: one heavy GPU process at a time (guard() stops if another inkwell / llama-server / Ollama runs or if other
# programs hold more than 2,600 MiB of VRAM); every run is its own file and a run already done is skipped, so the
# script can be stopped and started again; `touch $D/PAUSE` stops it before the next run; engines alternate and the
# order rotates every repeat.
#
# usage: readme081.sh [stage...]  (default: all, in order)
#   versions  scan  A  B  C256q8  C  ppl  noise  kvcost  niah  niah7b  niah_precise  niah_llama
#   resume  resume_llama  maxctx  maxctx_llama  console  s393k  modes  precise1a  publong  ctxauto
#   p1 = versions scan A B C256q8 ppl niah niah7b      p2 = the rest      all = p1 p2
set -u
D=/f/Claude-Data/F--GitHub-Inference/rel081/readme/raw
V7=/f/Claude-Data/F--GitHub-Inference/inkwell-rel/docs/measurements/2026-12-09_v0.7-release
H=/f/claude/v06doc                       # helper scripts and haystack texts of v0.6/0.7, unchanged (texts/hay_*.txt)
PY=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
TORCHLIB=/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib   # CUDA 13 runtime for the Unsloth build
INK='F:\claude\b-rel081\release\inkwell.exe'        # v0.8.1 (e82711e source)
LO=/f/claude/llama-b13171/bin/llama-server.exe        # ggml-org/llama.cpp b13171 (88405c1), newest official build
LU=/f/claude/llama-unsloth-b13146/llama-server.exe    # unslothai/llama.cpp b13146-mix-b2e591c (963971f), newest Unsloth build
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'   # 8078d14, fd9cceda...
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'   # 8078d14, 2f953a44...
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf' # aab292a2...
C='F:\Claude-Data\F--GitHub-Inference\bench-corpus'                # llama.cpp v1.1.0 corpus + ref_q8xl_32k.bin
CORPUS="$C\\llama.cpp"; REF="$C\\ref_q8xl_32k.bin"
export INKWELL_CORPUS="$CORPUS"
export TMP='F:\Claude-Data\F--GitHub-Inference\rel081\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\rel081\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\rel081\tmp'
NCMOE_LO=${NCMOE_LO:-}; NCMOE_LU=${NCMOE_LU:-}   # empty = take the value chosen by stage scan
mkdir -p "$D"; cd "$D"
U=http://127.0.0.1:8096; UI=http://127.0.0.1:8095; PID=""

log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
guard() {
    [ -e "$D/PAUSE" ] && { log "PAUSE file: stopping"; exit 4; }
    local p v; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    v=$(vram)
    [ -n "$p" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; nvidia-smi >> "$D/run.log"; exit 3; }
    echo "$v"
}
envjson() {  # dir label
    mkdir -p "$1"; [ -e "$1/env.json" ] && return 0
    printf '{"inkwell_branch":"main","inkwell_commit":"v0.8.1 e82711e","binary":"F:/claude/b-rel081/release/inkwell.exe","binary_md5":"%s","llama_official":"b13171 88405c1afe4557e6e90e078650d94d61a3a568aa","llama_unsloth":"b13146-mix-b2e591c 963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a","gpu":"%s","vram_used_mib_before":%s,"other_compute_apps":"%s","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","date":"%s","measure":"%s"}\n' \
        "$(md5sum /f/claude/b-rel081/release/inkwell.exe | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" \
        "$(vram)" "$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\r\n' ';;')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"
}
rot() {  # rot <r> items... : the items rotated by r-1 (alternation of the engines)
    local r=$1; shift; local a=("$@") n=$# i out=""
    for ((i = 0; i < n; i++)); do out="$out ${a[$(((i + r - 1) % n))]}"; done; echo $out
}
stop_srv() {
    [ -n "$PID" ] || return 0
    [ -n "$WPID" ] && taskkill //F //PID "$WPID" >/dev/null 2>&1
    wait "$PID" 2>/dev/null; PID=""; WPID=""; sleep 5
}
up() {  # url timeout path
    local t=0
    until curl -sf -o /dev/null "$1$3"; do sleep 1; t=$((t + 1)); [ $t -gt "$2" ] && return 1; kill -0 "$PID" 2>/dev/null || return 1; done
}
lsrv() {  # lsrv <lo|lu> <file prefix> <model> <kv> <ctx> [extra...]: llama-server on port 8096
    local b=$1 n=$2 m=$3 kv=$4 c=$5; shift 5; mkdir -p "$(dirname "$n")"
    local bin=$LO; [ $b = lu ] && bin=$LU
    local v; v=$(guard) || exit $?
    echo "cmd: $b llama-server -m $(basename "$m") -ngl 999 -fa on -ctk $kv -ctv $kv -c $c -np 1 --port 8096 $* vram_before_mib=$v start=$(date -u +%T)" > "$n.cmd"
    if [ $b = lu ]; then PATH="$TORCHLIB:$PATH" "$bin" -m "$m" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$c" -np 1 --port 8096 "$@" > "$n.log" 2>&1 &
    else "$bin" -m "$m" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$c" -np 1 --port 8096 "$@" > "$n.log" 2>&1 & fi
    PID=$!
    up $U 900 /health || { echo "NOT STARTED" >> "$n.cmd"; stop_srv; return 1; }
    echo "vram_ready_mib=$(vram)" >> "$n.cmd"
}
isrv() {  # isrv <file prefix> [ENV=..] -- <serve args>: inkwell serve on port 8095
    local n=$1; shift; local envs=(X=1); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    mkdir -p "$(dirname "$n")"; local v; v=$(guard) || exit $?
    echo "cmd: ${envs[*]:1} inkwell.exe serve $* vram_before_mib=$v start=$(date -u +%T)" > "$n.cmd"
    (cd /f/Claude-Data/F--GitHub-Inference/rel081/readme/wd && env "${envs[@]}" "$INK" serve "$@" > "$D/$n.log" 2>&1) &
    PID=$!
    sleep 2; WPID=$(tasklist //FI "IMAGENAME eq inkwell.exe" //FO CSV //NH | grep -i inkwell | head -1 | cut -d'"' -f4)
    up $UI 900 /v1/models || { echo "NOT STARTED" >> "$n.cmd"; stop_srv; return 1; }
    echo "vram_ready_mib=$(vram)" >> "$n.cmd"
}
imatrix() {  # imatrix <out.json> <model> <kv> <ctx> [ENV=..]: one `inkwell matrix` run, prompt fills the context, 128 steps
    local f=$1 m=$2 kv=$3 c=$4; shift 4; [ -e "$f" ] && return 0
    mkdir -p "$(dirname "$f")"; local v; v=$(guard) || exit $?
    log "matrix $(basename "$f") vram_before=$v"
    (cd /f/Claude-Data/F--GitHub-Inference/rel081/readme/wd && env X=1 "$@" "$INK" matrix "$m" $kv $c "$(basename "${f%.json}")" 2> "${f%.json}.err" | grep '^{' > "$f.tmp") && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"
    echo "{\"vram_before_mib\":$v}" >> "${f%.json}.err"; cat "$f" 2>/dev/null | tee -a "$D/run.log"
}
lspeed() {  # lspeed <out.json> <lo|lu> <model> <kv> <ctx> [extra...]: one llama-server run of ll_speed.py at <ctx> (server ctx +1024)
    local f=$1 b=$2 m=$3 kv=$4 c=$5; shift 5; [ -e "$f" ] && return 0
    log "llama $b $(basename "$f")"
    lsrv $b "${f%.json}" "$m" $kv $((c + 1024)) "$@" && "$PY" "$H/ll_speed.py" $U "$CORPUS" $c 1 "$f.tmp" "${b}_${kv}_$c" >> "$D/run.log" 2>&1 && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"
    stop_srv; cat "$f" 2>/dev/null | tee -a "$D/run.log"
}
ncmoe() {  # ncmoe <lo|lu>: the -ncmoe value used for the precise file (fastest generation in stage scan)
    local v; [ $1 = lo ] && v=$NCMOE_LO || v=$NCMOE_LU
    [ -n "$v" ] && { echo $v; return; }
    [ -e "$D/scan/best_$1.txt" ] && { cat "$D/scan/best_$1.txt"; return; }
    echo 2
}


WPID=""
mkdir -p "$D" /f/Claude-Data/F--GitHub-Inference/rel081/readme/wd
versions() { "$INK" --version > "$D/inkwell-version.txt" 2>&1; sha256sum /f/claude/b-rel081/release/inkwell.exe > "$D/inkwell.sha256"; cat "$D/inkwell-version.txt" | tee -a "$D/run.log"; }
# The README rows of Inkwell with experts in system memory, again with 0.8.1 (elastic expert places on, the default).
A() { envjson "$D/A" "precise NVFP4 q8 32K matrix"; local r; for r in 1 2 3; do imatrix "$D/A/ink_$r.json" "$NV" q8 32768; done; }
B() {
    envjson "$D/B" "public requests, precise q8, context 33792"
    local Q=("$V7"/K/requests/[abdef]-*.json "F:/claude/v07pre/P/requests/public-c.json") r
    for r in 1 2 3; do local f="$D/B/ink_$r.jsonl"; [ -e "$f" ] && continue; log "B ink round $r"
        isrv B/ink_$r -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
            "$PY" -X utf8 "$V7/public/scripts/replay.py" $UI inkwell "$f.tmp" 1 "${Q[@]}" >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
        stop_srv; done
}
C256q8() { envjson "$D/C" "fast IQ3 q8 256K"; local r; for r in 1 2 3; do imatrix "$D/C/ink_q8_262144_$r.json" "$IQ3" q8 262144; done; }
modes() { envjson "$D/modes" "precise q8/mix 32K/128K"; local r kv c; for c in 32768 131072; do for kv in q8 mix; do for r in 1 2 3; do imatrix "$D/modes/nvfp4_${kv}_${c}_$r.json" "$NV" $kv $c; done; done; done; }
publong() {
    local O=$D/publong r; envjson "$O" "public-long precise q8 128K"
    for r in 1 2; do local f="$O/copy_$r.jsonl"; [ -e "$f" ] && continue
        isrv publong/copy_$r -- --mode precise --kv q8 --ctx-precise 131072 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
            "$PY" -X utf8 -I "$V7/public/scripts/public_requests.py" run F:/claude/v07pre/P/requests public-long $UI copy "$f.tmp" 1 >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
        stop_srv; done
}
SEA='{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
maxctx() {
    local O=$D/maxctx kv c; envjson "$O" "max context IQ3"
    for kv in q4 q8; do for c in 327680 393216; do [ -e "$O/done_${kv}_$c" ] && continue
        if isrv maxctx/ink_${kv}_$c -- --model "$IQ3" --mode fast --kv $kv --ctx $c --port 8095 --kv-cache-gb 0; then
            echo "{\"kv\":\"$kv\",\"ctx\":$c,\"started\":true,\"reply\":$(curl -s -m 300 $UI/v1/chat/completions -H 'content-type: application/json' -d "$SEA")}" >> "$O/maxctx.jsonl"
        else echo "{\"kv\":\"$kv\",\"ctx\":$c,\"started\":false}" >> "$O/maxctx.jsonl"; fi
        stop_srv; touch "$O/done_${kv}_$c"
    done; done
}
s393k() { envjson "$D/s393k" "matrix 393216 IQ3 q4"; local r; for r in 1 2 3; do imatrix "$D/s393k/ink_q4_393216_$r.json" "$IQ3" q4 393216; done; }
console() {
    local O=$D/console; envjson "$O" "console cost precise"
    [ -e "$O/done_precise" ] || { isrv console/ink_precise -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
        "$PY" -X utf8 "$H/console_cost.py" $UI "$O/console_precise.jsonl" 3 >> "$O/run.log" 2>&1 && touch "$O/done_precise"; stop_srv; }
}
trap 'stop_srv' EXIT
[ $# -eq 0 ] && set -- versions A B C256q8 modes publong maxctx s393k console
for st in "$@"; do log "== stage $st"; $st; done
log "== done"
