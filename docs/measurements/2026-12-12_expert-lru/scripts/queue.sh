#!/usr/bin/env bash
# A/B speed runs, alternated, 3 times: 0.7.2 against the expert cache (and the cache switched off).
# Interruptible: every finished run is a file; a run already done is skipped. touch PAUSE to stop after the current run.
# usage: queue.sh [sessions|matrix|all]
set -u
D=/f/Claude-Data/F--GitHub-Inference/expert-lru/speed
PY=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
OLD='F:\claude\b\release\inkwell.exe'; NEW='F:\claude\b-lru\release\inkwell.exe'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
export TMP='F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp' TEMP="$TMP" TMPDIR="$TMP"
export INKWELL_CORPUS='F:\Claude-Data\F--GitHub-Inference\bench-corpus\llama.cpp'
mkdir -p "$D/runs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/queue.log"; }
guard() {
    [ -e "$D/PAUSE" ] && { log "PAUSE file: stopping"; exit 4; }
    local p; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    local v; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r')
    log "guard: VRAM used ${v} MiB, other engines: ${p:-none}"
    if [ -n "$p" ]; then log "STOP: another engine is running ($p)"; exit 3; fi
    if [ "$v" -gt 2600 ]; then log "STOP: other programs hold ${v} MiB"; exit 3; fi
}
sessions() {
    for r in 1 2 3; do for s in A B; do
        # alternate which build goes first
        if [ $((r % 2)) -eq 1 ]; then order="v072 lru"; else order="lru v072"; fi
        for lab in $order; do
            [ -e "$D/runs/${lab}_${s}_${r}.json" ] && continue
            guard
            log "session $s run $r: $lab"
            if [ $lab = v072 ]; then "$PY" "$D/session2.py" v072 "$OLD" $s $r >> "$D/queue.log" 2>&1
            else "$PY" "$D/session2.py" lru "$NEW" $s $r >> "$D/queue.log" 2>&1; fi
        done
    done; done
}
matrix() {  # precise mode, prompt of 32,768 corpus tokens then 128 steps (the 49.4 tok/s of 11/12 is q8)
    for r in 1 2 3; do for kv in q8 mix; do
        if [ $((r % 2)) -eq 1 ]; then order="v072 lru off"; else order="off lru v072"; fi
        for lab in $order; do
            local f="$D/runs/matrix_${lab}_${kv}_${r}.json"
            [ -e "$f" ] && continue
            guard
            log "matrix $kv run $r: $lab"
            local bin=$NEW e="X=1"
            [ $lab = v072 ] && bin=$OLD
            [ $lab = off ] && e="INKWELL_NO_EXPERT_LRU=1"
            (cd /f/GitHub/Inference && env $e "$bin" matrix "$NV" $kv 32768 "${lab}_$kv" 2> "${f%.json}.err" | grep '^{' > "$f.tmp") && mv "$f.tmp" "$f"
            cat "$f" 2>/dev/null | tee -a "$D/queue.log"
        done
    done; done
}
case "${1:-all}" in
    sessions) sessions ;;
    matrix) matrix ;;
    all) matrix; sessions ;;
esac
log "queue done"
