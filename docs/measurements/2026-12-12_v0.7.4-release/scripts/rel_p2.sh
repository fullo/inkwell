#!/usr/bin/env bash
# p2 reduced for 0.7.4 (approved 2026-12-12): only where the expert cache acts (experts in RAM) or the llama.cpp build changed.
# Loads the functions of rel.sh and overrides a few. usage: rel_p2.sh [stage...]   default: all of p2r
set -u
ARGS=("$@"); set --
. "$(dirname "$0")/rel.sh"     # with no arguments rel.sh only defines its functions
set -- "${ARGS[@]}"

# llama.cpp fit check: with -ngl 999 a build can overflow into shared system memory (Windows sysmem fallback) instead of
# failing. For each build, KV type and context: the smallest -ncmoe (0, 1, 2, ...) whose server leaves >= 400 MiB of VRAM
# free after loading. Result cached in raw/C/fit/best_<b>_<kv>_<ctx>.txt.
fitone() {  # b kv ctx
    local b=$1 kv=$2 c=$3 f="$D/C/fit/best_$1_$2_$3.txt" n; mkdir -p "$D/C/fit"
    [ -e "$f" ] && { cat "$f"; return; }
    local tot; tot=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' \r')
    for n in 0 1 2 3 4 5 6 7 8 9 10 12; do
        local a=(); [ $n -gt 0 ] && a=(-ncmoe $n)
        lsrv $b "$D/C/fit/${b}_${kv}_${c}_ncmoe$n" "$IQ3" $kv $((c + 1024)) "${a[@]}" || { stop_srv; continue; }
        local u; u=$(vram); stop_srv
        echo "$b $kv $c ncmoe $n: vram after load $u of $tot MiB" >> "$D/C/fit/fit.txt"
        if [ $((tot - u)) -ge 400 ]; then echo $n > "$f"; echo $n; return; fi
    done
    echo 12 > "$f"; echo 12
}
cfit() {  # build kv ctx -> extra llama-server arguments (q8_0 256K: the values found by hand on 2026-12-12, see rel.sh)
    if [ "$2_$3" = q8_0_262144 ]; then [ $1 = lo ] && echo "-ncmoe ${C256_LO:-8}" || echo "-ncmoe ${C256_LU:-2}"; return; fi
    local n; n=$(fitone $1 $2 $3); [ "$n" -gt 0 ] && echo "-ncmoe $n"
}
# same-bit table: llama.cpp x3 (both new builds), Inkwell x1 per cell (no expert in RAM there: the cache is off and the
# CUDA code is that of 0.7.2/0.7.3; one run confirms the cell on the same day)
C2() {
    envjson "$D/C" "fast IQ3 same bits"; local c kv r e
    for c in 32768 131072 262144; do for kv in q8 q4 mix; do
        [ $c = 262144 ] && [ $kv = q8 ] && continue          # done in p1, 3 runs each
        imatrix "$D/C/ink_${kv}_${c}_1.json" "$IQ3" $kv $c
        [ $kv = mix ] && continue
        local lk=${kv}_0
        for r in 1 2 3; do for e in $(rot $r lo lu); do lspeed "$D/C/${e}_${lk}_${c}_$r.json" $e "$IQ3" $lk $c $(cfit $e $lk $c); done; done
    done; done
}
modes() {  # precise only (the ultra-fast file is all in VRAM)
    envjson "$D/modes" "speed precise"; local r kv c
    for c in 32768 131072; do for kv in q8 mix; do for r in 1 2 3; do imatrix "$D/modes/nvfp4_${kv}_${c}_$r.json" "$NV" $kv $c; done; done; done
}
console() {  # precise only (the cache acts there)
    local O=$D/console; envjson "$O" "console cost precise"
    [ -e "$O/done_precise" ] || { isrv console/ink_precise -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
        "$PY" -X utf8 "$H/console_cost.py" $UI "$O/console_precise.jsonl" 3 >> "$O/run.log" 2>&1 && touch "$O/done_precise"; stop_srv; }
}
noise() { envjson "$D/ppl" "noise"; local r; for r in 1 2; do pplone "$D/ppl/noise_nvfp4_q8_$r.log" "$NV" q8; done; }
p2r() { modes; publong; s393k; maxctx; maxctx_llama; console; noise; resume; resume_llama; C2; niah_llama; }

[ $# -eq 0 ] && set -- p2r
for s in "$@"; do log "=== $s start"; $s; log "=== $s done"; done
log "rel_p2.sh finished: $*"
