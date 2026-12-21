#!/usr/bin/env bash
# Is the -0.8% of precise generation (61.5 -> 61.0 tok/s at 32K) a cost of the code or of the generated text?
# A = main 9ca5195 (before split-K in a fixed order), built into F:\claude\b-a9ca; B = the 0.8.2 release binary.
# Precise file, KV q8, matrix as in all.sh; every INKWELL_* unset before each run; one heavy run at a time.
. "$(dirname "$0")/common.sh"
D=$M/raw/gen-origin; mkdir -p $D
INK_A='F:\claude\b-a9ca\release\inkwell.exe'
run1() {  # label bin cmd ctx [env...]
    local l=$1 bin=$2 cmd=$3 c=$4; shift 4
    [ -e "$D/$l.out" ] && return 0
    local v; v=$(guard) || exit $?; log "gen-origin $l start vram_before=$v"
    clean_env; mkdir -p $W/mx; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && env "$@" "$bin" $cmd "$NV" q8 $c $( [ $cmd = matrix ] && echo $l ) > "$D/$l.tmp" 2> "$D/$l.err"); local e=$?
    mv "$D/$l.tmp" "$D/$l.out"; log "gen-origin $l end exit=$e: $(grep -E '^\{|ms/token' $D/$l.out | tail -1)"
}
for c in 16384 24576 49152; do run1 A_mx_$c "$INK_A" matrix $c; run1 B_mx_$c "$INK_R" matrix $c; done
run1 A_nosplitk_mx_32768 "$INK_A" matrix 32768 INKWELL_NO_SPLITK=1
run1 A_dbench_32768 "$INK_A" dbench 32768
run1 B_dbench_32768 "$INK_R" dbench 32768
log "gen-origin finished"
