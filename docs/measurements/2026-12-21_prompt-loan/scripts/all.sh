#!/usr/bin/env bash
# Steps 2-6 of the prompt-loan A/B, one heavy process at a time. A = main 2f2a9f0, B = claude/prompt-loan ed41a78.
# usage: all.sh stage...   stages: speed resume turns pt fast ctxauto   (a piece with its done_ file is skipped)
. "$(dirname "$0")/common.sh"
S=$M/scripts
PYW="python -X utf8"
run() {  # name command...: runs one piece unless done
    local n=$1; shift; [ -e "$D/done_$n" ] && return 0
    local v; v=$(guard) || exit $?; log "$n start vram_before=$v"
    clean_env; "$@" >> "$D/$n.out" 2>&1 && touch "$D/done_$n"; log "$n end exit=$?"
}
matrix1() {  # ver model kv ctx label [ENV=V...]
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local m=$2 kv=$3 c=$4 l=$5; shift 5
    mkdir -p $D/speed $W/mx; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && env "$@" "$INK" matrix "$m" $kv $c "$l" 2> "$D/speed/$l.err" | grep '^{' > "$D/speed/$l.json")
}
speed() {
    run sp_A matrix1 A "$NV" q8 32768 A_precise_q8_32768
    run sp_B matrix1 B "$NV" q8 32768 B_precise_q8_32768
    run sp_Bnl matrix1 B "$NV" q8 32768 B_noloan_precise_q8_32768 INKWELL_NO_LOAN=1
}
speed2() {
    run sp_A2 matrix1 A "$NV" q8 32768 A_precise_q8_32768_r2
    run sp_B2 matrix1 B "$NV" q8 32768 B_precise_q8_32768_r2
}
resume() { run resume_B_precise env CK_ENV='{"INKWELL_ELASTIC_LOG":"1"}' $PYW $S/resume.py B precise "$(cygpath -w $D/resume/B_precise)" resume; }
turns() { for b in A B; do run turns_$b $PYW $S/turns.py $b "$(cygpath -w $D/turns/$b)"; done; }
turns_ns() { for b in A B; do run turns_ns_$b env TURNS_ENV='{"INKWELL_NO_SPLITK":"1"}' $PYW $S/turns.py $b "$(cygpath -w $D/turns/${b}_nosplitk)"; done; }
pt() {
    run pt_1024 matrix1 B "$NV" q8 32768 B_pt1024_precise_q8_32768 INKWELL_PT=1024
    run pt_2048 matrix1 B "$NV" q8 32768 B_pt2048_precise_q8_32768 INKWELL_PT=2048
}
fast() { for b in A B; do run fast_$b matrix1 $b "$IQ3" mix 32768 ${b}_fast_mix_32768; done; }
ctx1() {  # ver mode
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local f=$D/ctxauto/${1}_$2.log; mkdir -p $D/ctxauto $W/ca; cp /f/GitHub/Inference/inkwell-profile.json $W/ca/
    local a=(--mode fast --ctx auto); [ $2 = precise ] && a=(--mode precise --kv q8 --ctx-precise auto)
    (cd $W/ca && "$INK" serve --port 8098 "${a[@]}" --model "$IQ3" --model-precise "$NV" --kv-cache-gb 0 > "$f" 2>&1) &
    local t=0; until curl -sf -o /dev/null http://127.0.0.1:8098/health; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && break; done
    curl -s http://127.0.0.1:8098/v1/inkwell/profile > $D/ctxauto/${1}_$2.profile.json 2>/dev/null
    taskkill //F //IM inkwell.exe > /dev/null 2>&1; wait; sleep 5
}
ctxauto() { for m in fast precise; do for b in A B; do run ctxauto_${b}_$m ctx1 $b $m; done; done; }
for s in "$@"; do log "=== $s"; $s; done
log "all.sh finished: $*"
