#!/usr/bin/env bash
# Steps 2-6 of the checkpoint-ring A/B, one heavy process at a time, A = 0.8.1 and B = branch alternated.
# Second pass (all2.sh): port in both modes and bad again (the first pass stopped the server before its save, which
# runs after the answer), sizes with the patched sessions.py copy, run from the working folder.
# usage: all2.sh [stage...]   stages: resume port bad speed ctxauto sizes   (a stage with its done_ file is skipped)
. "$(dirname "$0")/common.sh"
S=$M/scripts
PYW="python -X utf8"
run() {  # name command...: runs one stage piece unless done
    local n=$1; shift; [ -e "$D/done_$n" ] && return 0
    local v; v=$(guard) || exit $?; log "$n start vram_before=$v"
    clean_env; "$@" >> "$D/$n.out" 2>&1 && touch "$D/done_$n"; log "$n end exit=$?"
}
resume() { for m in precise fast; do for b in A B; do run resume_${b}_$m $PYW $S/resume.py $b $m "$(cygpath -w $D/resume/${b}_$m)" resume; done; done; }
port() { for m in fast precise; do for b in A B; do run port2_${b}_$m $PYW $S/resume.py $b $m "$(cygpath -w $D/port/${b}_$m)" port; done; done; }
bad() {
    CK_OLD_FILE=$(cygpath -w "$(ls $W/run_resume_B_fast/cache1/*.inkv | head -1)") run bad2_A $PYW $S/resume.py A fast "$(cygpath -w $D/bad/A2)" bad
    CK_OLD_FILE=$(cygpath -w "$(ls $W/run_resume_A_fast/cache1/*.inkv | head -1)") run bad2_B $PYW $S/resume.py B fast "$(cygpath -w $D/bad/B2)" bad
}
matrix1() {  # ver model kv ctx label
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    mkdir -p $D/speed $W/mx; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && "$INK" matrix "$2" $3 $4 "$5" 2> "$D/speed/$5.err" | grep '^{' > "$D/speed/$5.json")
}
speed() { for b in A B; do run speed_fast_$b matrix1 $b "$IQ3" mix 32768 ${b}_fast_mix_32768; run speed_precise_$b matrix1 $b "$NV" q8 32768 ${b}_precise_q8_32768; done; }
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
sizes() {
    for b in A B; do local INK; [ $b = A ] && INK=$INK_A || INK=$INK_B
        mkdir -p $W/sizes_$b; cd $W/sizes_$b; run sizes2_$b $PYW $S/sessions.py --bin "$INK" --model "$IQ3" \
            --corpus 'F:\Claude-Data\F--GitHub-Inference\bench-corpus\llama.cpp' --out "$(cygpath -w $D/sizes/$b)" --work "$(cygpath -w $W/sizes_$b)" sizes
    done
}
[ $# -eq 0 ] && set -- port bad sizes
for s in "$@"; do log "=== $s"; $s; done
log "all2.sh finished: $*"
