#!/usr/bin/env bash
# Steps 2-6 of the prompt-loan A/B, one heavy process at a time. A = main 2f2a9f0, B = claude/prompt-loan 40b5e5e (short chunks keep the lent places).
# usage: all.sh stage...   stages: turns turns_ns speed pt resume   (a piece with its done_ file is skipped)
. "$(dirname "$0")/common.sh"
S=$M/scripts
PYW="python -X utf8"
run() {  # name command...: runs one piece unless done
    local n=$1; shift; [ -e "$D/done_$n" ] && return 0
    [ "$(date -u +%H%M)" -ge "${STOP_UTC:-2400}" ] && { log "$n skipped: past ${STOP_UTC} UTC (GPU loan ends)"; return 0; }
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
    run sp_A2 matrix1 A "$NV" q8 32768 A_precise_q8_32768_r2
    run sp_B2 matrix1 B "$NV" q8 32768 B_precise_q8_32768_r2
}
turns() {
    run turns_A $PYW $S/turns.py A "$(cygpath -w $D/turns/A)"
    run turns_B $PYW $S/turns.py B "$(cygpath -w $D/turns/B)"
    run turns_Bfill env TURNS_ENV='{"INKWELL_LOAN_FILL":"1"}' $PYW $S/turns.py B "$(cygpath -w $D/turns/B_loanfill)"
}
turns_ns() {
    run turns_ns_A env TURNS_ENV='{"INKWELL_NO_SPLITK":"1"}' $PYW $S/turns.py A "$(cygpath -w $D/turns/A_nosplitk)"
    run turns_ns_B env TURNS_ENV='{"INKWELL_NO_SPLITK":"1"}' $PYW $S/turns.py B "$(cygpath -w $D/turns/B_nosplitk)"
    run turns_ns_Bfill env TURNS_ENV='{"INKWELL_NO_SPLITK":"1","INKWELL_LOAN_FILL":"1"}' $PYW $S/turns.py B "$(cygpath -w $D/turns/B_loanfill_nosplitk)"
}
pt() {
    run pt_1024 matrix1 B "$NV" q8 32768 B_pt1024_precise_q8_32768 INKWELL_PT=1024
    run pt_1024b matrix1 B "$NV" q8 32768 B_pt1024_precise_q8_32768_r2 INKWELL_PT=1024
    run turns_pt env TURNS_ENV='{"INKWELL_PT":"1024"}' $PYW $S/turns.py B "$(cygpath -w $D/turns/B_pt1024)"
}
resume() { run resume_B_precise env CK_ENV='{"INKWELL_ELASTIC_LOG":"1"}' $PYW $S/resume.py B precise "$(cygpath -w $D/resume/B_precise)" resume; }
for s in "$@"; do log "=== $s"; $s; done
log "all.sh finished: $*"
