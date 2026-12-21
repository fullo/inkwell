#!/usr/bin/env bash
# Split-K A/B, one heavy process at a time. A = main 9ca5195 (binary b-loan2), B = claude/splitk-deterministic 6ac1e06.
# usage: all.sh stage...   stages: check iq3 speed turns resume   (a piece with its done_ file is skipped)
. "$(dirname "$0")/common.sh"
S=$M/scripts; PYW="python -X utf8"
TOK=$(cat "$S/check_tokens.txt")
past() { [ "$(date -u +%H%M)" -ge "${STOP_UTC:-2400}" ] && { log "$1 skipped: past ${STOP_UTC} UTC (GPU loan ends)"; return 0; }; return 1; }
run() {  # name command...
    local n=$1; shift; [ -e "$D/done_$n" ] && return 0; past $n && return 0
    local v; v=$(guard) || exit $?; log "$n start vram_before=$v"
    clean_env; "$@" >> "$D/$n.out" 2>&1 && touch "$D/done_$n"; log "$n end exit=$?"
}
chk() {  # ver cmd model label [check args...]   (precise: KV q8, INKWELL_CTX=65536; iq3: KV q8, default context)
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local c=$2 m=$3 l=$4; shift 4; mkdir -p $D/check
    local f="$D/check/$l.txt"; [ -e "$f" ] && return 0; past $l && return 0
    local v; v=$(guard) || exit $?; log "check $l vram_before=$v"
    clean_env; local t0=$(date +%s) ctx=""; [ "$m" = "$NV" ] && ctx=65536
    (cd /f/GitHub/Inference && env INKWELL_KV=q8 ${ctx:+INKWELL_CTX=$ctx} "$INK" $c "$m" "$TOK" 32 "$@" > "$f.tmp" 2> "$D/check/$l.err"); echo "exit=$? seconds=$(( $(date +%s) - t0 ))" >> "$D/check/$l.err"
    mv "$f.tmp" "$f"; tail -1 "$f" | tee -a "$D/run.log"
}
TH="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
check() { for r in 1 2; do for b in B A; do for c in gpu-check pcheck; do chk $b $c "$NV" ${b}_precise_${c}_r$r $TH; done; done; done; }
iq3()   { for r in 1 2; do for c in gpu-check pcheck; do chk B $c "$IQ3" B_iq3_${c}_r$r; done; done; }
matrix1() {  # ver model kv ctx label
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local m=$2 kv=$3 c=$4 l=$5; mkdir -p $D/speed $W/mx; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && "$INK" matrix "$m" $kv $c "$l" 2> "$D/speed/$l.err" | grep '^{' > "$D/speed/$l.json")
}
speed() { for r in 1 2; do for b in A B; do run sp_${b}_precise_r$r matrix1 $b "$NV" q8 32768 ${b}_precise_q8_32768_r$r
                                            run sp_${b}_iq3_r$r matrix1 $b "$IQ3" q8 32768 ${b}_iq3_q8_32768_r$r; done; done; }
speed3() { for b in A B; do run sp_${b}_precise_r3 matrix1 $b "$NV" q8 32768 ${b}_precise_q8_32768_r3
                            run sp_${b}_iq3_r3 matrix1 $b "$IQ3" q8 32768 ${b}_iq3_q8_32768_r3; done; }
turns() { run turns_B1 $PYW $S/turns.py B "$(cygpath -w $D/turns/B_r1)"
          run turns_A1 $PYW $S/turns.py A "$(cygpath -w $D/turns/A_r1)"
          run turns_B2 $PYW $S/turns.py B "$(cygpath -w $D/turns/B_r2)"; }
resume() { run resume_B $PYW $S/resume.py B precise "$(cygpath -w $D/resume/B_precise)" resume; }
for s in "$@"; do log "=== $s"; $s; done
log "all.sh finished: $*"
