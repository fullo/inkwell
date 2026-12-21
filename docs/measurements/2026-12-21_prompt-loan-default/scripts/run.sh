#!/usr/bin/env bash
# 0.8.2 step 2 check: default (no INKWELL_*) B must behave like A (chunk 512, no loan); INKWELL_LOAN=1 turns the loan on.
# usage: run.sh stage...   stages: check speed loan iq3   (a piece with its output is skipped)
. "$(dirname "$0")/common.sh"
TOK=$(cat "$M/scripts/check_tokens.txt")
chk() {  # ver cmd label [ENV=V...]
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local c=$2 l=$3; shift 3; mkdir -p $D/check
    local f="$D/check/$l.txt"; [ -e "$f" ] && return 0
    local v; v=$(guard) || exit $?; log "check $l vram_before=$v"
    clean_env; local t0=$(date +%s)
    (cd /f/GitHub/Inference && env INKWELL_KV=q8 INKWELL_CTX=65536 "$@" "$INK" $c "$NV" "$TOK" 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 > "$f.tmp" 2> "$D/check/$l.err"); echo "exit=$? seconds=$(( $(date +%s) - t0 ))" >> "$D/check/$l.err"
    mv "$f.tmp" "$f"; tail -1 "$f" | tee -a "$D/run.log"
}
mx() {  # ver model kv ctx label [ENV=V...]
    local INK; [ $1 = A ] && INK=$INK_A || INK=$INK_B
    local m=$2 kv=$3 c=$4 l=$5; shift 5; mkdir -p $D/speed $W/mx
    [ -s "$D/speed/$l.json" ] && return 0
    local v; v=$(guard) || exit $?; log "matrix $l vram_before=$v"
    clean_env; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && env "$@" "$INK" matrix "$m" $kv $c "$l" 2> "$D/speed/$l.err" | grep '^{' > "$D/speed/$l.json"); log "matrix $l end"
}
check() { for c in gpu-check pcheck; do for b in A B; do chk $b $c ${b}_default_$c; done; done
          for b in A B; do chk $b pcheck ${b}_default_pcheck-nosplitk INKWELL_NO_SPLITK=1; done; }
speed() { for r in 1 2; do for b in A B; do mx $b "$NV" q8 32768 ${b}_default_precise_q8_32768_r$r; done; done; }
loan()  { chk B gpu-check B_loan_gpu-check INKWELL_LOAN=1; chk B pcheck B_loan_pcheck INKWELL_LOAN=1
          chk B pcheck B_loan_pcheck-nosplitk INKWELL_LOAN=1 INKWELL_NO_SPLITK=1
          mx B "$NV" q8 32768 B_loan_precise_q8_32768 INKWELL_LOAN=1; }
iq3()   { mx B "$IQ3" q8 204800 B_default_iq3_q8_204800; mx B "$IQ3" q8 204800 B_loan_iq3_q8_204800 INKWELL_LOAN=1; }
for s in "$@"; do log "=== $s"; $s; done; log "run.sh finished: $*"
