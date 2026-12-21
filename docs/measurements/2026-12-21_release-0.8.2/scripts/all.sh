#!/usr/bin/env bash
# 0.8.2 release control: the check, check-repeat and 32K matrix pieces of ../2026-12-21_splitk/scripts/all.sh,
# unchanged in their commands and settings, run with the release binary only.
# usage: all.sh stage...   stages: check speed
. "$(dirname "$0")/common.sh"
TOK=$(cat "$(dirname "$0")/check_tokens.txt")
run() {  # name command...
    local n=$1; shift; [ -e "$D/done_$n" ] && return 0
    local v; v=$(guard) || exit $?; log "$n start vram_before=$v"
    clean_env; "$@" >> "$D/$n.out" 2>&1 && touch "$D/done_$n"; log "$n end exit=$?"
}
chk() {  # cmd model label [check args...]   (precise: KV q8, INKWELL_CTX=65536)
    local c=$1 m=$2 l=$3; shift 3; mkdir -p $D/check
    local f="$D/check/$l.txt"; [ -e "$f" ] && return 0
    local v; v=$(guard) || exit $?; log "check $l vram_before=$v"
    clean_env; local t0=$(date +%s) ctx=""; [ "$m" = "$NV" ] && ctx=65536
    (cd /f/GitHub/Inference && env INKWELL_KV=q8 ${ctx:+INKWELL_CTX=$ctx} "$INK_R" $c "$m" "$TOK" 32 "$@" > "$f.tmp" 2> "$D/check/$l.err"); echo "exit=$? seconds=$(( $(date +%s) - t0 ))" >> "$D/check/$l.err"
    mv "$f.tmp" "$f"; tail -1 "$f" | tee -a "$D/run.log"
}
TH="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
check() { for r in 1 2; do for c in gpu-check pcheck; do chk $c "$NV" R_precise_${c}_r$r $TH; done; done; }
matrix1() {  # model kv ctx label
    local m=$1 kv=$2 c=$3 l=$4; mkdir -p $D/speed $W/mx; cp /f/GitHub/Inference/inkwell.json $W/mx/
    (cd $W/mx && "$INK_R" matrix "$m" $kv $c "$l" 2> "$D/speed/$l.err" | grep '^{' > "$D/speed/$l.json")
}
speed() { for r in 1 2; do run sp_R_precise_r$r matrix1 "$NV" q8 32768 R_precise_q8_32768_r$r; done
          run sp_R_iq3_r1 matrix1 "$IQ3" q8 32768 R_iq3_q8_32768_r1; }
for s in "$@"; do log "=== $s"; $s; done
log "all.sh finished: $*"
