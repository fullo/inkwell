#!/usr/bin/env bash
# Step 1 (#84), second part: the thresholds chosen from the runs of check.sh, given to the commands.
#   fast and ultra-fast: --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6
#   precise:             --max-kl 0.10 --max-mean-kl 0.01 --min-agree 0.85 --confident 0.6
# Runs: pcheck for every file and KV type (it now prints p_top of the CPU, needed by --confident), gpu-check with f16,
# and one run with a fault put in on purpose (INKWELL_SKIP=sink drops the attention-sink kernel), which must FAIL.
. "$(dirname "$0")/common.sh"
O=$D/check_limits; envjson "$O" "gpu-check and pcheck with the thresholds"
TOK=$(cat "$M/scripts/check_tokens.txt")
LF="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
LP="--max-kl 0.10 --max-mean-kl 0.01 --min-agree 0.85 --confident 0.6"
one() {  # name model kv cmd limits [ENV=..]
    local f="$O/$1.txt"; [ -e "$f" ] && return 0
    v=$(guard) || exit $?; log "limits $1 vram_before=$v"
    (cd $R && env INKWELL_KV=$3 ${6:-X=1} "$INK" $4 "$2" "$TOK" 32 $5 > "$f.tmp" 2> "$O/$1.err"); echo "exit=$? vram_before_mib=$v" >> "$O/$1.err"
    grep -q '^summary' "$f.tmp" && mv "$f.tmp" "$f"; tail -2 "$f" | tee -a "$D/run.log"
}
one fault_fast_f16_gpu-check "$IQ3" f16 gpu-check "$LF" INKWELL_SKIP=sink
for m in "fast:$IQ3:$LF" "ultra:$IQ2:$LF" "precise:$NV:$LP"; do
    IFS=: read -r n p l <<< "$m"; p="${m#*:}"; p="${p%:--*}"; l="--${m##*:--}"
    for kv in f16 q8 mix; do one ${n}_${kv}_pcheck "$p" $kv pcheck "$l"; done
    one ${n}_f16_gpu-check "$p" f16 gpu-check "$l"
done
