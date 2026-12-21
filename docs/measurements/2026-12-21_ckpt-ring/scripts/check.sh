#!/usr/bin/env bash
# Step 1: gpu-check and pcheck with both binaries, 82-token prompt of 2026-12-13 (check_tokens.txt), 32 steps, KV q8,
# fast and precise files. pcheck also with INKWELL_NO_SPLITK=1 (prompt path without split-K, to compare digits).
. "$(dirname "$0")/common.sh"
O=$D/check; mkdir -p $O
TOK=$(cat "$M/scripts/check_tokens.txt")
for m in "fast:$IQ3" "precise:$NV"; do for c in gpu-check pcheck pcheck-nosplitk; do for b in A B; do
    f="$O/${b}_${m%%:*}_q8_$c.txt"; [ -e "$f" ] && continue
    v=$(guard) || exit $?; log "check $b ${m%%:*} q8 $c vram_before=$v"
    [ $b = A ] && INK=$INK_A || INK=$INK_B
    clean_env; cmd=${c%-nosplitk}; ns=""; [ $c = pcheck-nosplitk ] && ns=1
    t0=$(date +%s)
    (cd /f/GitHub/Inference && env INKWELL_KV=q8 ${ns:+INKWELL_NO_SPLITK=1} "$INK" $cmd "${m#*:}" "$TOK" 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 > "$f.tmp" 2> "${f%.txt}.err"); echo "exit=$? seconds=$(( $(date +%s) - t0 ))" >> "${f%.txt}.err"
    mv "$f.tmp" "$f"; tail -1 "$f" | tee -a "$D/run.log"
done; done; done
