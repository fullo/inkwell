#!/usr/bin/env bash
# Step 1 (#84), third part: faults put in on purpose, which the thresholds must catch. INKWELL_SKIP=NAME drops a GPU
# kernel (src/gpu.rs, launch). The first try of check_limits.sh used INKWELL_SKIP=sink, which is not a kernel name: it
# dropped nothing and gave the same digits as the clean run (kept as fault_fast_f16_gpu-check, a repeatability datum).
. "$(dirname "$0")/common.sh"
O=$D/check_limits
TOK=$(cat "$M/scripts/check_tokens.txt")
LF="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
# moe_combine (gpu-check) left the digits unchanged (why was not looked into). pos_add: the position counter of the
# prompt chunks (pcheck). attn_decode: the attention of the decode path; rmsnorm: every RMS norm (both gpu-check).
for kc in moe_combine:gpu-check pos_add:pcheck attn_decode:gpu-check rmsnorm:gpu-check; do k=${kc%:*}; c=${kc#*:}
    f="$O/fault_${k}_fast_f16_$c.txt"; [ -e "$f" ] && continue
    v=$(guard) || exit $?; log "fault $k $c vram_before=$v"
    (cd $R && INKWELL_KV=f16 INKWELL_SKIP=$k "$INK" $c "$IQ3" "$TOK" 32 $LF > "$f.tmp" 2> "${f%.txt}.err"); echo "exit=$? vram_before_mib=$v" >> "${f%.txt}.err"
    grep -q '^summary' "$f.tmp" && mv "$f.tmp" "$f"; tail -2 "$f" | tee -a "$D/run.log"
done
