#!/usr/bin/env bash
# Step 1 (#84): gpu-check and pcheck, GPU logits against the CPU reference, on a fixed 82-token prompt (check_prompt.txt,
# ids in check_tokens.txt from `inkwell tokenize`, the same for all files), 32 generated steps, KV f16 / q8 / mix.
# No limits given: the runs are the data the thresholds are chosen from. Every run is its own file; done runs are skipped.
. "$(dirname "$0")/common.sh"
O=$D/check; envjson "$O" "gpu-check and pcheck, 82-token prompt, 32 steps"
TOK=$(cat "$M/scripts/check_tokens.txt")
for m in "fast:$IQ3" "ultra:$IQ2" "precise:$NV"; do for kv in f16 q8 mix; do for c in gpu-check pcheck; do
    f="$O/${m%%:*}_${kv}_$c.txt"; [ -e "$f" ] && continue
    v=$(guard) || exit $?; log "check ${m%%:*} $kv $c vram_before=$v"
    t0=$(date +%s)
    (cd $R && INKWELL_KV=$kv "$INK" $c "${m#*:}" "$TOK" 32 > "$f.tmp" 2> "${f%.txt}.err"); echo "exit=$? seconds=$(( $(date +%s) - t0 )) vram_before_mib=$v" >> "${f%.txt}.err"
    grep -q '^summary' "$f.tmp" && mv "$f.tmp" "$f"; tail -1 "$f" 2>/dev/null | tee -a "$D/run.log"
done; done; done
