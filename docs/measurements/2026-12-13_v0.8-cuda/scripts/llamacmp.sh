#!/usr/bin/env bash
# Step 2 (#84): one-time comparison of tokens and log-probabilities with llama.cpp official b13171, the same GGUF file in
# both engines, f16 KV in both, temperature 0. Prompts: code.txt, it.txt, en.txt (make_prompts.py).
# usage: llamacmp.sh fast|precise
. "$(dirname "$0")/common.sh"
w=$1; case $w in fast) MF=$IQ3; X=();; precise) MF=$NV; X=(-ncmoe 1);; esac
O=$D/llamacmp/$w; envjson "$O" "llama.cpp b13171 vs Inkwell, $w file, f16 KV, temperature 0"
U=http://127.0.0.1:8096
if [ ! -e "$O/llama.json" ]; then
    v=$(guard) || exit $?; log "llamacmp $w llama-server vram_before=$v"
    echo "cmd: llama-server -m $(basename "$MF") -ngl 999 -fa on -ctk f16 -ctv f16 -c 4096 -np 1 --port 8096 ${X[*]}" > "$O/llama-server.cmd"
    "$LO" -m "$MF" -ngl 999 -fa on -ctk f16 -ctv f16 -c 4096 -np 1 --port 8096 "${X[@]}" > "$O/llama-server.log" 2>&1 &
    t=0; until curl -sf -o /dev/null $U/health; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && { log "llama-server did not start"; taskkill //F //IM llama-server.exe; exit 1; }; done
    echo "vram_ready_mib=$(vram)" >> "$O/llama-server.cmd"
    "$PY" -X utf8 "$M/scripts/llama_side.py" $U "$M/scripts" "$INK" "$MF" "$O/llama.json.tmp" | tee -a "$D/run.log" && mv "$O/llama.json.tmp" "$O/llama.json"
    taskkill //F //IM llama-server.exe >/dev/null 2>&1; sleep 5
fi
for k in code it en; do
    ids=$("$PY" -c "import json,sys;print(','.join(map(str,json.load(open(sys.argv[1],encoding='utf-8'))[sys.argv[2]]['inkwell_ids'])))" "$O/llama.json" $k)
    seq=$("$PY" -c "import json,sys;d=json.load(open(sys.argv[1],encoding='utf-8'))[sys.argv[2]];print(','.join(map(str,d['inkwell_ids']+d['gen_tokens'])))" "$O/llama.json" $k)
    for run in "gen:--tokens $ids --gen 128 --top 10" "tf:--tokens $seq --top 50"; do
        f="$O/ink_${k}_${run%%:*}.jsonl"; [ -e "$f" ] && continue
        v=$(guard) || exit $?; log "llamacmp $w inkwell $k ${run%%:*} vram_before=$v"
        (cd $R && INKWELL_KV=f16 "$INK" logprobs --model "$MF" ${run#*:} > "$f.tmp" 2> "${f%.jsonl}.err") && mv "$f.tmp" "$f"
    done
done
"$PY" -X utf8 "$M/scripts/compare.py" "$O" | tee "$O/compare.txt"
