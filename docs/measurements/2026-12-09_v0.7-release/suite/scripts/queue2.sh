#!/usr/bin/env bash
# After queue.sh: the 32K needle tests five times each, Inkwell 0.6 and 0.7. Decided after the 19 of 21 of measurement 7.
cd /f/claude/v07suite; L=queue2.log; echo "queue2 start $(date)" >> $L
until grep -q QUEUE_DONE queue.log; do sleep 30; tasklist //FI "PID eq ${1:?pid of queue.sh}" | grep -q "$1" || { sleep 5; grep -q QUEUE_DONE queue.log || { echo "STOP: the first queue ended early $(date)" >> $L; exit 1; }; }; done
O=7b-niah32k; V6='F:\claude\v06doc\target\release\inkwell.exe'; V7='F:\claude\b-stage\release\inkwell.exe'
OLD='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'; NEW='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
one() {  # label binary model kv ctx
    local v t=0; v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r')
    if tasklist | grep -qiE 'ollama|llama-server|inkwell' || [ "$v" -gt 2600 ]; then echo "SKIP $1-$4: GPU in use ($v MiB)" >> $L; return; fi
    "$2" serve --model "$3" --mode fast --kv $4 --ctx $5 --port 8095 --kv-cache-gb 0 > $O/$1-$4.log 2>&1 & local p=$!
    until curl -sf -o /dev/null http://127.0.0.1:8095/v1/models; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && break; kill -0 $p 2>/dev/null || break; done
    echo "$1-$4 vram_before_mib=$v $(date +%T)" >> $L
    python niah_repeat.py http://127.0.0.1:8095 $1-$4 $O/niah32k.jsonl F:/claude/v06doc/texts/hay_32768.txt 5 >> $L 2>&1
    taskkill //F //PID $(cat /proc/$p/winpid) > /dev/null 2>&1; wait $p 2>/dev/null; sleep 5
}
for x in "q8 140000" "q4 270000"; do set -- $x
    one v0.7-newfile "$V7" "$NEW" $1 $2; one v0.6-oldfile "$V6" "$OLD" $1 $2; one v0.7-oldfile "$V7" "$OLD" $1 $2
done
echo "QUEUE2_DONE $(date)" >> $L
