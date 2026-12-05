#!/usr/bin/env bash
# Final same-bit measurements for v0.6: Inkwell (bench.ps1) then llama-server, one heavy process at a time.
set -u
F=/f/claude/v06/final
cd "$F"
export TMP='F:\claude\perf\tmp' TEMP='F:\claude\perf\tmp'
M='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'
C='F:\GitHub\Inference-bench\bench\corpus\llama.cpp'
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
log() { echo "[$(date +%H:%M:%S)] $* (VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader))" | tee -a "$F/run.log"; }

log "inkwell bench.ps1 speed (main 20d3f0e)"
powershell -NoProfile -Command "Set-Location F:\GitHub\Inference-bench; .\bench\bench.ps1 speed -Model '$M' -Inkwell 'F:\claude\v06\inkwell-m1.exe' -Repeat 3 -Out 'F:\claude\v06\final\inkwell'" > "$F/inkwell.log" 2>&1
log "inkwell done"

export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"   # CUDA for llama.cpp
for kv in q8_0 q4_0; do for ctx in 32768 131072; do
    log "llama-server $kv $ctx"
    "$LS" -m "$M" -ngl 999 -fa on -ctk $kv -ctv $kv -c $((ctx + 1024)) -np 1 --port 8096 > "$F/ll_${kv}_${ctx}.log" 2>&1 &
    PID=$!
    t=0; until curl -sf -o /dev/null http://127.0.0.1:8096/v1/models; do sleep 2; t=$((t + 2)); [ $t -gt 600 ] && break; done
    python "$F/ll_speed.py" http://127.0.0.1:8096 "$C" $ctx 3 "$F/llama.jsonl" "$kv" >> "$F/ll_run.log" 2>&1
    w=$(cat /proc/$PID/winpid 2>/dev/null); kill $PID 2>/dev/null; sleep 2; [ -n "$w" ] && taskkill //F //PID "$w" >/dev/null 2>&1; wait $PID 2>/dev/null; sleep 3
done; done
log "FINAL-DONE"
