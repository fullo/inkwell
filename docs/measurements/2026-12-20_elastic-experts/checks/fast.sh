#!/usr/bin/env bash
# default server (fast file, default context and KV): short requests and the 30K code, elastic places off / on
cd /f/GitHub/Inference
BIN='F:\claude\b-elastic\release\inkwell.exe'
O=/f/Claude-Data/F--GitHub-Inference/rel081/raw
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
R=/f/GitHub/Inference/docs/measurements/2026-12-20_strata/requests
export TMP='F:\Claude-Data\F--GitHub-Inference\rel081\tmp' TEMP="$TMP"
for m in off on; do
  if [ $m = off ]; then export INKWELL_NO_ELASTIC=1; else unset INKWELL_NO_ELASTIC; fi
  echo "[$(date '+%F %T')] fast default $m vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $O/run.log
  "$BIN" serve --port 8098 > $O/fast-default-$m.log 2>&1 &
  W=$(cat /proc/$!/winpid)
  for i in $(seq 1 150); do curl -sf http://127.0.0.1:8098/health >/dev/null && break; sleep 3; done
  grep -E "context|weights in RAM|elastic expert places: [0-9]+ in|KV cache of" $O/fast-default-$m.log | cut -c1-160 >> $O/run.log
  $P -I /f/Claude-Data/F--GitHub-Inference/strata-opt/scripts/client.py http://127.0.0.1:8098 inkling-2-mini-fast fast-default-$m $R $O/fast.jsonl 2 e-table-reasoning a-python-review code-32k >> $O/run.log
  taskkill //PID $W //F >/dev/null 2>&1; sleep 6
done
echo "[$(date '+%F %T')] fast done" >> $O/run.log
