#!/usr/bin/env bash
# Long context: public-long (I promessi sposi, ~99K) and code-128k (~120K), context 131072, 1 run each.
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
O=raw/long.jsonl; IDS="public-long code-128k"
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
scripts/stop.sh
for kv in q8 q4; do
  vr inkwell-long-$kv; scripts/iserve.sh long-nvfp4-$kv-128k $kv 131072 | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8099 inkling-2-mini-precise inkwell-nvfp4-$kv-128k requests $O 1 $IDS; scripts/stop.sh
done
for kv in fp8 k8v4; do
  vr strata-long-$kv; scripts/sserve.sh sq20-$kv-128k | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8090 inkling-2-mini-sq-20 strata-sq20-$kv-128k requests $O 1 $IDS; scripts/stop.sh
done
echo "[$(date '+%T')] long done" | tee -a raw/run.log
