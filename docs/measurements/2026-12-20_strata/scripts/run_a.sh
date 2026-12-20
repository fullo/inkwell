#!/usr/bin/env bash
# Round A, desktop on: KV 4-bit on both, Strata k8v8, Strata fp8 second run without prompt cache.
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
IDS="a-python-review b-c-function d-translation e-table-reasoning f-tools-multiturn public-c code-32k"
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
scripts/stop.sh
vr inkwell-q4; scripts/iserve.sh nvfp4-q4-32k-h35 q4 33792 INKWELL_HOST_GB=3.5 | tee -a raw/run.log
$P -I scripts/client.py http://127.0.0.1:8099 inkling-2-mini-precise inkwell-nvfp4-q4-h35 requests raw/req32k-inkwell.jsonl 2 $IDS; scripts/stop.sh
for n in sq20-v10-k8v4-32k sq20-v10-k8v8-32k sq20-v10-fp8-32k; do
  vr strata-$n; scripts/sserve.sh $n | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8090 inkling-2-mini-sq-20 strata-${n%-32k}-nocache requests raw/req32k-strata.jsonl 2 $IDS; scripts/stop.sh
done
echo "[$(date '+%T')] round A done" | tee -a raw/run.log
