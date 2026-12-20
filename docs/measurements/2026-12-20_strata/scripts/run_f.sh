#!/usr/bin/env bash
# Largest context: start each engine with a large context, read what it accepts, one short request (e-table-reasoning).
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
O=raw/maxctx.jsonl
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
scripts/stop.sh
for kv in q8 q4; do for ctx in 131072 262144; do
  vr inkwell-max-$kv-$ctx; scripts/iserve.sh max-nvfp4-$kv-$ctx $kv $ctx | tee -a raw/run.log
  curl -s http://127.0.0.1:8099/v1/models | $P -c "import json,sys;print([ (m['id'],m['context_length']) for m in json.load(sys.stdin)['data']])" | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8099 inkling-2-mini-precise inkwell-nvfp4-$kv-ctx$ctx requests $O 1 e-table-reasoning; scripts/stop.sh
done; done
for n in sq20-fp8-256k sq20-k8v4-256k sq20-fp8-384k sq20-k8v4-384k; do
  vr strata-max-$n; scripts/sserve.sh $n | tee -a raw/run.log
  curl -s http://127.0.0.1:8090/v1/models | $P -c "import json,sys;print([ (m['id'],m['context_length']) for m in json.load(sys.stdin)['data']])" | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8090 inkling-2-mini-sq-20 strata-$n requests $O 1 e-table-reasoning; scripts/stop.sh
done
echo "[$(date '+%T')] maxctx done" | tee -a raw/run.log
