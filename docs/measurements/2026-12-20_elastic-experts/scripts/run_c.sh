#!/usr/bin/env bash
# Option C (elastic expert places): same binary, INKWELL_NO_ELASTIC=1 (off) against on, alternated.
cd /f/Claude-Data/F--GitHub-Inference/strata-opt
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
export BIN='F:\claude\b-elastic\release\inkwell.exe'
R=/f/Claude-Data/F--GitHub-Inference/strata-bench/requests
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
mode() { if [ "$1" = off ]; then export INKWELL_NO_ELASTIC=1; else unset INKWELL_NO_ELASTIC; fi; export INKWELL_ELASTIC_LOG=1; }
SHORT="a-python-review b-c-function d-translation e-table-reasoning f-tools-multiturn public-c code-32k"
# 1. quality: teacher-forced 32K, q8 and q4
cd /f/GitHub/Inference
for kv in q8 q4; do for m in off on; do mode $m
  vr "ppl $kv $m"; "$BIN" ppl --model models/Inkling-2-Mini-official-NVFP4.gguf --corpus 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp' --n 32768 --kv $kv --ref 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/ref_q8xl_32k.bin' > /f/Claude-Data/F--GitHub-Inference/strata-opt/quality/ppl-$kv-$m.log 2>&1
  grep -E "^tokens|vs reference|elastic" /f/Claude-Data/F--GitHub-Inference/strata-opt/quality/ppl-$kv-$m.log | tee -a /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/run.log
done; done
cd /f/Claude-Data/F--GitHub-Inference/strata-opt
# 2. requests like real use at 32K, 2 runs
for kv in q8 q4; do for m in off on; do mode $m
  vr "short $kv $m"; scripts/serve.sh short-$kv-32k-$m $kv 32768 | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8098 inkling-2-mini-precise $kv-32k-$m $R raw/short.jsonl 2 $SHORT; scripts/stop.sh
done; done
# 3. large reserved context, short requests first and again after a long one
for kv in q8 q4; do for m in off on; do mode $m
  vr "max $kv $m"; scripts/serve.sh max-$kv-262k-$m $kv 262144 | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8098 inkling-2-mini-precise $kv-262k-$m $R raw/max.jsonl 1 e-table-reasoning a-python-review code-32k public-long e-table-reasoning a-python-review; scripts/stop.sh
done; done
# 4. long context 128K
for kv in q8 q4; do for m in off on; do mode $m
  vr "long $kv $m"; scripts/serve.sh long-$kv-128k-$m $kv 131072 | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8098 inkling-2-mini-precise $kv-128k-$m $R raw/long.jsonl 1 public-long code-128k e-table-reasoning; scripts/stop.sh
done; done
echo "[$(date '+%T')] run_c done" | tee -a raw/run.log
