#!/usr/bin/env bash
# Clean round (2026-12-20, browsers, Steam and the other GPU programs closed by Francesco).
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
IDS="a-python-review b-c-function d-translation e-table-reasoning f-tools-multiturn public-c code-32k"
O=raw/clean.jsonl
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
scripts/stop.sh
for n in sq20-compact-fp8-32k sq20-compact-offload-fp8-32k sq20-compact-offload-k8v8-32k sq20-compact-offload-k8v4-32k sq20-v10-fp8-32k sq15-fp8-32k sq15-k8v8-32k sq15-k8v4-32k q4kxl-fp8-32k q4kxl-k8v4-32k; do
  X=; case $n in sq15*) X=STRATA_INK_SM120_COMPACT_HYBRID=1;; esac
  vr strata-$n; scripts/sserve.sh $n $X | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8090 $(curl -s http://127.0.0.1:8090/v1/models | $P -c "import json,sys;print(json.load(sys.stdin)[\"data\"][0][\"id\"])") strata-${n%-32k} requests $O 2 $IDS; scripts/stop.sh
done
for kv in q8 q4; do
  vr inkwell-q4kxl-$kv; MODELP='F:\GitHub\Inference\models\Inkling-2-Mini-UD-Q4_K_XL.gguf' scripts/iserve.sh clean-q4kxl-$kv-32k $kv 33792 | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8099 inkling-2-mini-precise inkwell-q4kxl-$kv requests $O 2 $IDS; scripts/stop.sh
done
echo "[$(date '+%T')] clean speed done" | tee -a raw/run.log
E="/c/Users/fullo/AppData/Local/Strata/components/shapes/inkling2/engine/0.1.83-windows-x86_64-cuda-cuda13/strata-inkling.exe"
M='F:\Claude-Data\F--GitHub-Inference\strata-bench\models\models\inkling-2-mini\Inkling-2-Mini-SQv2-20.strata'
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-bench\tmp' TEMP="$TMP"
for kv in fp8 k8v4 fp16; do
  vr "strata kld $kv"; "$E" --kld-eval 'F:\Claude-Data\F--GitHub-Inference\strata-bench\quality\ref_strata_s8.bin' --native "$M" --kv $kv --max-context 33792 --kv-offload auto > quality/strata-sq20-$kv.log 2>&1
  grep '\[kld-eval\]' quality/strata-sq20-$kv.log | tee -a raw/run.log
done
M15='F:\Claude-Data\F--GitHub-Inference\strata-bench\models\models\inkling-2-mini\Inkling-2-Mini-SQ-15.strata'
for kv in fp8 k8v4; do
  vr "strata kld sq15 $kv"; STRATA_INK_SM120_COMPACT_HYBRID=1 "$E" --kld-eval 'F:\Claude-Data\F--GitHub-Inference\strata-bench\quality\ref_strata_s8.bin' --native "$M15" --kv $kv --max-context 33792 --kv-offload auto > quality/strata-sq15-$kv.log 2>&1
  grep '\[kld-eval\]' quality/strata-sq15-$kv.log | tee -a raw/run.log
done
cd /f/GitHub/Inference
for kv in q8 q4 f16; do
  vr "inkwell ppl $kv"; /f/Claude-Data/F--GitHub-Inference/rel-v080/inkwell-v0.8.0-x86_64-pc-windows-msvc/inkwell.exe ppl --model models/Inkling-2-Mini-official-NVFP4.gguf --corpus 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp' --n 32768 --kv $kv --ref 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/ref_q8xl_32k.bin' --save "F:/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.bin" > /f/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.log 2>&1
  grep -E "^tokens|vs reference" /f/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.log | tee -a /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/run.log
done
echo "[$(date '+%T')] clean round done" | tee -a /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/run.log
