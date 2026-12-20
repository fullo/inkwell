#!/usr/bin/env bash
# Strata: k8v4, k8v8, fp8 (2 runs each, no conversation cache). Then quality: Strata --kld-eval on the synthetic
# reference (SQ-20 fp8 / k8v4 / fp16), Inkwell ppl --save on the same 32,768 tokens (official NVFP4, q8 / q4 / f16).
cd /f/Claude-Data/F--GitHub-Inference/strata-bench
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
IDS="a-python-review b-c-function d-translation e-table-reasoning f-tools-multiturn public-c code-32k"
vr() { echo "[$(date '+%T')] $1 vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" | tee -a raw/run.log; }
scripts/stop.sh
for n in sq20-v10-k8v4-32k sq20-v10-k8v8-32k sq20-v10-fp8-32k; do
  vr strata-$n; scripts/sserve.sh $n | tee -a raw/run.log
  $P -I scripts/client.py http://127.0.0.1:8090 inkling-2-mini-sq-20 strata-${n%-32k}-nocache requests raw/req32k-strata.jsonl 2 $IDS; scripts/stop.sh
done
E="/c/Users/fullo/AppData/Local/Strata/components/shapes/inkling2/engine/0.1.83-windows-x86_64-cuda-cuda13/strata-inkling.exe"
M='F:\Claude-Data\F--GitHub-Inference\strata-bench\models\models\inkling-2-mini\Inkling-2-Mini-SQv2-20.strata'
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-bench\tmp' TEMP="$TMP"
for kv in fp8 k8v4 fp16; do
  vr "strata kld $kv"; "$E" --kld-eval 'F:\Claude-Data\F--GitHub-Inference\strata-bench\quality\ref_strata_s8.bin' --native "$M" --kv $kv --max-context 33792 --vram-experts-gb 10 --ram-experts-gb 10 > quality/strata-sq20-$kv.log 2>&1
  grep '\[kld-eval\]' quality/strata-sq20-$kv.log | tee -a raw/run.log
done
cd /f/GitHub/Inference
for kv in q8 q4 f16; do
  vr "inkwell ppl $kv"; INKWELL_HOST_GB=3.5 /f/Claude-Data/F--GitHub-Inference/rel-v080/inkwell-v0.8.0-x86_64-pc-windows-msvc/inkwell.exe ppl --model models/Inkling-2-Mini-official-NVFP4.gguf --corpus 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp' --n 32768 --kv $kv --ref 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/ref_q8xl_32k.bin' --save "F:/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.bin" > /f/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.log 2>&1
  grep -E "^tokens|vs reference" /f/Claude-Data/F--GitHub-Inference/strata-bench/quality/inkwell-nvfp4-$kv.log | tee -a /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/run.log
done
echo "[$(date '+%T')] round B done" | tee -a /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/run.log
