#!/usr/bin/env bash
# usage: iserve.sh NAME KV CTX   starts Inkwell 0.8.0 precise on port 8099, waits for /health
N=$1 KV=$2 CTX=$3
for v in $(env | grep -o '^INKWELL_[A-Z0-9_]*'); do unset $v; done
export TMP='F:\Claude-Data\F--GitHub-Inference\tmp' TEMP="$TMP"
R=/f/GitHub/Inference/docs/measurements/2026-12-20_basalt/raw
echo "[$(date +%T)] $N vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $R/run.log
cd /f/GitHub/Inference
/f/Claude-Data/F--GitHub-Inference/rel-v080/inkwell-v0.8.0-x86_64-pc-windows-msvc/inkwell.exe serve --port 8099 --mode precise --kv $KV --ctx-precise $CTX \
  --model 'F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf' --model-precise 'F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf' \
  > $R/inkwell-$N.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 3; done
grep -E "weights in RAM|VRAM:|ready" $R/inkwell-$N.log | cut -c1-200
