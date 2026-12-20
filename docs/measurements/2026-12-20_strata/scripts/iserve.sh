#!/usr/bin/env bash
# usage: iserve.sh NAME KV CTX [env...]   starts Inkwell 0.8.0 precise on port 8099, waits for /health
N=$1 KV=$2 CTX=$3; shift 3
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-bench\tmp' TEMP="$TMP" "$@"
cd /f/GitHub/Inference
/f/Claude-Data/F--GitHub-Inference/rel-v080/inkwell-v0.8.0-x86_64-pc-windows-msvc/inkwell.exe serve --port 8099 --mode precise --kv $KV --ctx-precise $CTX \
  --model 'F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf' --model-precise "${MODELP:-F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf}" \
  > /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/inkwell-$N.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 3; done
grep -E "weights in RAM|VRAM:|ready" /f/Claude-Data/F--GitHub-Inference/strata-bench/raw/inkwell-$N.log | cut -c1-200
