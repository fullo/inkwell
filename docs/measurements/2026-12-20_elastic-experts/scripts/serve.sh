#!/usr/bin/env bash
# usage: serve.sh NAME KV CTX   (env: BIN, plus any INKWELL_* passed through) starts Inkwell precise on port 8098, waits for /health
N=$1 KV=$2 CTX=$3
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-opt\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\strata-opt\tmp'
cd /f/GitHub/Inference
"$BIN" serve --port 8098 --mode precise --kv $KV --ctx-precise $CTX \
  --model 'F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf' --model-precise 'F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf' \
  > /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/$N.log 2>&1 &
echo $! > /f/Claude-Data/F--GitHub-Inference/strata-opt/tmp/server.pid
cat /proc/$!/winpid > /f/Claude-Data/F--GitHub-Inference/strata-opt/tmp/server.winpid
for i in $(seq 1 150); do curl -sf http://127.0.0.1:8098/health >/dev/null && break; sleep 3; done
grep -E "weights in RAM|elastic|expert cache|VRAM:" /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/$N.log | cut -c1-220
