#!/usr/bin/env bash
# run-to-run noise of ppl: q8 off/on alternated, two more each
until grep -q "run_c done" /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/run.log; do sleep 60; done
BIN='F:\claude\b-elastic\release\inkwell.exe'
export TMP='F:\Claude-Data\F--GitHub-Inference\strata-opt\tmp' TEMP="$TMP"
cd /f/GitHub/Inference
for r in 2 3; do for m in off on; do
  if [ $m = off ]; then export INKWELL_NO_ELASTIC=1; else unset INKWELL_NO_ELASTIC; fi
  "$BIN" ppl --model models/Inkling-2-Mini-official-NVFP4.gguf --corpus 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp' --n 32768 --kv q8 --ref 'F:/Claude-Data/F--GitHub-Inference/bench-corpus/ref_q8xl_32k.bin' > /f/Claude-Data/F--GitHub-Inference/strata-opt/quality/ppl-q8-$m-r$r.log 2>&1
  echo "[$(date '+%T')] ppl q8 $m r$r: $(grep -E '^vs reference' /f/Claude-Data/F--GitHub-Inference/strata-opt/quality/ppl-q8-$m-r$r.log | cut -c1-70)" >> /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/run.log
done; done
echo "[$(date '+%T')] rep done" >> /f/Claude-Data/F--GitHub-Inference/strata-opt/raw/run.log
