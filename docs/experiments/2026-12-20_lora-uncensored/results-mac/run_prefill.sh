#!/bin/sh
# Prompt reading in chunks: on Metal `inkwell ppl` reads one token at a time (eval_nll), so the prompt path is timed
# with metal-ppl in chunks only (INKWELL_METAL_PPL_CHUNKS_ONLY=1), 8,000 tokens of docs/storia.md + docs/history.md,
# LoRA off/on alternated (rep 1 off,on; rep 2 on,off).
set -u
R=docs/experiments/2026-12-20_lora-uncensored/results-mac
B=./target/release/inkwell
C="caffeinate -i"
M=/Users/fullo/Development/inkwell/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
LO=/Users/fullo/Development/inkwell/models/lora-uncensored/adapter_model.safetensors
L() { echo "$(date +%T) $* | $(uptime)" >> $R/load.log; }
git show HEAD:docs/storia.md HEAD:docs/history.md > $R/long.tmp
for i in 1 2; do
  if [ $i = 1 ]; then order="off on"; else order="on off"; fi
  for v in $order; do
    if [ $v = on ]; then X="--lora $LO"; else X=""; fi
    L prefill8k $v $i; INKWELL_METAL_PPL_CHUNKS_ONLY=1 $C $B metal-ppl --model $M --file $R/long.tmp --tokens 8000 $X > $R/speed_prefill8k_${v}_$i.log 2>&1
  done
done
rm -f $R/long.tmp
