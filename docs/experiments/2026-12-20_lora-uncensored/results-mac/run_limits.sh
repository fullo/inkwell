#!/bin/sh
# gpu-check and pcheck again with the limits of docs/testing.md (the first run gave no limits: summary only)
set -u
R=docs/experiments/2026-12-20_lora-uncensored/results-mac
B=./target/release/inkwell
C="caffeinate -i"
M=/Users/fullo/Development/inkwell/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
LO=/Users/fullo/Development/inkwell/models/lora-uncensored/adapter_model.safetensors
LIM="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
L() { echo "$(date +%T) $* | $(uptime)" >> $R/load.log; }
T=$(cat $R/tokens82.txt)
for c in gpu-check pcheck; do
  n=$(echo $c | tr -d -); [ $n = gpucheck ] || n=pcheck
  L $c limits; $C $B $c $M $T 32 $LIM > $R/${n}_nolora.log 2>&1; echo "exit $?" >> $R/${n}_nolora.log
  L $c limits lora; $C $B $c $M $T 32 $LIM --lora $LO > $R/${n}_lora.log 2>&1; echo "exit $?" >> $R/${n}_lora.log
done
