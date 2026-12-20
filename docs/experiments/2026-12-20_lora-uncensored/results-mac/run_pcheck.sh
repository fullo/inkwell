#!/bin/sh
# pcheck (prompt in chunks + decode vs CPU): also checks lora_o in prefill.rs
set -u
R=docs/experiments/2026-12-20_lora-uncensored/results-mac
B=./target/release/inkwell
C="caffeinate -i"
M=/Users/fullo/Development/inkwell/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
LO=/Users/fullo/Development/inkwell/models/lora-uncensored/adapter_model.safetensors
L() { echo "$(date +%T) $* | $(uptime)" >> $R/load.log; }
T=$(cat $R/tokens82.txt)
L pcheck; $C $B pcheck $M $T 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 > $R/pcheck_nolora.log 2>&1; echo "exit $?" >> $R/pcheck_nolora.log
L pcheck lora; $C $B pcheck $M $T 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 --lora $LO > $R/pcheck_lora.log 2>&1; echo "exit $?" >> $R/pcheck_lora.log
