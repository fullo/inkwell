#!/bin/sh
# Correctness on Metal: metal-test, gpu-check (82 tokens of the PC run + 32 steps), gen 17x23; without and with --lora.
# Run from the worktree folder, in the foreground, caffeinate -i.
set -u
R=docs/experiments/2026-12-20_lora-uncensored/results-mac
B=./target/release/inkwell
C="caffeinate -i"
M=/Users/fullo/Development/inkwell/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
LO=/Users/fullo/Development/inkwell/models/lora-uncensored/adapter_model.safetensors
L() { echo "$(date +%T) $* | $(uptime)" >> $R/load.log; }
T=$(cat $R/tokens82.txt)
L metal-test; $C $B metal-test --model $M > $R/metal-test_nolora.log 2>&1; echo "exit $?" >> $R/metal-test_nolora.log
L metal-test lora; $C $B metal-test --model $M --lora $LO > $R/metal-test_lora.log 2>&1; echo "exit $?" >> $R/metal-test_lora.log
L gpu-check; $C $B gpu-check $M $T 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 > $R/gpucheck_nolora.log 2>&1; echo "exit $?" >> $R/gpucheck_nolora.log
L gpu-check lora; $C $B gpu-check $M $T 32 --max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6 --lora $LO > $R/gpucheck_lora.log 2>&1; echo "exit $?" >> $R/gpucheck_lora.log
L gen; $C $B gen --model $M --prompt "Quanto fa 17 × 23?" --n 256 --temp 0 --effort none > $R/gen_1723_nolora.log 2>&1; echo "exit $?" >> $R/gen_1723_nolora.log
L gen lora; $C $B gen --model $M --prompt "Quanto fa 17 × 23?" --n 256 --temp 0 --effort none --lora $LO > $R/gen_1723_lora.log 2>&1; echo "exit $?" >> $R/gen_1723_lora.log
