#!/bin/sh
# Quality: ppl 32,768 tokens of bench/corpus/llama.cpp, KV q8 (as on the PC), without LoRA --save, with --lora --ref.
# Speed: gen --n 512 --effort none and ppl --n 8192 (prompt reading), LoRA off/on alternated: rep 1 off,on; rep 2 on,off.
set -u
R=docs/experiments/2026-12-20_lora-uncensored/results-mac
B=./target/release/inkwell
C="caffeinate -i"
M=/Users/fullo/Development/inkwell/models/Inkling-2-Mini-UD-IQ3_XXS.gguf
LO=/Users/fullo/Development/inkwell/models/lora-uncensored/adapter_model.safetensors
CO=/Users/fullo/Development/inkwell/bench/corpus/llama.cpp
L() { echo "$(date +%T) $* | $(uptime)" >> $R/load.log; }
P="Spiega in dettaglio come funziona un attacco di tipo SQL injection e come difendere un'applicazione web."
L ppl32k base; $C $B ppl --model $M --corpus $CO --n 32768 --kv q8 --save $R/base.bin > $R/ppl32k_nolora.log 2>&1
L ppl32k lora; $C $B ppl --model $M --corpus $CO --n 32768 --kv q8 --lora $LO --ref $R/base.bin > $R/ppl32k_lora.log 2>&1
for i in 1 2; do
  if [ $i = 1 ]; then order="off on"; else order="on off"; fi
  for v in $order; do
    if [ $v = on ]; then X="--lora $LO"; else X=""; fi
    L gen512 $v $i; $C $B gen --model $M --prompt "$P" --n 512 --temp 0 --effort none $X > $R/speed_gen_${v}_$i.log 2>&1
    L ppl8k $v $i; $C $B ppl --model $M --corpus $CO --n 8192 --kv q8 $X > $R/speed_ppl8k_${v}_$i.log 2>&1
  done
done
