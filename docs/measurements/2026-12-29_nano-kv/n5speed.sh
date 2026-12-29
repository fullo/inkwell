#!/bin/bash
# Nano decode speed at 32K: "The capital of France is", greedy 64 tokens, KV f16 / mix / q8 alternated x3
W=F:/Claude-Data/F--GitHub-Inference/qwen4det; O=$W/n5speed; mkdir -p $O
export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
B=${1:-F:/claude/b-n5}/release/inkwell.exe
M=F:/GitHub/Inference/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
cd F:/GitHub/Inference
for i in 1 2 3; do for kv in f16 mix q8; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > $O/$kv-$i.gpu0
  INKWELL_CTX=32768 INKWELL_KV=$kv $B mistral5-gpu $M 1,2599,9056,1398,10188,1460 64 > $O/$kv-$i.out 2> $O/$kv-$i.err
done; done
for f in $O/*.err; do echo "$(basename $f .err) $(cat ${f%.err}.gpu0) $(grep -o '[0-9]* of 14336 experts' $f) $(grep -o 'generation.*tok/s)' $f)"; done | tee $O/summary.txt
