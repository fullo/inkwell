#!/bin/bash
# Inkling unchanged from 0.9.0 to 0.10.0: gpu-check, pcheck and logprobs with both binaries, fast mode (UD-IQ3_XXS).
# usage: run.sh <0.9.0 inkwell.exe> <0.10.0 inkwell.exe>
set -u
W=F:/Claude-Data/F--GitHub-Inference/v010; export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
H=$(cd "$(dirname "$0")" && pwd); R=$H/runs; mkdir -p $R
A=$1; B=$2
TOK=$(tr -d '\r\n' < "$H/../2026-12-21_splitk/scripts/check_tokens.txt")
IQ3=models/Inkling-2-Mini-UD-IQ3_XXS.gguf
TH="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
cd F:/GitHub/Inference
for v in A B; do
  [ $v = A ] && X=$A n=v090 || { X=$B; n=v0100; }
  for c in gpu-check pcheck; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader > $R/${n}_$c.gpu0
    INKWELL_KV=q8 "$X" $c $IQ3 "$TOK" 32 $TH > $R/${n}_$c.out 2> $R/${n}_$c.err; echo "exit $?" >> $R/${n}_$c.err
  done
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > $R/${n}_logprobs.gpu0
  "$X" logprobs --model $IQ3 --tokens "$(tr -d '\r\n' < $W/../qwen4b/ink_ids.txt)" --top 5 --gen 32 > $R/${n}_logprobs.out 2> $R/${n}_logprobs.err; echo "exit $?" >> $R/${n}_logprobs.err
done
(cd $R && sha256sum *.out > sha256.txt)
cat $R/sha256.txt
