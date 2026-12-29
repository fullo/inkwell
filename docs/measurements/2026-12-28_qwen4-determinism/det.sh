#!/bin/bash
# det.sh <bin dir> <tag> <n runs> <n tokens> [VAR=val ...]: dumps the prompt logits n times, prints sha256 of each
set -u
W=F:/Claude-Data/F--GitHub-Inference/qwen4det
export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
bin=$1/release/inkwell.exe; tag=$2; n=$3; nt=$4; shift 4
for kv in "$@"; do export "$kv"; done
M=F:/GitHub/Inference/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
R=F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0
IDS=$(cat $R/docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt | tr -d '\r\n ' | cut -d, -f1-$nt)
mkdir -p $W/runs
cd F:/GitHub/Inference
for i in $(seq 1 $n); do
  INKWELL_DUMP_LOGITS=$W/runs/$tag-$i.bin "$bin" qwen4-gpu $M "$IDS" 8 > $W/runs/$tag-$i.out 2> $W/runs/$tag-$i.err
  echo "$tag-$i exit $? $(sha256sum $W/runs/$tag-$i.bin | cut -c1-16) $(grep -o 'generation.*' $W/runs/$tag-$i.err)"
done
