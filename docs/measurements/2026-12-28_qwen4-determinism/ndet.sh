#!/bin/bash
# ndet.sh <bin dir> <tag> <n runs> [VAR=val ...]: Nano prompt logits (371 tokens) n times, sha256 of each
set -u
W=F:/Claude-Data/F--GitHub-Inference/qwen4det
export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
bin=$1/release/inkwell.exe; tag=$2; n=$3; shift 3
for kv in "$@"; do export "$kv"; done
M=F:/GitHub/Inference/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
IDS=F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-28_nano-oracle/prompt-ids.txt
mkdir -p $W/runs; cd F:/GitHub/Inference
for i in $(seq 1 $n); do
  INKWELL_DUMP_LOGITS=$W/runs/$tag-$i.bin "$bin" mistral5-gpu $M @$IDS 8 > $W/runs/$tag-$i.out 2> $W/runs/$tag-$i.err
  echo "$tag-$i exit $? $(sha256sum $W/runs/$tag-$i.bin | cut -c1-16) $(grep -o 'generation.*' $W/runs/$tag-$i.err)"
done
