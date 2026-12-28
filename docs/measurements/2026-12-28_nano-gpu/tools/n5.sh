#!/bin/bash
# n5.sh <cmd> <bin dir> <out prefix> [VAR=val ...]: Mistral 5 Nano GPU runs
#   kld371  : GPU vs CPU reference on the 371-token oracle prompt (INKWELL_N5_CHECK=371), dense attention
#   kld64   : the same with the indexer budget lowered to 64 cells (INKWELL_NANO_TOPK=64), so that the selection runs
#   dump    : the prompt logits of the GPU path (INKWELL_DUMP_LOGITS), for tools/kld.py against llama.cpp and the oracle
#   prompt  : the 371-token prompt, one token generated (prompt speed)
#   b12k    : build.md, 3138 tokens, one token generated
#   speed   : "The capital of France is", greedy 64 tokens
set -u
W=F:/Claude-Data/F--GitHub-Inference
export TMP=$W/nano/tmp TEMP=$W/nano/tmp TMPDIR=$W/nano/tmp
cmd=$1; bin=$2/release/inkwell.exe; out=$3; shift 3
for kv in "$@"; do export "$kv"; done
M=F:/GitHub/Inference/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
IDS=F:/GitHub/Inference/.claude/worktrees/admiring-hertz-8c3bce/docs/measurements/2026-12-28_nano-oracle/prompt-ids.txt
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > "$out.gpu0"
case $cmd in
  kld371) INKWELL_N5_CHECK=371 "$bin" mistral5-gpu $M @$IDS 8 > "$out.out" 2> "$out.err" ;;
  kld64) INKWELL_NANO_TOPK=64 INKWELL_N5_CHECK=371 "$bin" mistral5-gpu $M @$IDS 8 > "$out.out" 2> "$out.err" ;;
  dump) INKWELL_DUMP_LOGITS=$out.bin "$bin" mistral5-gpu $M @$IDS 1 > "$out.out" 2> "$out.err" ;;
  prompt) "$bin" mistral5-gpu $M @$IDS 1 > "$out.out" 2> "$out.err" ;;
  b12k) "$bin" mistral5-gpu $M "$(tr -d '\r\n ' < $W/nano/run/ink-build12k.txt)" 1 > "$out.out" 2> "$out.err" ;;
  speed) "$bin" mistral5-gpu $M 1,2599,9056,1398,10188,1460 64 > "$out.out" 2> "$out.err" ;;
  *) echo "unknown $cmd"; exit 2 ;;
esac
echo "exit $?" >> "$out.err"