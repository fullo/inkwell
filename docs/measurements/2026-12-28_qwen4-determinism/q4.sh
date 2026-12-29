#!/bin/bash
# Harness for the Qwen4 CUDA work. Usage: q4.sh <cmd> <bin dir> <out prefix> [extra env as VAR=val ...]
#   inkling : Inkling IQ3 logprobs (373 tokens + 32 generated), for the byte-for-byte check
#   kld     : Qwen4 GPU vs CPU reference on the 93-token prompt (INKWELL_Q4_CHECK=93)
#   ppl     : Qwen4 GPU perplexity on the 387-token text (NLL from position 0)
#   qsa     : NLL from position 2052 of the 2300-token text (QSA selects blocks)
#   kldqsa  : as kld with the QSA budget lowered to 16 tokens (INKWELL_QSA_TOPK), so that the selection runs
#   speed   : "The capital of France is", greedy 128 tokens
set -u
W=F:/Claude-Data/F--GitHub-Inference/qwen4det
export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
cmd=$1; bin=$2/release/inkwell.exe; out=$3; shift 3
for kv in "$@"; do export "$kv"; done
M=F:/GitHub/Inference/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
IDS387=$(cat F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-27_qwen4-oracle/prompt-ids.txt | tr -d '\r\n ')
IDS93=$(echo "$IDS387" | cut -d, -f1-93)
cd F:/GitHub/Inference
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$out.gpu0"
case $cmd in
  inkling) "$bin" logprobs --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --tokens "$(cat F:/Claude-Data/F--GitHub-Inference/qwen4b/ink_ids.txt | tr -d '\r\n')" --top 5 --gen 32 > "$out.out" 2> "$out.err" ;;
  kld2300) INKWELL_NLL_FROM=2052 INKWELL_Q4_CHECK=2300 "$bin" qwen4-gpu $M "$(tr -d '\r\n ' < F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-27_qwen4-metal/qsa-ids.txt)" 1 > "$out.out" 2> "$out.err" ;;
  kld387) INKWELL_Q4_CHECK=387 "$bin" qwen4-gpu $M "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  kld) INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu $M "$IDS93" 8 > "$out.out" 2> "$out.err" ;;
  ppl) INKWELL_NLL_FROM=0 "$bin" qwen4-gpu $M "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  pre2300) "$bin" qwen4-gpu $M "$(tr -d '\r\n ' < F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-27_qwen4-metal/qsa-ids.txt)" 1 > "$out.out" 2> "$out.err" ;;
  qsa) INKWELL_NLL_FROM=2052 "$bin" qwen4-gpu $M "$(tr -d '\r\n ' < F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-27_qwen4-metal/qsa-ids.txt)" 1 > "$out.out" 2> "$out.err" ;;
  kldqsa) INKWELL_QSA_TOPK=16 INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu $M "$IDS93" 8 > "$out.out" 2> "$out.err" ;;
  speed) "$bin" qwen4-gpu $M 760,6511,314,9338,369 128 > "$out.out" 2> "$out.err" ;;
  *) echo "unknown $cmd"; exit 2 ;;
esac
echo "exit $?" >> "$out.err"
