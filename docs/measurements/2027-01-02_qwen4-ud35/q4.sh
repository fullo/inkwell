#!/bin/bash
# Harness for the 0.10.0 release checks. Usage: q4.sh <cmd> <inkwell.exe> <model gguf (part 1)> <out prefix> [VAR=val ...]
#   inkling : Inkling IQ3_XXS logprobs (373 tokens + 32 generated), byte-for-byte check between builds (model arg ignored)
#   kld     : Qwen4 GPU vs CPU reference on the 93-token prompt (INKWELL_Q4_CHECK=93), prompt in chunks
#   kldtok  : as kld, the prompt one token at a time (decode path, no chunks)
#   kld387  : GPU vs CPU reference on the 387-token text, prompt in chunks
#   ppl     : perplexity on the 387-token text (NLL from position 0), prompt in chunks
#   qsa     : NLL from position 2052 of the 2300-token text, prompt in chunks
#   pre2300 : prompt read of the 2300-token text, in chunks (speed)
#   speed   : "The capital of France is", greedy 128 tokens
set -u
W=F:/Claude-Data/F--GitHub-Inference/v010
export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
cmd=$1; bin=$2; M=$3; out=$4; shift 4
for kv in "$@"; do export "$kv"; done
D=$(cd "$(dirname "$0")/.." && pwd)
IDS387=$(tr -d '\r\n ' < "$D/2026-12-27_qwen4-oracle/prompt-ids.txt")
IDS93=$(echo "$IDS387" | cut -d, -f1-93)
IDS2300=$(tr -d '\r\n ' < "$D/2026-12-27_qwen4-metal/qsa-ids.txt")
cd F:/GitHub/Inference
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$out.gpu0"
case $cmd in
  inkling) "$bin" logprobs --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --tokens "$(tr -d '\r\n' < $W/../qwen4b/ink_ids.txt)" --top 5 --gen 32 > "$out.out" 2> "$out.err" ;;
  kld) INKWELL_Q4_PREFILL=1 INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu "$M" "$IDS93" 8 > "$out.out" 2> "$out.err" ;;
  kldtok) INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu "$M" "$IDS93" 8 > "$out.out" 2> "$out.err" ;;
  kld387) INKWELL_Q4_PREFILL=1 INKWELL_Q4_CHECK=387 "$bin" qwen4-gpu "$M" "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  ppl) INKWELL_Q4_PREFILL=1 INKWELL_NLL_FROM=0 "$bin" qwen4-gpu "$M" "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  qsa) INKWELL_Q4_PREFILL=1 INKWELL_NLL_FROM=2052 "$bin" qwen4-gpu "$M" "$IDS2300" 1 > "$out.out" 2> "$out.err" ;;
  pre2300) INKWELL_Q4_PREFILL=1 "$bin" qwen4-gpu "$M" "$IDS2300" 1 > "$out.out" 2> "$out.err" ;;
  speed) "$bin" qwen4-gpu "$M" 760,6511,314,9338,369 128 > "$out.out" 2> "$out.err" ;;
  *) echo "unknown $cmd"; exit 2 ;;
esac
echo "exit $?" >> "$out.err"
nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$out.gpu1"
