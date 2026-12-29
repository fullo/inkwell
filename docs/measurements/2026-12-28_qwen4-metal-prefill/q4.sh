#!/bin/bash
# Harness for the Qwen4 Metal work (the Mac counterpart of ../2026-12-28_qwen4-prefill/q4.sh).
# Usage: q4.sh <cmd> <inkwell binary> <out prefix> [extra env as VAR=val ...]; run from the repository root.
#   inkling : Inkling IQ3 logprobs (18-token prompt, 32 generated, top 10), for the byte-for-byte check
#   kld     : Qwen4 GPU vs CPU reference on the 93-token prompt (INKWELL_Q4_CHECK=93)
#   kld387  : the same on the 387-token text
#   kld2300 : the same on the 2300-token text, with the NLL from 2052 (QSA selects)
#   ppl     : perplexity of the 387-token text (NLL from position 0)
#   qsa     : NLL from position 2052 of the 2300-token text
#   pre2300 : the 2300-token text, prompt only (the last row through the output)
#   speed   : "The capital of France is", greedy 128 tokens
set -u
cmd=$1; bin=$2; out=$3; shift 3
for kv in "$@"; do export "$kv"; done
MO=${MODELS:-models}
M=$MO/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
D=docs/measurements
IDS387=$(tr -d '\r\n ' < $D/2026-12-27_qwen4-oracle/prompt-ids.txt)
IDS93=$(echo "$IDS387" | cut -d, -f1-93)
IDS2300=$(tr -d '\r\n ' < $D/2026-12-27_qwen4-metal/qsa-ids.txt)
case $cmd in
  inkling) "$bin" logprobs --model $MO/Inkling-2-Mini-UD-IQ2_XXS.gguf --tokens "$(cat $D/2026-12-28_qwen4-metal-prefill/ink_ids.txt)" --top 10 --gen 32 > "$out.out" 2> "$out.err" ;;
  kld) INKWELL_Q4_CHECK=93 "$bin" qwen4-gpu $M "$IDS93" 8 > "$out.out" 2> "$out.err" ;;
  kld387) INKWELL_Q4_CHECK=387 "$bin" qwen4-gpu $M "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  kld2300) INKWELL_NLL_FROM=2052 INKWELL_Q4_CHECK=2300 "$bin" qwen4-gpu $M "$IDS2300" 1 > "$out.out" 2> "$out.err" ;;
  ppl) INKWELL_NLL_FROM=0 "$bin" qwen4-gpu $M "$IDS387" 1 > "$out.out" 2> "$out.err" ;;
  qsa) INKWELL_NLL_FROM=2052 "$bin" qwen4-gpu $M "$IDS2300" 1 > "$out.out" 2> "$out.err" ;;
  pre2300) "$bin" qwen4-gpu $M "$IDS2300" 1 > "$out.out" 2> "$out.err" ;;
  speed) "$bin" qwen4-gpu $M 760,6511,314,9338,369 128 > "$out.out" 2> "$out.err" ;;
  *) echo "unknown $cmd"; exit 2 ;;
esac
echo "exit $?" >> "$out.err"
