#!/bin/bash
# INKWELL_Q4_ROUTER_AT=P: the router logits of every layer at position P, CPU reference and GPU, on the 93-token
# check (token by token, INKWELL_NO_GRAPH=1 so that the GPU can copy them back mid-token).
# usage: run.sh <inkwell.exe> <model gguf> <P> <out prefix>
set -u
W=F:/Claude-Data/F--GitHub-Inference/v010; export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
H=$(cd "$(dirname "$0")" && pwd)
IDS93=$(tr -d '\r\n ' < "$H/../2026-12-27_qwen4-oracle/prompt-ids.txt" | cut -d, -f1-93)
cd F:/GitHub/Inference
INKWELL_NO_GRAPH=1 INKWELL_Q4_ROUTER_AT=$3 INKWELL_Q4_CHECK=93 "$1" qwen4-gpu "$2" "$IDS93" 8 > "$4.out" 2> "$4.err"
echo "exit $?" >> "$4.err"
