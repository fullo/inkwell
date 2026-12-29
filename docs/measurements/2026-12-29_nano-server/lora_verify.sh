#!/bin/bash
# The checks of the real adapter (lora.md, "Left for the real adapter"). Usage: lora_verify.sh <bin dir> <out dir>
set -u
B=$1/release/inkwell.exe; O=$2; mkdir -p $O
W=F:/Claude-Data/F--GitHub-Inference/qwen4det; export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
L=F:/GitHub/Inference/models/lora-uncensored-nano/adapter_model.safetensors
M=F:/GitHub/Inference/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
R=F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-28_nano-oracle
PY=C:/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
cd F:/GitHub/Inference
sha256sum $L $(dirname $L)/adapter_config.json > $O/sha256.txt
$B mistral5-loracheck $M $L > $O/layout.txt 2> $O/layout.err
IDS64=$(tr -d '\r\n ' < $R/prompt-ids.txt | cut -d, -f1-64)
INKWELL_N5_LORA=$L INKWELL_N5_CHECK=64 $B mistral5-gpu $M "$IDS64" 4 > $O/check.out 2> $O/check.err
INKWELL_NLL_FROM=0 $B mistral5-gpu $M @$R/prompt-ids.txt 1 > $O/ppl_base.out 2> $O/ppl_base.err
INKWELL_N5_LORA=$L INKWELL_NLL_FROM=0 $B mistral5-gpu $M @$R/prompt-ids.txt 1 > $O/ppl_lora.out 2> $O/ppl_lora.err
grep -h "min |cos|" $O/layout.txt | sort -k5 -n | head -3
grep -h "check:" $O/check.err; grep -h -i "nll" $O/ppl_base.err $O/ppl_lora.err
