#!/bin/bash
set -u
W=F:/Claude-Data/F--GitHub-Inference/qwen4det; export TMP=$W/tmp TEMP=$W/tmp TMPDIR=$W/tmp
B=F:/claude/b-n5/release/inkwell.exe
M=F:/GitHub/Inference/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
IDS=F:/GitHub/Inference/.claude/worktrees/sharp-davinci-0e6aa0/docs/measurements/2026-12-28_nano-oracle/prompt-ids.txt
cd F:/GitHub/Inference
for b in q8 q4; do INKWELL_N5_REF_KV=$b INKWELL_DUMP_LOGITS=$W/runs/ref_$b.bin $B mistral5-ref $M "$(tr -d "\r\n " < $IDS)" 1 > $W/runs/ref_$b.out 2> $W/runs/ref_$b.err; done
echo done
