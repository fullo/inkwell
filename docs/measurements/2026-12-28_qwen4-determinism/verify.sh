#!/bin/bash
W=F:/Claude-Data/F--GitHub-Inference/qwen4det; O=$W/v; mkdir -p $O
A=F:/claude/b-det0; B=F:/claude/b-det
for i in 1 2 3; do $W/q4.sh speed $A $O/speed_base_$i; $W/q4.sh speed $B $O/speed_fix_$i; done
for i in 1 2 3; do $W/q4.sh kld $B $O/kld_fix_$i; $W/q4.sh ppl $B $O/ppl_fix_$i; done
$W/q4.sh kld $A $O/kld_base_1; $W/q4.sh ppl $A $O/ppl_base_1
$W/q4.sh inkling $A $O/ink_base; $W/q4.sh inkling $B $O/ink_fix
echo done
