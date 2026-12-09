#!/bin/bash
source /f/claude/v07pre/H/scripts/h_lib.sh
H=/f/claude/v07pre/H
echo "== d) ppl normal, profile"
for r in 1 2 3; do ppl $H/d_ppl/prof_f16_run$r "$NV" f16; done
for r in 1 2 3; do ppl $H/d_ppl/prof_q8_run$r "$NV" q8; done
echo "== e) HOST_GB"
for g in 2.14 3.20; do
  for r in 1 2 3; do matrix $H/e_hostgb/prof_host${g}_run$r "$NV" q8 32768 INKWELL_HOST_GB=$g; done
  matrix $H/e_hostgb/off_host${g}_run1 "$NV" q8 32768 INKWELL_HOST_GB=$g INKWELL_EXPERT_PROFILE=off
done
echo "== f) extra points of the curve (1 run each)"
for g in 0.36 0.72; do
  matrix $H/e_hostgb/prof_host${g}_run1 "$NV" q8 32768 INKWELL_HOST_GB=$g
  matrix $H/e_hostgb/off_host${g}_run1 "$NV" q8 32768 INKWELL_HOST_GB=$g INKWELL_EXPERT_PROFILE=off
done
nvidia-smi > $H/nvidia_smi_after.txt
echo "ALL_DONE"
