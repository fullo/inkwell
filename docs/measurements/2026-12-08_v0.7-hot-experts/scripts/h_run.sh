#!/bin/bash
# Measure H: experts in RAM chosen by frequency (perf/hot-experts-vram 4341100 + profile from measure F), precise NVFP4.
source /f/claude/v07pre/H/scripts/h_lib.sh
H=/f/claude/v07pre/H
mkdir -p $H/a_off $H/b_prof $H/c_nosplitk $H/d_ppl $H/e_hostgb
nvidia-smi > $H/nvidia_smi_before.txt
echo "== a) profile off"; for r in 1 2 3; do matrix $H/a_off/matrix_q8_32k_run$r "$NV" q8 32768 INKWELL_EXPERT_PROFILE=off; done
echo "== b) built-in profile"; for r in 1 2 3; do matrix $H/b_prof/matrix_q8_32k_run$r "$NV" q8 32768; done
echo "== c) NO_SPLITK f16"
ppl $H/c_nosplitk/off_f16_nosplitk_run1 "$NV" f16 INKWELL_EXPERT_PROFILE=off INKWELL_NO_SPLITK=1
ppl $H/c_nosplitk/prof_f16_nosplitk_run1 "$NV" f16 INKWELL_NO_SPLITK=1
echo "C_DONE"
