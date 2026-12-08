#!/bin/bash
# Measure H2: cold experts weighted by prompt reading too (b5c8537), matrix q8 32K, 3 runs per weight.
source /f/claude/v07pre/H/scripts/h2_lib.sh
H=/f/claude/v07pre/H/h2; mkdir -p $H/matrix
nvidia-smi > $H/nvidia_smi_before.txt
for w in 0 1 4; do for r in 1 2 3; do matrix $H/matrix/w${w}_q8_32k_run$r "$NV" q8 32768 INKWELL_EXPERT_PREFILL_WEIGHT=$w; done; done
echo MATRIX_DONE
