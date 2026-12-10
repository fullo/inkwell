#!/bin/bash
# Measure I: copy of the experts in RAM to VRAM during prompt reading (perf/stage-experts dbb4aec).
source /f/claude/v07pre/H/scripts/i_lib.sh
I=/f/claude/v07pre/I; mkdir -p $I/ppl $I/matrix $I/hostgb
nvidia-smi > $I/nvidia_smi_before.txt
echo "== ppl NO_SPLITK"
ppl $I/ppl/stage_f16_nosplitk "$NV" f16 INKWELL_NO_SPLITK=1
ppl $I/ppl/stage_q8_nosplitk "$NV" q8 INKWELL_NO_SPLITK=1
ppl $I/ppl/nostage_q8_nosplitk "$NV" q8 INKWELL_NO_SPLITK=1 INKWELL_NO_STAGE_EXPERTS=1
echo "== matrix"
for r in 1 2 3; do matrix $I/matrix/stage_run$r "$NV" q8 32768; done
for r in 1 2 3; do matrix $I/matrix/nostage_run$r "$NV" q8 32768 INKWELL_NO_STAGE_EXPERTS=1; done
echo I_DONE
