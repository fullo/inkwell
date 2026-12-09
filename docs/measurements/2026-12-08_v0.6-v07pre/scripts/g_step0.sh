#!/bin/bash
source /f/claude/v07pre/scripts/g_lib.sh
D=$G/step0
for r in 1 2 3; do ppl $D/nv_f16_run$r "$NV" f16; done
for r in 1 2 3; do ppl $D/nv_q8_run$r "$NV" q8; done
for r in 1 2; do ppl $D/nv_f16_nosplitk_run$r "$NV" f16 INKWELL_NO_SPLITK=1; done
echo STEP0DONE
