#!/bin/bash
# Step 3 (variants A, B, C with N=10) and step 4 (references), measure G.
source /f/claude/v07pre/scripts/g_lib.sh
mkdir -p $G/step3 $G/step4
build B_N10 6,7,8,9,10,11,12,13,14,15
build C_N10 23,22,21,20,19,18,5,4,3,2
for v in A_N10 B_N10 C_N10; do
  m="$(hy $v)"; D=$G/step3/$v; mkdir -p $D
  for r in 1 2 3; do matrix $D/matrix_q8_32k_run$r "$m" q8 32768; done
  for r in 1 2 3; do ppl $D/ppl_f16_run$r "$m" f16; done
  for r in 1 2 3; do ppl $D/ppl_q8_run$r "$m" q8; done
  ppl $D/ppl_f16_nosplitk_run1 "$m" f16 INKWELL_NO_SPLITK=1
done
D=$G/step4; 
for r in 1 2 3; do matrix $D/nvfp4_matrix_q8_32k_run$r "$NV" q8 32768; done
for r in 1 2 3; do matrix $D/iq3_matrix_q8_32k_run$r "$IQ3" q8 32768; done
for r in 1 2 3; do ppl $D/iq3_ppl_f16_run$r "$IQ3" f16; done
for r in 1 2 3; do ppl $D/iq3_ppl_q8_run$r "$IQ3" q8; done
ppl $D/iq3_ppl_f16_nosplitk_run1 "$IQ3" f16 INKWELL_NO_SPLITK=1
echo STEP34DONE
