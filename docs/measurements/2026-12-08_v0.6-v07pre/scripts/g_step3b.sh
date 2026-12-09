#!/bin/bash
# Step 3 (3): INKWELL_PT=1024 and 128K for variant B (best dNLL) and A (best top-1, all weights in VRAM).
source /f/claude/v07pre/scripts/g_lib.sh
for v in B_N10 A_N10; do
  m="$(hy $v)"; D=$G/step3/$v
  for r in 1 2 3; do matrix $D/matrix_q8_32k_pt1024_run$r "$m" q8 32768 INKWELL_PT=1024; done
  for r in 1 2 3; do matrix $D/matrix_q8_128k_run$r "$m" q8 131072; done
done
echo STEP3BDONE
