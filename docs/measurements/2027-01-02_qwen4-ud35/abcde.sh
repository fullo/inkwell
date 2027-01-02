#!/bin/bash
# The isolation runs after the UD-Q3_K_XL KLD went over 0.001, one at a time.
H=$(cd "$(dirname "$0")" && pwd); R=$H/runs; X=F:/claude/b-010/release/inkwell.exe; Q=F:/GitHub/Inference/models/qwen4/Qwen4-35B-A3B
bash $H/q4.sh kld    $X $Q-UD-IQ4_XS-00001-of-00002.gguf  $R/iq4xs_kld
bash $H/q4.sh kldtok $X $Q-UD-Q3_K_XL-00001-of-00002.gguf $R/q3kxl_kldtok
bash $H/q4.sh kld    $X $Q-UD-Q3_K_XL-00001-of-00002.gguf $R/q3kxl_kld_nolru_nograph INKWELL_Q4_NO_LRU=1 INKWELL_NO_GRAPH=1
bash $H/q4.sh kld    $X $Q-UD-Q4_K_XL-00001-of-00002.gguf $R/q4kxl_kld
bash $H/q4.sh kld    $X $Q-UD-Q3_K_XL-00001-of-00002.gguf $R/q3kxl_kld_r2
bash $H/q4.sh kld    $X $Q-UD-Q3_K_XL-00001-of-00002.gguf $R/q3kxl_kld_r3
bash $H/kldsum.sh $R/q3kxl_kld.out $R/iq4xs_kld.out $R/q3kxl_kldtok.out $R/q3kxl_kld_nolru_nograph.out $R/q4kxl_kld.out $R/q3kxl_kld_r2.out $R/q3kxl_kld_r3.out
(cd $R && sha256sum q3kxl_kld.out q3kxl_kld_r2.out q3kxl_kld_r3.out)
grep -h "exit" $R/*.err | sort | uniq -c
