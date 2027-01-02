#!/bin/bash
# Steps 3b-3d on the three files, one heavy process at a time (after the 93-token checks of abcde.sh).
H=$(cd "$(dirname "$0")" && pwd); R=$H/runs; X=F:/claude/b-010/release/inkwell.exe; Q=F:/GitHub/Inference/models/qwen4/Qwen4-35B-A3B
declare -A F=([iq4xs]=UD-IQ4_XS [q3kxl]=UD-Q3_K_XL [q4kxl]=UD-Q4_K_XL)
m() { echo $Q-${F[$1]}-00001-of-00002.gguf; }
for f in iq4xs q3kxl q4kxl; do
  for c in kld387 ppl qsa; do bash $H/q4.sh $c $X $(m $f) $R/${f}_$c; echo "$(date -u +%T) ${f}_$c done"; done
done
for r in 1 2 3; do for f in iq4xs q3kxl q4kxl; do bash $H/q4.sh speed $X $(m $f) $R/${f}_speed_r$r; echo "$(date -u +%T) ${f}_speed_r$r done"; done; done
for r in 1 2 3; do for f in iq4xs q3kxl q4kxl; do bash $H/q4.sh pre2300 $X $(m $f) $R/${f}_pre2300_r$r; echo "$(date -u +%T) ${f}_pre2300_r$r done"; done; done
for f in iq4xs q3kxl q4kxl; do bash $H/mem.sh $X $(m $f) $R/${f}_mem; echo "$(date -u +%T) ${f}_mem done"; done
grep -h "^exit" $R/*.err | sort | uniq -c
