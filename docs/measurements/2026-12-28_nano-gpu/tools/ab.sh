#!/bin/bash
# quiet-PC A/B of steps 2-4, each run 3 times interleaved
cd F:/Claude-Data/F--GitHub-Inference/nano-gpu
for r in 1 2 3; do
  ./n5.sh speed F:/claude/b-n5b runs/ab_s2_$r
  ./n5.sh speed F:/claude/b-n5d runs/ab_s3_$r
  ./n5.sh speed F:/claude/b-n5d runs/ab_s3ng_$r INKWELL_NO_GRAPH=1
done
for r in 1 2 3; do
  ./n5.sh prompt F:/claude/b-n5d runs/ab_p0_$r INKWELL_N5_CHUNK=0
  ./n5.sh prompt F:/claude/b-n5d runs/ab_p512_$r
  ./n5.sh b12k F:/claude/b-n5d runs/ab_b512_$r
done
echo done
