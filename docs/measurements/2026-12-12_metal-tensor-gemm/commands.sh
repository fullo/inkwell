#!/bin/sh
# Prompt GEMMs on the Metal 4 matrix units (M5 Pro, 24 GB): the commands behind results.md, run from the repository
# folder, detached from the session, one at a time, under caffeinate. Three binaries:
#   base  = main 7536051 (v0.7.4), split = this change (default), half = the first version of the change with plain
#   half operands (same arithmetic as INKWELL_METAL_TENSOR_HALF=1 today)
set -u
D=docs/measurements/2026-12-12_metal-tensor-gemm
C="caffeinate -dims"
L() { echo "$(date +%T) $* | $(uptime)" >> $D/load.log; }
# the text of the perplexity runs: docs/storia.md as it is at 7536051 (the same text for every binary)
git show 7536051:docs/storia.md > storia-7536051.md
for b in base split half; do
  for m in IQ3 IQ2; do
    M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
    L gpu-check $b $m; $C ./inkwell-$b gpu-check $M 371,151451,149879,151194,149884 8 > $D/$b/gpu-check-$m.log 2>&1
    for kv in f16 q8; do
      L ppl $b $m $kv; INKWELL_KV=$kv $C ./inkwell-$b metal-ppl --model $M --file storia-7536051.md --tokens 4000 > $D/$b/ppl-$m-$kv.log 2>&1
    done
  done
done
for b in split half; do
  for m in IQ3 IQ2; do L metal-test $b $m; $C ./inkwell-$b metal-test --model models/Inkling-2-Mini-UD-${m}_XXS.gguf > $D/$b/metal-test-$m.log 2>&1; done
done
# A/B alternated three times (base/new, new/base, base/new), for new = split and, in an earlier block, new = half:
# prompt of 2,000 tokens (in chunks against one token at a time, KL) and writing 128 tokens
for new in split half; do
  for i in 1 2 3; do
    for m in IQ3 IQ2; do
      M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
      if [ $i = 2 ]; then order="$new base"; else order="base $new"; fi
      for b in $order; do
        L prefill $i $b $m; $C ./inkwell-$b metal-prefill --model $M --tokens 2000 > $D/$b/prefill-$m-$i.log 2>&1
        L gen $i $b $m; $C ./inkwell-$b metal-gen --model $M --tokens 128 > $D/$b/gen-$m-$i.log 2>&1
      done
    done
  done
done
# base/ keeps the A/B block run against split (the block against half gave the same base numbers within 0.1%)
