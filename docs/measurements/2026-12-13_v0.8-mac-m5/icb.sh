#!/bin/sh
# #66 INKWELL_METAL_ICB: A/B alternated three times (off/on, on/off, off/on), writing 128 tokens, both models;
# then the NLL of every position, one token at a time, with and without ICB (must be the same bits).
# Run from the repository folder, in the foreground, one command at a time, under caffeinate -i.
set -u
D=docs/measurements/2026-12-13_v0.8-mac-m5
B=./target/release/inkwell
C="caffeinate -i"
L() { echo "$(date +%T) $* | $(uptime)" >> $D/load.log; }
# the text: docs/storia.md at the commit of env.json
git show HEAD:docs/storia.md > $D/storia-text.md.tmp
for i in 1 2 3; do
  for m in IQ3 IQ2; do
    M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
    if [ $i = 2 ]; then order="on off"; else order="off on"; fi
    for v in $order; do
      if [ $v = on ]; then E=1; else E=0; fi
      L gen icb=$v $i $m; INKWELL_METAL_ICB=$E $C $B metal-gen --model $M --tokens 128 > $D/icb/gen-$m-$v-$i.log 2>&1
    done
  done
done
for m in IQ3 IQ2; do
  M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
  for v in off on; do
    if [ $v = on ]; then E=1; else E=0; fi
    L ppl icb=$v $m; INKWELL_METAL_ICB=$E INKWELL_METAL_PPL_DUMP=$D/icb/nll-$m-$v.tsv $C $B metal-ppl --model $M --file $D/storia-text.md.tmp --tokens 2000 > $D/icb/ppl-$m-$v.log 2>&1
  done
done
rm -f $D/storia-text.md.tmp
