#!/bin/sh
# #65 INKWELL_METAL_ATTN_T (prompt attention on the Metal 4 matrix units). A/B alternated three times (off/on, on/off,
# off/on): metal-prefill at 2,000 tokens (chunks against one token at a time: KL, 16 greedy tokens), IQ3 and IQ2;
# at 32,000 tokens only the chunked path (INKWELL_METAL_CHUNKED_ONLY=1), IQ3. Then perplexity, IQ3, with and without:
# 4,000 tokens of docs/storia.md (chunks against one token at a time) and 32,000 tokens of docs/storia.md +
# docs/history.md in chunks only. Run from the repository folder, in the foreground, one at a time, caffeinate -i.
set -u
D=docs/measurements/2026-12-13_v0.8-mac-m5
B=./target/release/inkwell
C="caffeinate -i"
L() { echo "$(date +%T) $* | $(uptime)" >> $D/load.log; }
git show HEAD:docs/storia.md > $D/storia.tmp
git show HEAD:docs/storia.md HEAD:docs/history.md > $D/long.tmp
for i in 1 2 3; do
  if [ $i = 2 ]; then order="on off"; else order="off on"; fi
  for m in IQ3 IQ2; do
    M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
    for v in $order; do
      if [ $v = on ]; then E=1; else E=0; fi
      L prefill2k attn_t=$v $i $m; INKWELL_METAL_ATTN_T=$E $C $B metal-prefill --model $M --tokens 2000 > $D/attn_t/prefill2k-$m-$v-$i.log 2>&1
    done
  done
  M=models/Inkling-2-Mini-UD-IQ3_XXS.gguf
  for v in $order; do
    if [ $v = on ]; then E=1; else E=0; fi
    L prefill32k attn_t=$v $i IQ3; INKWELL_METAL_CHUNKED_ONLY=1 INKWELL_METAL_ATTN_T=$E $C $B metal-prefill --model $M --tokens 32000 > $D/attn_t/prefill32k-IQ3-$v-$i.log 2>&1
  done
done
M=models/Inkling-2-Mini-UD-IQ3_XXS.gguf
for v in off on; do
  if [ $v = on ]; then E=1; else E=0; fi
  L ppl4k attn_t=$v IQ3; INKWELL_METAL_ATTN_T=$E $C $B metal-ppl --model $M --file $D/storia.tmp --tokens 4000 > $D/attn_t/ppl4k-IQ3-$v.log 2>&1
  L ppl32k attn_t=$v IQ3; INKWELL_METAL_PPL_CHUNKS_ONLY=1 INKWELL_METAL_ATTN_T=$E $C $B metal-ppl --model $M --file $D/long.tmp --tokens 32000 > $D/attn_t/ppl32k-IQ3-$v.log 2>&1
done
rm -f $D/storia.tmp $D/long.tmp
