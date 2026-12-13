#!/bin/sh
# #61 per-kernel profile against the real time (build of this branch: ATTN_T on by default). IQ3 and IQ2:
# metal-gen 128 tokens + 32 profiled tokens; metal-prefill in chunks only, 2,000 and 32,000 tokens, profiled.
set -u
D=docs/measurements/2026-12-13_v0.8-mac-m5
B=./target/release/inkwell
C="caffeinate -i"
L() { echo "$(date +%T) $* | $(uptime)" >> $D/load.log; }
for m in IQ3 IQ2; do
  M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
  L profile gen $m; INKWELL_METAL_PROFILE=1 $C $B metal-gen --model $M --tokens 128 > $D/profile/gen-$m.log 2>&1
  for n in 2000 32000; do
    L profile prefill $n $m; INKWELL_METAL_CHUNKED_ONLY=1 INKWELL_METAL_PROFILE=1 $C $B metal-prefill --model $M --tokens $n > $D/profile/prefill$n-$m.log 2>&1
  done
done
