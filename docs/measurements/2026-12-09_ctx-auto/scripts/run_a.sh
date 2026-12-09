#!/bin/bash
. /f/claude/ctxauto/scripts/lib.sh
BASE=${BASE:-$(vram)}; echo "desktop vram base: $BASE MiB"
for kv in q8 mix; do for n in 131072 139264 147456 155648 163840 auto; do
  echo "base before kv=$kv ctx=$n: $(vram) MiB"
  srv fast_${kv}_$n -- --mode fast --model "$IQ3" --kv $kv --ctx $n --port 8095 --kv-cache-gb 0
done; done
srv ultra_q8_auto -- --mode ultra_fast --model-ultra-fast "$IQ2" --ctx-ultra-fast auto --kv q8 --port 8095 --kv-cache-gb 0
srv precise_q8_auto -- --mode precise --model "$IQ3" --model-precise "$NV" --ctx-precise auto --kv q8 --port 8095 --kv-cache-gb 0
srv fast_q8_auto_pt1024 INKWELL_PT=1024 -- --mode fast --model "$IQ3" --kv q8 --ctx auto --port 8095 --kv-cache-gb 0
