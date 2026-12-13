#!/bin/bash
# The Mac numbers of the README again with main 6546f23 (0.8): the Inkwell part of
# docs/measurements/2026-12-12_v0.7.3-mac-m5 (commands.sh) and the Inkwell column of
# docs/measurements/2026-12-12_llamacpp-mac-m5 (scripts/run.sh). llama.cpp is not measured again.
# Run from the repository folder, in the foreground, one command at a time, under caffeinate -i.
# usage: run.sh <stage...>   stages: metal serve niah speed niahboth niah262
set -u
R=docs/measurements/2026-12-13_v0.8-mac-m5/readme
B=./target/release/inkwell
C="caffeinate -i"
IQ3=models/Inkling-2-Mini-UD-IQ3_XXS.gguf IQ2=models/Inkling-2-Mini-UD-IQ2_XXS.gguf
# the texts of the comparison: the same prefixes of bench/corpus/llama.cpp as in 2026-12-12_llamacpp-mac-m5
# (8,412 and 83,387 characters, its texts.txt), written by the same loop as its speed.py build; not in the repository
T=${T:-texts}
UI=http://127.0.0.1:8097 PID=""
L() { echo "$(date '+%F %T') $* | $(uptime | sed 's/.*load averages*: //')" >> $R/load.log; }
up() { local t=0; until curl -sf -o /dev/null "$UI/v1/models"; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && return 1; kill -0 $PID 2>/dev/null || return 1; done; }
stop() { [ -n "$PID" ] && { kill $PID; wait $PID 2>/dev/null; PID=""; sleep 5; }; }
metal() {
  git show 7eedcb7:docs/storia.md > $R/storia-7eedcb7.tmp   # the text of the 0.7.3 perplexity
  for m in IQ3 IQ2; do
    M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
    L metal-test $m; $C $B metal-test --model $M > $R/metal-test-$m.log 2>&1
    L gpu-check $m; $C $B gpu-check $M 371,151451,149879,151194,149884 8 > $R/gpu-check-$m.log 2>&1
    L metal-prefill $m; $C $B metal-prefill --model $M --tokens 2000 > $R/metal-prefill-2000-$m.log 2>&1
    L metal-gen $m; for i in 1 2 3; do $C $B metal-gen --model $M --tokens 128; done > $R/metal-gen-128-$m.log 2>&1
    for kv in f16 q8; do
      L metal-ppl $m $kv; INKWELL_KV=$kv $C $B metal-ppl --model $M --file $R/storia-7eedcb7.tmp --tokens 4000 > $R/metal-ppl-4000-$m-$kv.log 2>&1
    done
  done
  rm -f $R/storia-7eedcb7.tmp
}
serve() {
  for args in "" "--ctx auto" "--kv q8 --ctx auto" "--ctx-ultra-fast auto" "--mode ultra_fast --ctx-ultra-fast auto"; do
    L serve $args
    $B serve --port 8097 --kv-cache-gb 0 $args > $R/serve.tmp 2>&1 & PID=$!
    until grep -q "listening on" $R/serve.tmp; do sleep 1; kill -0 $PID 2>/dev/null || break; done
    kill $PID; wait $PID 2>/dev/null; PID=""
    { echo "== inkwell serve --port 8097 --kv-cache-gb 0 $args"; grep -v "listening on" $R/serve.tmp; } >> $R/serve-start.log
    sleep 3
  done
  rm -f $R/serve.tmp
}
niah() {
  for kv in q8 mix; do L niah 32k $kv; $C $B niah --model $IQ3 --corpus . --ctx 32768 --kv $kv > $R/niah-32k-$kv.log 2>&1; done
}
niah262() {
  for kv in q8 mix; do L niah 262k $kv; $C $B niah --model $IQ3 --corpus . --ctx 262144 --depths 0.5 --kv $kv > $R/niah-262k-$kv.log 2>&1; done
}
# inkwell <model tag> <kv> <log name>, as in 2026-12-12_llamacpp-mac-m5
ink() { local m=$1 kv=$2 a; [ $m = IQ3 ] && a="--mode fast --ctx 33792" || a="--mode ultra_fast --ctx-ultra-fast 33792"
  L "inkwell serve $a --kv $kv --kv-cache-gb 0 ($3)"; echo "inkwell serve --port 8097 $a --kv $kv --kv-cache-gb 0" > $R/logs/$3.cmd
  $C $B serve --port 8097 $a --kv $kv --kv-cache-gb 0 > $R/logs/$3.log 2>&1 & PID=$!; up; }
speed() { for r in 1 2 3; do for m in IQ3 IQ2; do for kv in f16 q8; do
  ink $m $kv speed-$m-inkwell-$kv-run$r && python3 -I $R/speed.py $UI inkwell-$m-$kv $R/speed.jsonl $T $r; stop
  done; done; done; }
niahboth() { for kv in q8 f16; do
  ink IQ3 $kv niah-inkwell-$kv && python3 -I $R/niah_both.py $UI inkwell-$kv $R/niah.jsonl 32768 bench/corpus/llama.cpp $T/niah; stop
  done; }
for st in "$@"; do $st; done
