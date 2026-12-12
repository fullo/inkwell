#!/usr/bin/env bash
# llama.cpp v1.1.1 (official build b12977, macos-arm64) against Inkwell v0.7.3 (release binary) on the M5 Pro 24 GB.
# One engine at a time, started for each block of requests and stopped after it; the order of the engines alternates
# between the three runs. Run from the repository folder, under caffeinate -dims.
# usage: scripts/run.sh <inkwell binary> <llama-server binary> <stage...>   stages: texts speed niah
set -u
B=$1 LS=$2; shift 2
D=docs/measurements/2026-12-12_llamacpp-mac-m5; S=$D/scripts; T=$D/texts; CORPUS=bench/corpus/llama.cpp
IQ3=models/Inkling-2-Mini-UD-IQ3_XXS.gguf IQ2=models/Inkling-2-Mini-UD-IQ2_XXS.gguf
UI=http://127.0.0.1:8085 UL=http://127.0.0.1:8096 PID=""
mkdir -p $D/logs
L() { echo "$(date '+%F %T') $* | $(uptime | sed 's/.*load averages*: //')" | tee -a $D/load.log; }
up() { local t=0; until curl -sf -o /dev/null "$1/health" || curl -sf -o /dev/null "$1/v1/models"; do sleep 1; t=$((t+1)); [ $t -gt 600 ] && return 1; kill -0 $PID 2>/dev/null || return 1; done; }
stop() { [ -n "$PID" ] && { kill $PID; wait $PID 2>/dev/null; PID=""; sleep 5; }; }
busy() { pgrep -lx "inkwell|llama-server" && { echo "STOP: another engine is running"; exit 3; }; return 0; }
# inkwell <model tag> <kv> <log name>
ink() { busy; local m=$1 kv=$2 a; [ $m = IQ3 ] && a="--mode fast --ctx 33792" || a="--mode ultra_fast --ctx-ultra-fast 33792"
    L "inkwell serve $a --kv $kv --kv-cache-gb 0 ($3)"; echo "inkwell serve $a --kv $kv --kv-cache-gb 0" > $D/logs/$3.cmd
    $B serve $a --kv $kv --kv-cache-gb 0 > $D/logs/$3.log 2>&1 & PID=$!; up $UI; }
# llama <model tag> <kv> <log name>: f16 with -fa off, q8_0 with -fa on (llama.cpp refuses a quantized V with -fa off)
llama() { busy; local m=$1 kv=$2 fa=on f; [ $kv = f16 ] && fa=off; [ $m = IQ3 ] && f=$IQ3 || f=$IQ2
    L "llama-server -m $(basename $f) -ngl 999 -fa $fa -ctk $kv -ctv $kv -c 33792 -np 1 -v ($3)"
    echo "llama-server -m $(basename $f) -ngl 999 -fa $fa -ctk $kv -ctv $kv -c 33792 -np 1 --port 8096 -v" > $D/logs/$3.cmd
    $LS -m $f -ngl 999 -fa $fa -ctk $kv -ctv $kv -c 33792 -np 1 --port 8096 -v > $D/logs/$3.log 2>&1 & PID=$!; up $UL; }
texts() { llama IQ3 f16 texts && python3 -I $S/speed.py $UL build $CORPUS $T | tee $D/texts.txt; stop; }
# FROM=run:model:kv (e.g. 2:IQ3:q8) skips the blocks before it, to resume a run that was stopped
speed() { local go=0; [ -z "${FROM:-}" ] && go=1
    for r in 1 2 3; do for m in IQ3 IQ2; do for kv in f16 q8; do
    [ "$r:$m:$kv" = "${FROM:-}" ] && go=1; [ $go = 1 ] || continue
    local lk=$kv; [ $kv = q8 ] && lk=q8_0
    local order="ink llama"; [ $((r % 2)) = 0 ] && order="llama ink"
    for e in $order; do
        if [ $e = ink ]; then ink $m $kv speed-$m-inkwell-$kv-run$r && python3 -I $S/speed.py $UI inkwell-$m-$kv $D/speed.jsonl $T $r
        else llama $m $lk speed-$m-llama-$lk-run$r && python3 -I $S/speed.py $UL llamacpp-$m-$lk $D/speed.jsonl $T $r; fi
        stop
    done; done; done; done; }
niah() { mkdir -p $D/niah-texts; for kv in q8 f16; do local lk=$kv; [ $kv = q8 ] && lk=q8_0
    ink IQ3 $kv niah-inkwell-$kv && python3 -I $S/niah_both.py $UI inkwell-$kv $D/niah.jsonl 32768 $CORPUS $D/niah-texts; stop
    llama IQ3 $lk niah-llama-$lk && python3 -I $S/niah_both.py $UL llamacpp-$lk $D/niah.jsonl 32768 $CORPUS $D/niah-texts; stop
    done; }
for st in "$@"; do $st; done
