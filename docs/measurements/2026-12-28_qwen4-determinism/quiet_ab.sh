#!/bin/bash
# waits until the desktop holds < 900 MiB of VRAM and the GPU is idle (checked every 5 min, until 07:00), then A/B x3
W=F:/Claude-Data/F--GitHub-Inference/qwen4det; O=$W/v3; mkdir -p $O
while true; do
  read mem util < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  echo "$(date +%H:%M) $mem MiB $util %" >> $O/wait.log
  [ "$mem" -lt 900 ] && [ "$util" -le 2 ] && break
  [ "$(date +%H%M)" -ge 0700 ] && [ "$(date +%H%M)" -lt 1200 ] && { echo "gave up" >> $O/wait.log; break; }
  sleep 300
done
for i in 1 2 3; do $W/q4.sh speed F:/claude/b-det0 $O/speed_base_$i; $W/q4.sh speed F:/claude/b-det $O/speed_fix_$i; done
for f in $O/speed_*.err; do echo "$(basename $f) $(cat ${f%.err}.gpu0) $(grep -o 'generation.*' $f)"; done > $O/summary.txt
cat $O/summary.txt
