#!/bin/bash
# Memory sampler: runs q4.sh speed and samples every 2 s the GPU memory in use and the inkwell process
# (working set, private bytes) plus the system's free RAM. Usage: mem.sh <inkwell.exe> <model> <out prefix>
set -u
H=$(cd "$(dirname "$0")" && pwd)
bash "$H/q4.sh" speed "$1" "$2" "$3" &
pid=$!
echo "t_s,gpu_used_mib,ws_mib,private_mib,sys_free_mib" > "$3.mem.csv"
t0=$(date +%s)
while kill -0 $pid 2>/dev/null; do
  g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  p=$(powershell -NoProfile -Command '$p=Get-Process inkwell -ErrorAction SilentlyContinue|Select-Object -First 1; $f=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory; if($p){"{0},{1},{2}" -f [int]($p.WorkingSet64/1MB),[int]($p.PrivateMemorySize64/1MB),[int]($f/1024)}else{",,{0}" -f [int]($f/1024)}')
  echo "$(( $(date +%s) - t0 )),$g,$p" | tr -d '\r' >> "$3.mem.csv"
  sleep 2
done
wait $pid
