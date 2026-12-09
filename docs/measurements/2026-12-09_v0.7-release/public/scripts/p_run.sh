#!/bin/bash
# The run on this machine: one engine at a time. Paths are those of the measurement PC.
source /f/claude/v07pre/H/scripts/j_lib.sh
cd /f/claude/v07pre/P; PYX=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
C="$PYX -X utf8 -I F:/claude/wt-stage/docs/measurements/2026-12-09_v0.7-release/public/scripts/public_requests.py run requests"
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
up() { local t=0; until curl -sf -o /dev/null "$1/v1/models"; do sleep 2; t=$((t+2)); if [ $t -gt 600 ]; then return 1; fi; done; return 0; }
down() { taskkill //F //IM inkwell.exe >/dev/null 2>&1; taskkill //F //IM llama-server.exe >/dev/null 2>&1; sleep 5; }
ink() { # name ctx env
  waitfree; echo "cmd: $3 inkwell.exe serve --mode precise --kv q8 --ctx-precise $2 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS> --model-precise <NVFP4> vram_before_mib=$(vram) start=$(date -u +%T)" > $1.cmd
  env $3 $BIN serve --mode precise --kv q8 --ctx-precise $2 --kv-cache-gb 0 --port 8099 --model "$IQ3" --model-precise "$NV" > $1_server.log 2>&1 &
  up http://127.0.0.1:8099; }
( export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
  waitfree; echo "cmd: llama-server -m <NVFP4> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 vram_before_mib=$(vram) start=$(date -u +%T)" > c_llama.cmd
  "$LS" -m "$NV" -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 > c_llama_server.log 2>&1 &
  up http://127.0.0.1:8096 && $C public-c http://127.0.0.1:8096 llama-ncmoe2 public.jsonl 2; down )
ink c_inkwell 33792 "" && $C public-c http://127.0.0.1:8099 inkwell-0.7 public.jsonl 2; down
ink long_copy 131072 "" && $C public-long http://127.0.0.1:8099 copy public.jsonl 1; down
ink long_nocopy 131072 INKWELL_NO_STAGE_EXPERTS=1 && $C public-long http://127.0.0.1:8099 nocopy public.jsonl 1; down
echo P_DONE
