#!/bin/bash
# Measure K: one engine at a time, NVFP4, KV q8, context 33,792. Same server commands as measure J step 2.
source /f/claude/v07pre/H/scripts/j_lib.sh
cd /f/claude/v07pre/K; P=F:/claude/v07pre/K_private
PYX=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
IQ3='F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd720e18cf4e6be1d955f4db7b80446dde12\Inkling-2-Mini-UD-IQ3_XXS.gguf'
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
up() { local t=0; until curl -sf -o /dev/null "$1/v1/models"; do sleep 2; t=$((t+2)); if [ $t -gt 600 ]; then return 1; fi; done; return 0; }
down() { taskkill //F //IM inkwell.exe >/dev/null 2>&1; taskkill //F //IM llama-server.exe >/dev/null 2>&1; sleep 5; }
( export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
  waitfree; echo "cmd: llama-server -m <NVFP4> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 vram_before_mib=$(vram) start=$(date -u +%T)" > llama.cmd
  "$LS" -m "$NV" -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 > llama_server.log 2>&1 &
  up http://127.0.0.1:8096 && $PYX -X utf8 -I k_client.py http://127.0.0.1:8096 llama-ncmoe2 k.jsonl $P speed
  down; echo "end=$(date -u +%T)" >> llama.cmd )
waitfree; echo "cmd: inkwell.exe serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS> --model-precise <NVFP4> vram_before_mib=$(vram) start=$(date -u +%T)" > inkwell.cmd
$BIN serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model "$IQ3" --model-precise "$NV" > inkwell_server.log 2>&1 &
up http://127.0.0.1:8099 && $PYX -X utf8 -I k_client.py http://127.0.0.1:8099 inkwell-0.7 k.jsonl $P speed && $PYX -X utf8 -I k_client.py http://127.0.0.1:8099 inkwell-0.7 share.jsonl $P share
down; echo "end=$(date -u +%T)" >> inkwell.cmd
echo K_DONE
