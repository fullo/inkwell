#!/bin/bash
# Measure J steps 2, 1c, 1b, 3 (in the order of the brief if time is short).
source /f/claude/v07pre/H/scripts/j_lib.sh
J=/f/claude/v07pre/J; S=/f/claude/v07pre/H/scripts
PYX=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
LS=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-server.exe
IQ3='F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd720e18cf4e6be1d955f4db7b80446dde12\Inkling-2-Mini-UD-IQ3_XXS.gguf'
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
up() { local t=0; until curl -sf -o /dev/null "$1/v1/models"; do sleep 2; t=$((t+2)); if [ $t -gt 900 ]; then return 1; fi; done; return 0; }
down() { taskkill //F //IM inkwell.exe >/dev/null 2>&1; taskkill //F //IM llama-server.exe >/dev/null 2>&1; sleep 5; }
# ---- 2: llama.cpp -ncmoe 2 vs Inkwell, rust-1/corso-1
mkdir -p $J/2; cd $J/2
( export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
  "$LS" --version > llama-version.txt 2>&1
  waitfree; echo "cmd: llama-server -m <NVFP4> -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 vram_before_mib=$(vram) start=$(date -u +%T)" > llama.cmd
  "$LS" -m "$NV" -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 33792 -np 1 -ncmoe 2 --port 8096 > llama_server.log 2>&1 &
  up http://127.0.0.1:8096 && $PYX -I $S/real_both.py http://127.0.0.1:8096 llama-ncmoe2 real.jsonl
  down; echo "end=$(date -u +%T)" >> llama.cmd )
waitfree; echo "cmd: inkwell.exe serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model <UD-IQ3_XXS> --model-precise <NVFP4> vram_before_mib=$(vram) start=$(date -u +%T)" > inkwell.cmd
$BIN serve --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8099 --model "$IQ3" --model-precise "$NV" > inkwell_server.log 2>&1 &
up http://127.0.0.1:8099 && $PYX -I $S/real_both.py http://127.0.0.1:8099 inkwell-0.7 real.jsonl
down; echo "end=$(date -u +%T)" >> inkwell.cmd
echo STEP2_DONE
# ---- 1c: long real request, 128K server, copy on and off
mkdir -p $J/1c; cd $J/1c
for v in copy nocopy; do
  E="INKWELL_X=1"; [ $v = nocopy ] && E="INKWELL_NO_STAGE_EXPERTS=1"
  waitfree; echo "cmd: $E inkwell.exe serve --mode precise --kv q8 --ctx-precise 131072 --kv-cache-gb 0 --port 8099 ... vram_before_mib=$(vram) start=$(date -u +%T)" > $v.cmd
  env $E $BIN serve --mode precise --kv q8 --ctx-precise 131072 --kv-cache-gb 0 --port 8099 --model "$IQ3" --model-precise "$NV" > ${v}_server.log 2>&1 &
  up http://127.0.0.1:8099 && $PYX -I $S/long_req.py http://127.0.0.1:8099 '<book folder>' long.jsonl 'F:\claude\v07pre\J\answers_local.jsonl' 120000
  down; echo "end=$(date -u +%T)" >> $v.cmd
done
echo STEP1C_DONE
# ---- 1b: needle in a haystack 128K, precise q8
mkdir -p $J/1b; cd $J/1b; cp /f/claude/v06doc/niah_both.py .
waitfree; echo "cmd: inkwell.exe serve --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 ... vram_before_mib=$(vram) start=$(date -u +%T)" > niah.cmd
$BIN serve --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" > ink_q8.log 2>&1 &
up http://127.0.0.1:8095 && $PYX -I niah_both.py http://127.0.0.1:8095 inkwell-0.7-precise-q8 niah.jsonl 131072 > niah_run.log 2>&1
down; echo "end=$(date -u +%T)" >> niah.cmd
echo STEP1B_DONE
# ---- 3: fast mode
mkdir -p $J/3
matrix $J/3/iq3_q8_256k "$IQ3" q8 262144
matrix $J/3/iq3_q4_393216 "$IQ3" q4 393216
nvidia-smi > $J/nvidia_smi_after.txt
echo J_REST_DONE
