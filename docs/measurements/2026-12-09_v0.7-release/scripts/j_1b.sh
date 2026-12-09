#!/bin/bash
# Measure J 1b: needle in a haystack at 128K, precise NVFP4 q8. niah_both.py of v0.6 with the model name changed to precise
# (the original names inkling-2-mini-fast, which makes the server switch mode).
source /f/claude/v07pre/H/scripts/j_lib.sh
J=/f/claude/v07pre/J
PYX=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
IQ3='F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd720e18cf4e6be1d955f4db7b80446dde12\Inkling-2-Mini-UD-IQ3_XXS.gguf'
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
up() { local t=0; until curl -sf -o /dev/null "$1/v1/models"; do sleep 2; t=$((t+2)); if [ $t -gt 900 ]; then return 1; fi; done; return 0; }
mkdir -p $J/1b; cd $J/1b
sed 's/inkling-2-mini-fast/inkling-2-mini-precise/' /f/claude/v06doc/niah_both.py > niah_precise.py
waitfree; echo "cmd: inkwell.exe serve --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 --model <UD-IQ3_XXS> --model-precise <NVFP4> vram_before_mib=$(vram) start=$(date -u +%T)" > niah.cmd
$BIN serve --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" > ink_q8.log 2>&1 &
up http://127.0.0.1:8095 && $PYX -I niah_precise.py http://127.0.0.1:8095 inkwell-0.7-precise-q8 niah.jsonl 131072 > niah_run.log 2>&1
taskkill //F //IM inkwell.exe >/dev/null 2>&1; sleep 5
echo "end=$(date -u +%T)" >> niah.cmd
nvidia-smi > $J/nvidia_smi_after.txt
cat niah.jsonl; grep -E "mode ready" ink_q8.log
echo J1B_DONE
