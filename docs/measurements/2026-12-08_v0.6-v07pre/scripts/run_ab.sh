#!/bin/bash
# Measures A and B: inkwell v0.6.0 matrix, official NVFP4, KV q8, 32K context, 3 runs per setting.
BIN=/f/claude/v06doc/target/release/inkwell.exe
MODEL='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
OUT=/f/claude/v07pre
export TMP='F:\claude\v07pre\tmp' TEMP='F:\claude\v07pre\tmp' TMPDIR='F:\claude\v07pre\tmp'
export INKWELL_CORPUS=bench/corpus/llama.cpp
cd /f/GitHub/Inference-bench
run() { # dir label envassign
  local dir=$1 label=$2; shift 2
  for r in 1 2 3; do
    while tasklist | grep -qiE 'inkwell|inkling|llama-server|ollama'; do echo "waiting: other engine running"; sleep 10; done
    local used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    local f=$OUT/$dir/${label}_run$r
    echo "cmd: (cd F:\GitHub\Inference-bench; INKWELL_CORPUS=bench/corpus/llama.cpp $* inkwell.exe matrix $MODEL q8 32768 bench) vram_before_mib=$used start=$(date -u +%T)" | tee $f.cmd
    env "$@" $BIN matrix "$MODEL" q8 32768 bench >$f.out 2>$f.err
    echo "exit=$? end=$(date -u +%T)" >> $f.cmd
    grep -h '^{' $f.out | head -1
  done
}
run A host_default
run A host_2 INKWELL_HOST_GB=2
run A host_3 INKWELL_HOST_GB=3
run A host_4 INKWELL_HOST_GB=4
run B pt_1024 INKWELL_PT=1024
run B pt_2048 INKWELL_PT=2048
echo ALLDONE
