#!/bin/bash
# Measure C: inkwell v0.6.0 specbench (temp 0, max_draft default 8) on the fast-mode file, 3 runs per input.
BIN=/f/claude/v06doc/target/release/inkwell.exe
MODEL='F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd720e18cf4e6be1d955f4db7b80446dde12\Inkling-2-Mini-UD-IQ3_XXS.gguf'
OUT=/f/claude/v07pre/C
export TMP='F:\claude\v07pre\tmp' TEMP='F:\claude\v07pre\tmp' TMPDIR='F:\claude\v07pre\tmp'
cd /f/claude/v07pre
for name in kvdisk loopguard; do
  for r in 1 2 3; do
    while tasklist | grep -qiE 'inkwell|inkling|llama-server|ollama'; do echo "waiting"; sleep 10; done
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    f=$OUT/${name}_run$r
    echo "cmd: (cd F:\claude\v07pre; inkwell.exe specbench $MODEL inputs/$name.rs 0) vram_before_mib=$used start=$(date -u +%T)" | tee $f.cmd
    $BIN specbench "$MODEL" "inputs/$name.rs" 0 >$f.out 2>$f.err
    echo "exit=$? end=$(date -u +%T)" >> $f.cmd
    grep -E '^max_draft|^identical' $f.out
  done
done
echo ALLDONE
