#!/bin/bash
# Shared helpers for measure G: one inkwell process at a time, full logs, exact commands.
BIN=/f/claude/v06doc/target/release/inkwell.exe
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
IQ3='F:\Claude\Unsloth\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\13bbdd720e18cf4e6be1d955f4db7b80446dde12\Inkling-2-Mini-UD-IQ3_XXS.gguf'
G=/f/claude/v07pre/G
PY=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
export TMP='F:\claude\v07pre\tmp' TEMP='F:\claude\v07pre\tmp' TMPDIR='F:\claude\v07pre\tmp'
waitfree() { while tasklist | grep -qiE 'inkwell|inkling|llama-server|ollama'; do echo "waiting: other engine"; sleep 10; done; }
# ppl <outprefix> <model> <kv> [ENV=..]
ppl() { local f=$1 m=$2 kv=$3; shift 3; waitfree
  local used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  echo "cmd: (cd F:\GitHub\Inference-bench; $* inkwell.exe ppl --model $m --corpus bench/corpus/llama.cpp --n 32768 --kv $kv --ref bench/corpus/ref_q8xl_32k.bin) vram_before_mib=$used start=$(date -u +%T)" > $f.cmd
  (cd /f/GitHub/Inference-bench && env "$@" $BIN ppl --model "$m" --corpus bench/corpus/llama.cpp --n 32768 --kv $kv --ref bench/corpus/ref_q8xl_32k.bin > $f.out 2> $f.err)
  echo "exit=$? end=$(date -u +%T)" >> $f.cmd
  echo "$(basename $f) | $(grep -h -E 'reference' $f.out $f.err | head -1) | $(grep -h 'weights in RAM' $f.err | head -1)"; }
# matrix <outprefix> <model> <kv> <ctx> [ENV=..]
matrix() { local f=$1 m=$2 kv=$3 ctx=$4; shift 4; waitfree
  local used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  echo "cmd: (cd F:\GitHub\Inference-bench; INKWELL_CORPUS=bench/corpus/llama.cpp $* inkwell.exe matrix $m $kv $ctx bench) vram_before_mib=$used start=$(date -u +%T)" > $f.cmd
  (cd /f/GitHub/Inference-bench && env INKWELL_CORPUS=bench/corpus/llama.cpp "$@" $BIN matrix "$m" $kv $ctx bench > $f.out 2> $f.err)
  echo "exit=$? end=$(date -u +%T)" >> $f.cmd
  echo "$(basename $f) | $(grep -h -E 'weights in RAM|prefill chunk' $f.err | tr '\n' ' ') | $(grep -h '^{' $f.out | head -1)"; }
# build <name> <layers>: models/hybrid/<name>.gguf
build() { local n=$1 l=$2; echo "cmd: python make_hybrid.py <NVFP4> <UD-IQ3_XXS> F:/GitHub/Inference/models/hybrid/$n.gguf $l" > $G/build/$n.txt
  $PY -I /f/claude/v07pre/scripts/make_hybrid.py "$NV" "$IQ3" "F:/GitHub/Inference/models/hybrid/$n.gguf" "$l" >> $G/build/$n.txt; tail -1 $G/build/$n.txt; }
hy() { echo "F:/GitHub/Inference/models/hybrid/$1.gguf"; }
