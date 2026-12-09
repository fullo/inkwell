#!/bin/bash
# Measures for PR #39: one inkwell process at a time, full logs, exact commands.
BIN=/f/claude/ctxauto/target/release/inkwell.exe
IQ3='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
R=/f/claude/ctxauto/raw
export TMP='F:\claude\ctxauto\tmp' TEMP='F:\claude\ctxauto\tmp' TMPDIR='F:\claude\ctxauto\tmp'
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
waitfree() { while tasklist | grep -qiE 'inkwell|inkling|llama-server|ollama'; do echo "waiting: other engine"; sleep 10; done; }
# wait until VRAM used is within 300 MiB of BASE (max 120 s)
waitvram() { for i in $(seq 1 60); do [ $(vram) -le $((BASE+300)) ] && return; sleep 2; done; echo "WARN vram still $(vram) MiB (base $BASE)"; }
# srv <name> [ENV=..] -- <serve args>
srv() { local f=$R/A_$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  waitfree; waitvram
  echo "cmd: (cd F:/GitHub/Inference; ${envs[*]} inkwell.exe serve $*) vram_before_mib=$(vram) start=$(date -u +%T)" > $f.cmd
  cd /f/GitHub/Inference; env "${envs[@]}" $BIN serve "$@" > $f.out 2> $f.err & local pid=$!; cd - >/dev/null
  local ok=0; for i in $(seq 1 300); do grep -q 'inkwell listening' $f.err && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
  if [ $ok = 1 ]; then sleep 1; curl -s http://127.0.0.1:8095/v1/inkwell/profile > $f.profile.json; echo "vram_loaded_mib=$(vram)" >> $f.cmd; else echo "NOT LISTENING" >> $f.cmd; fi
  kill $pid 2>/dev/null; sleep 1; taskkill //F //IM inkwell.exe >/dev/null 2>&1; wait $pid 2>/dev/null
  echo "end=$(date -u +%T)" >> $f.cmd
  echo "== $(basename $f): $(grep -hE 'context:|weights in RAM|uploaded|prefill chunk|VRAM:|mode ready in' $f.err | tr '\n' '|')"; }
# matrix <outprefix> <ctx> [ENV=..]
matrix() { local f=$R/B_$1 ctx=$2; shift 2; waitfree; waitvram
  echo "cmd: (cd F:\GitHub\Inference-bench; INKWELL_CORPUS=bench/corpus/llama.cpp $* inkwell.exe matrix IQ3 q8 $ctx bench) vram_before_mib=$(vram) start=$(date -u +%T)" > $f.cmd
  (cd /f/GitHub/Inference-bench && env INKWELL_CORPUS=bench/corpus/llama.cpp "$@" $BIN matrix "$IQ3" q8 $ctx bench > $f.out 2> $f.err)
  echo "exit=$? end=$(date -u +%T)" >> $f.cmd
  echo "== $(basename $f) | $(grep -hE 'weights in RAM|prefill chunk' $f.err | tr '\n' ' ') | $(grep -h '^{' $f.out | tail -1)"; }
