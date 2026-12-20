#!/usr/bin/env bash
# 0.8.1 checks of the elastic expert places: gpu-check / pcheck with experts in RAM, then the default server (fast, mix KV)
cd /f/GitHub/Inference
BIN='F:\claude\b-elastic\release\inkwell.exe'
O=/f/Claude-Data/F--GitHub-Inference/rel081/raw
P=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
export TMP='F:\Claude-Data\F--GitHub-Inference\rel081\tmp' TEMP="$TMP" TMPDIR="$TMP"
TOK=$(cat /f/Claude-Data/F--GitHub-Inference/rel081/check_tokens.txt)
LIM="--max-kl 0.35 --max-mean-kl 0.03 --min-agree 0.85 --confident 0.6"
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'; IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
one() { # name env... -- cmd
  local n=$1; shift; log "$n vram_before=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  env "$@" > $O/$n.txt 2> $O/$n.err; echo "exit=$?" >> $O/$n.err; grep -E "^summary|PASS|FAIL" $O/$n.txt | tail -2 | tee -a $O/run.log
  grep -E "elastic expert places: [0-9]+ in|weights in RAM" $O/$n.err | cut -c1-120 | tee -a $O/run.log
}
for m in "precise:$NV" "fast:$IQ3"; do for kv in q8 mix; do for c in gpu-check pcheck; do
  one ${m%%:*}_${kv}_${c}_plain INKWELL_KV=$kv "$BIN" $c "${m#*:}" "$TOK" 32 $LIM
  one ${m%%:*}_${kv}_${c}_ram_on INKWELL_KV=$kv INKWELL_CTX=65536 INKWELL_HOST_GB=3 INKWELL_ELASTIC_LOG=1 "$BIN" $c "${m#*:}" "$TOK" 32 $LIM
  one ${m%%:*}_${kv}_${c}_ram_off INKWELL_KV=$kv INKWELL_CTX=65536 INKWELL_HOST_GB=3 INKWELL_NO_ELASTIC=1 "$BIN" $c "${m#*:}" "$TOK" 32 $LIM
done; done; done
log "checks done"
