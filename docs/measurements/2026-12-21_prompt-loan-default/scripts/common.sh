#!/usr/bin/env bash
# Shared settings of the prompt-loan A/B (2026-12-21). Sourced by the other scripts.
set -u
M=/f/Claude/wt-loan2/docs/measurements/2026-12-21_prompt-loan-default
D=$M/raw
W=/f/Claude-Data/F--GitHub-Inference/prompt-loan-default        # working data (caches, big files), outside the repo
INK_A='F:\claude\b-main2\release\inkwell.exe'          # main 2f2a9f0 (0.8.2 step 1)
INK_B='F:\claude\b-loan2\release\inkwell.exe'          # branch claude/prompt-loan d579b29 (loan off by default)
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
export TMP='F:\Claude-Data\F--GitHub-Inference\prompt-loan-default\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\prompt-loan-default\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\prompt-loan-default\tmp'
log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
clean_env() { for v in $(env | grep -o '^INKWELL_[A-Z0-9_]*'); do unset $v; done; }
guard() {  # one heavy GPU process at a time
    local p v; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell|basalt|strata' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    v=$(vram)
    [ -n "$p" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; exit 3; }
    echo "$v"
}
mkdir -p "$D" "$W"
