#!/usr/bin/env bash
# Shared settings of the checkpoint-ring A/B (2026-12-21). Sourced by the other scripts.
set -u
M=/f/Claude/wt-ckpt/docs/measurements/2026-12-21_ckpt-ring
D=$M/raw
W=/f/Claude-Data/F--GitHub-Inference/ckpt-ring        # working data (caches, big files), outside the repo
INK_A='F:\claude\b-a081\release\inkwell.exe'          # 0.8.1: main 6744407 (code = tag v0.8.1 e82711e, docs only after it)
INK_B='F:\claude\b-ckpt\release\inkwell.exe'          # branch claude/ckpt-ring-window 618652e
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
export TMP='F:\Claude-Data\F--GitHub-Inference\ckpt-ring\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\ckpt-ring\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\ckpt-ring\tmp'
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
