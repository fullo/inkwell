#!/usr/bin/env bash
# Shared settings of the split-K A/B (0.8.2 step 3, 2026-12-21). Sourced by all.sh.
set -u
M=/f/Claude/wt-splitk/docs/measurements/2026-12-21_splitk
D=$M/raw
W=/f/Claude-Data/F--GitHub-Inference/splitk        # working data, outside the repo
INK_A='F:\claude\b-loan2\release\inkwell.exe'      # d579b29 = same engine code as main 9ca5195 (only docs differ)
INK_B='F:\claude\b-splitk\release\inkwell.exe'     # claude/splitk-deterministic 6ac1e06
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
export TMP='F:\Claude-Data\F--GitHub-Inference\splitk\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\splitk\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\splitk\tmp'
log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$D/run.log"; }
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
