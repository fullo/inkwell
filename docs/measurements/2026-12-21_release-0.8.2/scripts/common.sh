#!/usr/bin/env bash
# Control measurement of the 0.8.2 release (2026-12-21). Same settings as ../2026-12-21_splitk/scripts/common.sh,
# one binary only: R = origin/claude/release-0.8.2 2b24459 (engine code = main 243de74), built into F:\claude\b-rel082.
set -u
M=/f/Claude/wt-rel082/docs/measurements/2026-12-21_release-0.8.2
D=$M/raw
W=/f/Claude-Data/F--GitHub-Inference/rel082        # working data, outside the repo
INK_R='F:\claude\b-rel082\release\inkwell.exe'
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
export TMP='F:\Claude-Data\F--GitHub-Inference\rel082\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\rel082\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\rel082\tmp'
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
