#!/usr/bin/env bash
# Shared settings of the v0.8 CUDA measurements (2026-12-13). Sourced by the other scripts.
set -u
R=/f/GitHub/Inference
M=$R/docs/measurements/2026-12-13_v0.8-cuda
D=$M/raw
INK='F:\claude\b-v08rc\release\inkwell.exe'       # branch measure/v0.8-cuda at 192340b (main 7209c90 + check.rs/logprobs, dev commands only)
INKU=/f/claude/b-v08rc/release/inkwell.exe
PY=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
LO=/f/claude/llama-b13171/bin/llama-server.exe     # ggml-org/llama.cpp b13171 (88405c1), the build of the 0.7.4 measurements
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'    # fast, 8078d14, fd9cceda...
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'    # ultra-fast, 8078d14, 2f953a44...
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf' # precise, aab292a2...
export TMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp'
log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
guard() {  # one heavy GPU process at a time
    local p v; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    v=$(vram)
    [ -n "$p" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; exit 3; }
    echo "$v"
}
envjson() {  # dir label
    mkdir -p "$1"; [ -e "$1/env.json" ] && return 0
    printf '{"inkwell_branch":"measure/v0.8-cuda","inkwell_commit":"%s","binary":"F:/claude/b-v08rc/release/inkwell.exe","binary_md5":"%s","llama_official":"b13171 88405c1afe4557e6e90e078650d94d61a3a568aa","gpu":"%s","vram_used_mib_before":%s,"other_compute_apps":"%s","date":"%s","measure":"%s"}\n' \
        "$(git -C $R rev-parse --short HEAD)" "$(md5sum $INKU | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" \
        "$(vram)" "$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\r\n' ';;')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"
}
mkdir -p "$D"
