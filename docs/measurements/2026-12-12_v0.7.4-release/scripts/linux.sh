#!/usr/bin/env bash
# Linux (WSL2, Ubuntu-dev) against Windows, same PC and GPU, same commit a03ef48: `inkwell matrix` 32K, KV q8,
# precise (NVFP4) and fast (IQ3), 3 runs alternated Windows / Linux. Run from Git Bash on Windows.
# Before: the models and the corpus are copied into the Linux file system (~/rel/models, ~/rel/corpus) by `linux.sh copy`.
set -u
D=/f/GitHub/Inference/docs/measurements/2026-12-12_v0.7.4-release/raw/linux; mkdir -p "$D"
INK='F:\claude\b-rel08\release\inkwell.exe'
export INKWELL_CORPUS='F:\Claude-Data\F--GitHub-Inference\bench-corpus\llama.cpp'
export TMP='F:\Claude-Data\F--GitHub-Inference\release-lru\tmp' TEMP="$TMP" TMPDIR="$TMP"
WSL() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-dev -- bash -c "$1"; }
LENV='export INKWELL_CUDA_LIB_DIR=$HOME/nvrtc-wheel/nvidia/cu13/lib INKWELL_CORPUS=$HOME/rel/corpus/llama.cpp; cd ~/rel/inkwell'
log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
guard() {
    [ -e "$D/../PAUSE" ] && { log "PAUSE file: stopping"; exit 4; }
    local p v; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    p="$p$(WSL 'pgrep -x inkwell' | tr '\r\n' '  ')"; v=$(vram)
    [ -n "${p// /}" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; exit 3; }
    echo "$v"
}
copy() {
    # one command per wsl.exe call: a multi-line script passed through wsl.exe lost its loop (first try, 2026-12-12)
    WSL 'mkdir -p ~/rel/models ~/rel/corpus'
    local f; for f in Inkling-2-Mini-official-NVFP4.gguf Inkling-2-Mini-UD-IQ3_XXS.gguf; do
        MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-dev -- cp -n /mnt/f/GitHub/Inference/models/$f /home/fullo/rel/models/$f; done
    WSL '[ -d ~/rel/corpus/llama.cpp ] || cp -r /mnt/f/Claude-Data/F--GitHub-Inference/bench-corpus/llama.cpp ~/rel/corpus/'
    WSL 'cd ~/rel/models && sha256sum *.gguf' | tr -d '\r' | tee "$D/models.sha256"
    WSL 'uname -r; cat /etc/os-release | head -1; ldd --version | head -1; free -g | head -2; cat ~/nvrtc-wheel/VERSION; sha256sum ~/rel/inkwell/target/release/inkwell; cd ~/rel/inkwell && git log --oneline -1' > "$D/env_linux.txt" 2>&1
}
one() {  # os model kv run
    local os=$1 m=$2 kv=$3 r=$4 f="$D/${1}_${2}_${3}_$4.json"; [ -e "$f" ] && return 0
    local v; v=$(guard) || exit $?; log "$os $m $kv run $r vram_before=$v"
    local gg=Inkling-2-Mini-UD-IQ3_XXS.gguf; [ $m = nvfp4 ] && gg=Inkling-2-Mini-official-NVFP4.gguf
    if [ $os = win ]; then (cd /f/GitHub/Inference && "$INK" matrix "F:\\GitHub\\Inference\\models\\$gg" $kv 32768 "win_$m" 2> "${f%.json}.err" | grep '^{' > "$f.tmp")
    else WSL "$LENV; ./target/release/inkwell matrix ~/rel/models/$gg $kv 32768 linux_$m" 2> "${f%.json}.err" | tr -d '\r' | grep '^{' > "$f.tmp"; fi
    [ -s "$f.tmp" ] && mv "$f.tmp" "$f"; cat "$f" 2>/dev/null | tee -a "$D/run.log"
}
run() {
    local r m o
    for r in 1 2 3; do for m in nvfp4 iq3; do
        if [ $((r % 2)) -eq 1 ]; then o="win linux"; else o="linux win"; fi
        for os in $o; do one $os $m q8 $r; done
    done; done
}
for s in "$@"; do log "=== $s start"; $s; log "=== $s done"; done
