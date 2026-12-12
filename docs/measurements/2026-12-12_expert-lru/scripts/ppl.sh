#!/usr/bin/env bash
# ppl of the precise mode (official NVFP4) at 32K against UD-Q8_K_XL f16: 0.7.2, LRU on, LRU on after 600 generated tokens, LRU off
set -u
D=/f/Claude-Data/F--GitHub-Inference/expert-lru/quality
export TMP='F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp' TEMP="$TMP" TMPDIR="$TMP"
C='F:\Claude-Data\F--GitHub-Inference\bench-corpus'
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
OLD='F:\claude\b\release\inkwell.exe'; NEW='F:\claude\b-lru\release\inkwell.exe'
run() { # label binary kv [env]
    local lab=$1 bin=$2 kv=$3; shift 3
    env "$@" "$bin" ppl --model "$NV" --corpus "$C\\llama.cpp" --n 32768 --kv $kv --ref "$C\\ref_q8xl_32k.bin" > "$D/$lab.$kv${REP:-}.log" 2>&1
    echo "$lab $kv${REP:-}: $(grep -h 'reference\|warm-up' "$D/$lab.$kv${REP:-}.log" | tr '\n' ' ')" | tee -a "$D/ppl.txt"
}
for kv in ${KVS:-q8 mix}; do
    run v072 "$OLD" $kv X=1
    [ -n "${REP:-}" ] || run lru "$NEW" $kv X=1
    run lru_warm "$NEW" $kv INKWELL_LRU_WARM=600
    [ -n "${REP:-}" ] || run off "$NEW" $kv INKWELL_NO_EXPERT_LRU=1
done
