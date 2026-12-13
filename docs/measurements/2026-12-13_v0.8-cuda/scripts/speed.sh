#!/usr/bin/env bash
# Step 4: the Inkwell cells of ../../2026-12-12_v0.7.4-release again with the 0.8 code, same files, contexts and number
# of runs; llama.cpp is not measured again. Loads the functions of the 0.7.4 rel.sh / rel_p2.sh (copied unchanged in
# ../../2026-12-12_v0.7.4-release/scripts) and points them at this folder and at the 0.8 binary.
# usage: speed.sh [stage...]   stages: A B C256q8 C resume xxh
. "$(dirname "$0")/common.sh"
M8=$M; D8=$D; INK8=$INK
REL=$R/docs/measurements/2026-12-12_v0.7.4-release/scripts/rel.sh
ARGS=("$@"); set --; . <(grep -v '^log "rel.sh finished' "$REL"); set -- "${ARGS[@]}"   # without its last line, which logs into the 0.7.4 folder
D=$D8/speed; INK=$INK8; mkdir -p "$D"; cd "$D"
export TMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp'
envjson() {  # dir label (the 0.8 binary and commit)
    mkdir -p "$1"; [ -e "$1/env.json" ] && return 0
    printf '{"inkwell_branch":"measure/v0.8-cuda","inkwell_commit":"%s","binary":"F:/claude/b-v08rc/release/inkwell.exe","binary_md5":"%s","gpu":"%s","vram_used_mib_before":%s,"other_compute_apps":"%s","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","date":"%s","measure":"%s"}\n' \
        "$(git -C $R rev-parse --short HEAD)" "$(md5sum /f/claude/b-v08rc/release/inkwell.exe | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" \
        "$(vram)" "$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\r\n' ';;')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"
}
# A: precise NVFP4, q8, 32K of source code, 3 runs (Inkwell only)
A() { envjson "$D/A" "precise NVFP4 q8 32K"; local r; for r in 1 2 3; do imatrix "$D/A/ink_$r.json" "$NV" q8 32768; done; }
# B: the five public requests and public-c, precise q8, context 33,792, 3 rounds (Inkwell only)
B() {
    envjson "$D/B" "public requests, precise q8, context 33792"
    local Q=("$V7"/K/requests/[abdef]-*.json "F:/claude/v07pre/P/requests/public-c.json") r
    for r in 1 2 3; do local f="$D/B/ink_$r.jsonl"; [ -e "$f" ] && continue; log "B ink round $r"
        isrv B/ink_$r -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
            "$PY" -X utf8 "$V7/public/scripts/replay.py" $UI inkwell "$f.tmp" 1 "${Q[@]}" >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
        stop_srv
    done
}
# C: fast IQ3 at the same bits: 256K q8 x3 (experts in RAM), every other cell x1, as in 0.7.4
C256q8() { envjson "$D/C" "fast IQ3 same bits"; local r; for r in 1 2 3; do imatrix "$D/C/ink_q8_262144_$r.json" "$IQ3" q8 262144; done; }
C() {
    envjson "$D/C" "fast IQ3 same bits"; local c kv
    for c in 32768 131072 262144; do for kv in q8 q4 mix; do
        [ $c = 262144 ] && [ $kv = q8 ] && continue
        imatrix "$D/C/ink_${kv}_${c}_1.json" "$IQ3" $kv $c
    done; done
}
# resume: the stage of rel.sh (130,676-token conversation, restart, answer from the disk cache), q8 and q4, one run
# xxh: the checksum speed alone
xxh() {
    local f=$D/xxh64_speed.txt; [ -e "$f" ] && return 0; mkdir -p "$D"
    (cd $R && CARGO_TARGET_DIR='F:\claude\b-v08rc' cargo test --release -- --ignored xxh64_speed --nocapture > "$f.tmp" 2>&1) && mv "$f.tmp" "$f"; cat "$f" | tail -15
}
[ $# -eq 0 ] && set -- A B C256q8 C resume xxh
for s in "$@"; do log "=== $s start"; $s; log "=== $s done"; done
log "speed.sh finished: $*"
