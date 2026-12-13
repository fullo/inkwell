#!/usr/bin/env bash
# Step 4, public requests (stage B) with the published v0.7.4 binary and the 0.8 binary on the same afternoon, 3 rounds,
# alternated (the order changes every round): the 0.8 run of speed.sh was 3-4% slower than the 0.7.4 numbers of the day
# before, while `inkwell matrix` (stage A, C) gave the same speed; this tells whether the server path changed.
. "$(dirname "$0")/common.sh"
D8=$D; INK8=$INK
REL=$R/docs/measurements/2026-12-12_v0.7.4-release/scripts/rel.sh
ARGS=("$@"); set --; . <(grep -v '^log "rel.sh finished' "$REL"); set -- "${ARGS[@]}"
export TMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp'
INK074='F:\claude\rel074\bin\inkwell-v0.7.4-x86_64-pc-windows-msvc\inkwell.exe'
D=$D8/speed/B_ab; mkdir -p "$D"; cd "$D"
printf '{"v074":"%s","v074_sha256":"%s","v08":"%s","v08_md5":"%s","gpu":"%s","vram_used_mib_before":%s,"date":"%s","measure":"public requests, precise q8, 33792, 0.7.4 vs 0.8 alternated"}\n' \
    "$INK074" "$(sha256sum "$(cygpath -u "$INK074")" | cut -d' ' -f1)" "$INK8" "$(md5sum "$(cygpath -u "$INK8")" | cut -d' ' -f1)" \
    "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" "$(vram)" "$(date -u +%FT%TZ)" > env.json
Q=("$V7"/K/requests/[abdef]-*.json "F:/claude/v07pre/P/requests/public-c.json")
for r in 1 2 3; do for b in $(rot $r v074 v08); do
    f="$D/${b}_$r.jsonl"; [ -e "$f" ] && continue; log "B_ab $b round $r"
    case $b in v074) INK=$INK074;; v08) INK=$INK8;; esac
    isrv ${b}_$r -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
        "$PY" -X utf8 "$V7/public/scripts/replay.py" $UI $b "$f.tmp" 1 "${Q[@]}" >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
    stop_srv
done; done
