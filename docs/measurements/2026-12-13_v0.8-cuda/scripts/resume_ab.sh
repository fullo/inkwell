#!/usr/bin/env bash
# Step 4, resume after a restart, 0.7.4 and 0.8 side by side on the same afternoon. The first 0.8 run (raw/speed/resume)
# took 65 s from start to answer against 10.1 s in 0.7.4: its weights upload took 42-49 s (0.7.4: about 6 s, file in the
# OS file cache) and the KV file was read in 7.8-12.8 s. To tell the engine from the state of this PC, the published
# v0.7.4 binary (release zip, sha256 of the zip 637e97f0..., inkwell.exe 7f69fcd4...) and the 0.8 binary run the same
# rel.sh `resume` stage, 8-bit KV, alternated, 2 runs each.
. "$(dirname "$0")/common.sh"
D8=$D; INK8=$INK
REL=$R/docs/measurements/2026-12-12_v0.7.4-release/scripts/rel.sh
ARGS=("$@"); set --; . <(grep -v '^log "rel.sh finished' "$REL"); set -- "${ARGS[@]}"
export TMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\v08cuda\tmp'
INK074='F:\claude\rel074\bin\inkwell-v0.7.4-x86_64-pc-windows-msvc\inkwell.exe'
envjson() { mkdir -p "$1"; [ -e "$1/env.json" ] && return 0
    printf '{"binary":"%s","binary_sha256":"%s","gpu":"%s","vram_used_mib_before":%s,"ram_free_gib":"%s","date":"%s","measure":"%s"}\n' \
        "$INK" "$(sha256sum "$(cygpath -u "$INK")" | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" "$(vram)" \
        "$(powershell -NoProfile -Command '$o=Get-CimInstance Win32_OperatingSystem; [math]::Round($o.FreePhysicalMemory/1MB,1)' | tr -d '\r')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"; }
resume_q8() {  # the resume stage of rel.sh, 8-bit only
    local O=$D/resume kv=q8; envjson "$O" "resume 128K IQ3 q8"; [ -e "$O/done_$kv" ] && return 0
    local d="$O/kvcache_$kv"; rm -rf "$d"
    isrv ink_$kv.1 -- --model "$IQ3" --mode fast --kv $kv --ctx 140000 --port 8095 --kv-cache-dir "$(cygpath -w "$d")" || { stop_srv; return; }
    echo "{\"kv\":\"$kv\",\"step\":\"first\",\"r\":$("$PY" "$H/resume_req.py" $UI 0)}" | tee -a "$O/resume.jsonl"
    sleep 20; stop_srv
    local t0 t1; t0=$(date +%s.%N); isrv ink_$kv.2 -- --model "$IQ3" --mode fast --kv $kv --ctx 140000 --port 8095 --kv-cache-dir "$(cygpath -w "$d")"; t1=$(date +%s.%N)
    echo "{\"kv\":\"$kv\",\"step\":\"after_restart\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"cache_bytes\":$(du -sb "$d" | cut -f1),\"r\":$("$PY" "$H/resume_req.py" $UI 1)}" | tee -a "$O/resume.jsonl"
    stop_srv; rm -rf "$d"; touch "$O/done_$kv"
}
for r in 1 2; do for b in v074 v08; do
    case $b in v074) INK=$INK074;; v08) INK=$INK8;; esac
    D=$D8/speed/resume_ab/${b}_$r; mkdir -p "$D"; cd "$D"; log "resume_ab $b $r"; resume_q8
done; done
