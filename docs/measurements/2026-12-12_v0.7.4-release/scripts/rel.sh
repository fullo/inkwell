#!/usr/bin/env bash
# Release measurements of the expert cache managed by the GPU (main a03ef48): every CUDA number of the README again,
# Inkwell against the newest public llama.cpp builds. Reuses the scripts of ../2026-12-09_v0.7-release (suite, llamacpp,
# K, public) and the alternation / PAUSE logic of ../2026-12-12_expert-lru/scripts/queue.sh.
#
# Rules: one heavy GPU process at a time (guard() stops if another inkwell / llama-server / Ollama runs or if other
# programs hold more than 2,600 MiB of VRAM); every run is its own file and a run already done is skipped, so the
# script can be stopped and started again; `touch $D/PAUSE` stops it before the next run; engines alternate and the
# order rotates every repeat.
#
# usage: rel.sh <stage> [stage...]
#   versions  scan  A  B  C256q8  C  ppl  noise  kvcost  niah  niah7b  niah_precise  niah_llama
#   resume  resume_llama  maxctx  maxctx_llama  console  s393k  modes  precise1a  publong  ctxauto
#   p1 = versions scan A B C256q8 ppl niah niah7b      p2 = the rest      all = p1 p2
set -u
D=/f/GitHub/Inference/docs/measurements/2026-12-12_v0.7.4-release/raw
V7=/f/GitHub/Inference/docs/measurements/2026-12-09_v0.7-release
H=/f/claude/v06doc                       # helper scripts and haystack texts of v0.6/0.7, unchanged (texts/hay_*.txt)
PY=/c/Users/fullo/.unsloth/studio/unsloth_studio/Scripts/python.exe
TORCHLIB=/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib   # CUDA 13 runtime for the Unsloth build
INK='F:\claude\b-rel08\release\inkwell.exe'          # main a03ef48
LO=/f/claude/llama-b13171/bin/llama-server.exe        # ggml-org/llama.cpp b13171 (88405c1), newest official build
LU=/f/claude/llama-unsloth-b13146/llama-server.exe    # unslothai/llama.cpp b13146-mix-b2e591c (963971f), newest Unsloth build
IQ3='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ3_XXS.gguf'   # 8078d14, fd9cceda...
IQ2='F:\GitHub\Inference\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'   # 8078d14, 2f953a44...
NV='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf' # aab292a2...
C='F:\Claude-Data\F--GitHub-Inference\bench-corpus'                # llama.cpp v1.1.0 corpus + ref_q8xl_32k.bin
CORPUS="$C\\llama.cpp"; REF="$C\\ref_q8xl_32k.bin"
export INKWELL_CORPUS="$CORPUS"
export TMP='F:\Claude-Data\F--GitHub-Inference\release-lru\tmp' TEMP='F:\Claude-Data\F--GitHub-Inference\release-lru\tmp' TMPDIR='F:\Claude-Data\F--GitHub-Inference\release-lru\tmp'
NCMOE_LO=${NCMOE_LO:-}; NCMOE_LU=${NCMOE_LU:-}   # empty = take the value chosen by stage scan
mkdir -p "$D"; cd "$D"
U=http://127.0.0.1:8096; UI=http://127.0.0.1:8095; PID=""

log() { echo "[$(date '+%F %T')] $*" | tee -a "$D/run.log"; }
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
guard() {
    [ -e "$D/PAUSE" ] && { log "PAUSE file: stopping"; exit 4; }
    local p v; p=$(tasklist 2>/dev/null | grep -iE 'ollama|llama-server|inkwell' | tr -s ' ' | cut -d' ' -f1 | tr '\r\n' '  ')
    v=$(vram)
    [ -n "$p" ] && { log "STOP: another engine is running ($p)"; exit 3; }
    [ "$v" -gt 2600 ] && { log "STOP: other programs hold $v MiB of VRAM"; nvidia-smi >> "$D/run.log"; exit 3; }
    echo "$v"
}
envjson() {  # dir label
    mkdir -p "$1"; [ -e "$1/env.json" ] && return 0
    printf '{"inkwell_branch":"main","inkwell_commit":"a03ef48","binary":"F:/claude/b-rel08/release/inkwell.exe","binary_md5":"%s","llama_official":"b13171 88405c1afe4557e6e90e078650d94d61a3a568aa","llama_unsloth":"b13146-mix-b2e591c 963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a","gpu":"%s","vram_used_mib_before":%s,"other_compute_apps":"%s","corpus":"llama.cpp v1.1.0 171527522610996f5f0acf12334e185156ca8f44","date":"%s","measure":"%s"}\n' \
        "$(md5sum /f/claude/b-rel08/release/inkwell.exe | cut -d' ' -f1)" \
        "$(nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,temperature.gpu --format=csv,noheader | tr -d '\r')" \
        "$(vram)" "$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\r\n' ';;')" \
        "$(date -u +%FT%TZ)" "$2" > "$1/env.json"
}
rot() {  # rot <r> items... : the items rotated by r-1 (alternation of the engines)
    local r=$1; shift; local a=("$@") n=$# i out=""
    for ((i = 0; i < n; i++)); do out="$out ${a[$(((i + r - 1) % n))]}"; done; echo $out
}
stop_srv() {
    [ -n "$PID" ] || return 0
    taskkill //F //IM llama-server.exe >/dev/null 2>&1; taskkill //F //IM inkwell.exe >/dev/null 2>&1
    wait "$PID" 2>/dev/null; PID=""; sleep 5
}
up() {  # url timeout path
    local t=0
    until curl -sf -o /dev/null "$1$3"; do sleep 1; t=$((t + 1)); [ $t -gt "$2" ] && return 1; kill -0 "$PID" 2>/dev/null || return 1; done
}
lsrv() {  # lsrv <lo|lu> <file prefix> <model> <kv> <ctx> [extra...]: llama-server on port 8096
    local b=$1 n=$2 m=$3 kv=$4 c=$5; shift 5; mkdir -p "$(dirname "$n")"
    local bin=$LO; [ $b = lu ] && bin=$LU
    local v; v=$(guard) || exit $?
    echo "cmd: $b llama-server -m $(basename "$m") -ngl 999 -fa on -ctk $kv -ctv $kv -c $c -np 1 --port 8096 $* vram_before_mib=$v start=$(date -u +%T)" > "$n.cmd"
    if [ $b = lu ]; then PATH="$TORCHLIB:$PATH" "$bin" -m "$m" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$c" -np 1 --port 8096 "$@" > "$n.log" 2>&1 &
    else "$bin" -m "$m" -ngl 999 -fa on -ctk "$kv" -ctv "$kv" -c "$c" -np 1 --port 8096 "$@" > "$n.log" 2>&1 & fi
    PID=$!
    up $U 900 /health || { echo "NOT STARTED" >> "$n.cmd"; stop_srv; return 1; }
    echo "vram_ready_mib=$(vram)" >> "$n.cmd"
}
isrv() {  # isrv <file prefix> [ENV=..] -- <serve args>: inkwell serve on port 8095
    local n=$1; shift; local envs=(X=1); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    mkdir -p "$(dirname "$n")"; local v; v=$(guard) || exit $?
    echo "cmd: ${envs[*]:1} inkwell.exe serve $* vram_before_mib=$v start=$(date -u +%T)" > "$n.cmd"
    (cd /f/GitHub/Inference && env "${envs[@]}" "$INK" serve "$@" > "$D/$n.log" 2>&1) &
    PID=$!
    up $UI 900 /v1/models || { echo "NOT STARTED" >> "$n.cmd"; stop_srv; return 1; }
    echo "vram_ready_mib=$(vram)" >> "$n.cmd"
}
imatrix() {  # imatrix <out.json> <model> <kv> <ctx> [ENV=..]: one `inkwell matrix` run, prompt fills the context, 128 steps
    local f=$1 m=$2 kv=$3 c=$4; shift 4; [ -e "$f" ] && return 0
    mkdir -p "$(dirname "$f")"; local v; v=$(guard) || exit $?
    log "matrix $(basename "$f") vram_before=$v"
    (cd /f/GitHub/Inference && env X=1 "$@" "$INK" matrix "$m" $kv $c "$(basename "${f%.json}")" 2> "${f%.json}.err" | grep '^{' > "$f.tmp") && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"
    echo "{\"vram_before_mib\":$v}" >> "${f%.json}.err"; cat "$f" 2>/dev/null | tee -a "$D/run.log"
}
lspeed() {  # lspeed <out.json> <lo|lu> <model> <kv> <ctx> [extra...]: one llama-server run of ll_speed.py at <ctx> (server ctx +1024)
    local f=$1 b=$2 m=$3 kv=$4 c=$5; shift 5; [ -e "$f" ] && return 0
    log "llama $b $(basename "$f")"
    lsrv $b "${f%.json}" "$m" $kv $((c + 1024)) "$@" && "$PY" "$H/ll_speed.py" $U "$CORPUS" $c 1 "$f.tmp" "${b}_${kv}_$c" >> "$D/run.log" 2>&1 && [ -s "$f.tmp" ] && mv "$f.tmp" "$f"
    stop_srv; cat "$f" 2>/dev/null | tee -a "$D/run.log"
}
ncmoe() {  # ncmoe <lo|lu>: the -ncmoe value used for the precise file (fastest generation in stage scan)
    local v; [ $1 = lo ] && v=$NCMOE_LO || v=$NCMOE_LU
    [ -n "$v" ] && { echo $v; return; }
    [ -e "$D/scan/best_$1.txt" ] && { cat "$D/scan/best_$1.txt"; return; }
    echo 2
}

versions() {
    mkdir -p "$D"; "$LO" --version > "$D/llama-official-version.txt" 2>&1; PATH="$TORCHLIB:$PATH" "$LU" --version > "$D/llama-unsloth-version.txt" 2>&1
    "$INK" --version > "$D/inkwell-version.txt" 2>&1
    sha256sum /f/claude/b-rel08/release/inkwell.exe > "$D/inkwell.sha256"
    cat "$D"/*-version.txt | tee -a "$D/run.log"
}

# A0. Which -ncmoe is fastest for each new llama.cpp build on the precise file (0.7: 2 for both, 0 does not fit, 1 not tried)
scan() {
    envjson "$D/scan" "ncmoe scan NVFP4 q8_0 32K"
    for b in lo lu; do for n in 1 2 3; do lspeed "$D/scan/${b}_ncmoe$n.json" $b "$NV" q8_0 32768 -ncmoe $n; done
        "$PY" -c "
import json,glob,sys
best=max(((json.loads(open(f).readline()),f) for f in glob.glob(sys.argv[1]+'/scan/'+sys.argv[2]+'_ncmoe*.json')),key=lambda x:x[0].get('gen_tok_s',x[0].get('tg',0)))
print(best[1].rsplit('ncmoe',1)[1].split('.')[0])" "$D" $b > "$D/scan/best_$b.txt" 2>>"$D/run.log" || rm -f "$D/scan/best_$b.txt"
        log "scan $b: best -ncmoe $(cat "$D/scan/best_$b.txt" 2>/dev/null)"
    done
}

# A. Precise file, KV 8 bits, 32K of source code: Inkwell `matrix` against both llama.cpp builds, 3 alternated runs
A() {
    envjson "$D/A" "precise NVFP4 q8 32K, Inkwell vs llama.cpp"
    for r in 1 2 3; do for e in $(rot $r ink lo lu); do case $e in
        ink) imatrix "$D/A/ink_$r.json" "$NV" q8 32768 ;;
        *)   lspeed "$D/A/${e}_$r.json" $e "$NV" q8_0 32768 -ncmoe $(ncmoe $e) ;;
    esac; done; done
}

# B. The five public requests of K (a, b, d, e, f) and the opening of I promessi sposi (public-c): 3 rounds, one run per round
B() {
    envjson "$D/B" "public requests, precise q8, context 33792"
    local Q=("$V7"/K/requests/[abdef]-*.json "F:/claude/v07pre/P/requests/public-c.json")
    for r in 1 2 3; do for e in $(rot $r ink lo lu); do
        local f="$D/B/${e}_$r.jsonl"; [ -e "$f" ] && continue
        log "B $e round $r"
        if [ $e = ink ]; then isrv B/ink_$r -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
                "$PY" -X utf8 "$V7/public/scripts/replay.py" $UI inkwell "$f.tmp" 1 "${Q[@]}" >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
        else lsrv $e "$D/B/${e}_$r" "$NV" q8_0 33792 -ncmoe $(ncmoe $e) &&
                "$PY" -X utf8 "$V7/public/scripts/replay.py" $U "llama-$e" "$f.tmp" 1 "${Q[@]}" >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"; fi
        stop_srv
    done; done
}

# C. Fast file at the same bits: Inkwell q8/mix/q4, llama.cpp q8_0/q4_0, 32K / 128K / 256K, 3 alternated runs.
C256q8() { Cone q8 262144; }           # first: the only fast case with experts left in RAM (1.93 GiB in 0.7)
C() { local kv c; for c in 262144 32768 131072; do for kv in q8 q4 mix; do Cone $kv $c; done; done; }
Cone() {  # kv ctx
    local kv=$1 c=$2 lk=${1}_0; envjson "$D/C" "fast IQ3 same bits"
    for r in 1 2 3; do
        if [ $kv = mix ]; then imatrix "$D/C/ink_${kv}_${c}_$r.json" "$IQ3" $kv $c; continue; fi
        for e in $(rot $r ink lo lu); do case $e in
            ink) imatrix "$D/C/ink_${kv}_${c}_$r.json" "$IQ3" $kv $c ;;
            *)   lspeed "$D/C/${e}_${lk}_${c}_$r.json" $e "$IQ3" $lk $c $(cfit $e $lk $c) ;;
        esac; done
    done
}
# With -ngl 999 alone, llama.cpp at 256K q8_0 does not fit in 16 GB: the Windows driver puts the excess in shared system
# memory and the official build read the prompt at ~50 tok/s (raw/C/lo_q8_0_262144_1.spill-ncmoe0.log). The smallest
# -ncmoe that leaves free VRAM after loading (raw/C/fit/fit.txt): official 8 (compute buffer 2,024 MiB), Unsloth 2.
cfit() {  # build kv ctx -> extra llama-server arguments
    [ "$2_$3" = q8_0_262144 ] || return 0
    [ $1 = lo ] && echo "-ncmoe ${C256_LO:-8}" || echo "-ncmoe ${C256_LU:-2}"
}

# D. Quality. ppl at 32K against UD-Q8_K_XL f16 (bench.ps1 quality), noise (bench.ps1 noise), KV cost at 49K (suite 2)
pplone() {  # out model kv [ENV=..]
    local f=$1 m=$2 kv=$3; shift 3; [ -e "$f" ] && return 0; mkdir -p "$(dirname "$f")"
    local v; v=$(guard) || exit $?; log "ppl $(basename "$f") vram_before=$v"
    (cd /f/GitHub/Inference && env X=1 "$@" "$INK" ppl --model "$m" --corpus "$CORPUS" --n 32768 --kv $kv --ref "$REF" > "$f.tmp" 2>&1) && grep -q reference "$f.tmp" && mv "$f.tmp" "$f"
    grep -h reference "$f" 2>/dev/null | tee -a "$D/run.log"
}
ppl() {
    envjson "$D/ppl" "ppl 32K against UD-Q8_K_XL f16"
    local m kv
    for m in "nvfp4:$NV" "iq3:$IQ3" "iq2:$IQ2"; do for kv in f16 q8 mix q4; do pplone "$D/ppl/${m%%:*}_$kv.log" "${m#*:}" $kv; done; done
    # the precise file again after 600 generated tokens of an off-profile request, so that the cache has moved experts
    for kv in q8 mix; do pplone "$D/ppl/nvfp4_${kv}_warm600.log" "$NV" $kv INKWELL_LRU_WARM=600; done
    # the f16 row with the fixed reduction order (README: same digits with INKWELL_NO_SPLITK=1)
    pplone "$D/ppl/nvfp4_f16_nosplitk.log" "$NV" f16 INKWELL_NO_SPLITK=1
    pplone "$D/ppl/nvfp4_f16_nosplitk2.log" "$NV" f16 INKWELL_NO_SPLITK=1
}
noise() { envjson "$D/ppl" "noise"; local r; for r in 1 2 3; do pplone "$D/ppl/noise_iq3_q4_$r.log" "$IQ3" q4; pplone "$D/ppl/noise_nvfp4_q8_$r.log" "$NV" q8; done; }
kvcost() {  # suite 2: IQ3 at 49,152 tokens, q8 / mix / q4 x3 against its own f16
    local O=$D/kvcost N=49152; envjson "$O" "kv cost IQ3 $N"
    local R='F:\Claude-Data\F--GitHub-Inference\release-lru\ref_iq3_f16_49152.bin'
    if [ ! -e "$O/f16.log" ]; then guard >/dev/null || exit $?; log "kvcost f16 save"
        (cd /f/GitHub/Inference && "$INK" ppl --model "$IQ3" --corpus "$CORPUS" --n $N --kv f16 --save "$R" > "$O/f16.log" 2>&1); fi
    local kv i
    for kv in q8 mix q4; do for i in 1 2 3; do [ $kv != q4 ] && [ $i -gt 1 ] && continue
        local f="$O/$kv.$i.log"; [ -e "$f" ] && continue; guard >/dev/null || exit $?; log "kvcost $kv $i"
        (cd /f/GitHub/Inference && "$INK" ppl --model "$IQ3" --corpus "$CORPUS" --n $N --kv $kv --ref "$R" > "$f" 2>&1); grep -h reference "$f" | tee -a "$D/run.log"
    done; done
}
niah() {  # suite 7: fast mode, q8 32K-128K, q4 32K-256K, depths 10/50/90%
    local O=$D/niah kv; envjson "$O" "niah IQ3"
    for kv in q8 q4; do [ -e "$O/done_$kv" ] && continue
        local cx=32768,65536,131072 c=140000; [ $kv = q4 ] && { cx=$cx,262144; c=270000; }
        isrv niah/ink_$kv -- --model "$IQ3" --mode fast --kv $kv --ctx $c --port 8095 --kv-cache-gb 0 &&
            "$PY" -X utf8 "$H/niah_both.py" $UI "inkwell-$kv" "$O/niah.jsonl" $cx >> "$O/niah_run.log" 2>&1 && touch "$O/done_$kv"
        stop_srv
    done
}
niah7b() {  # suite 7b: the 32K needles repeated 5 times
    local O=$D/niah7b kv; envjson "$O" "niah 32K x5"
    for kv in q8 q4; do [ -e "$O/done_$kv" ] && continue
        local c=140000; [ $kv = q4 ] && c=270000
        isrv niah7b/ink_$kv -- --model "$IQ3" --mode fast --kv $kv --ctx $c --port 8095 --kv-cache-gb 0 &&
            "$PY" -X utf8 "$V7/suite/7b-niah32k/niah_repeat.py" $UI "inkwell-$kv" "$O/niah32k.jsonl" "F:/claude/v06doc/texts/hay_32768.txt" 5 >> "$O/run.log" 2>&1 && touch "$O/done_$kv"
        stop_srv
    done
}
niah_precise() {  # 0.7 1b: precise mode q8 at 128K, plus 32K and 64K
    local O=$D/niah_precise; envjson "$O" "niah precise q8"; [ -e "$O/done" ] && return 0
    isrv niah_precise/ink_q8 -- --mode precise --kv q8 --ctx-precise 140000 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
        "$PY" -X utf8 "$V7/raw/1b/niah_precise.py" $UI inkwell "$O/niah.jsonl" 32768,65536,131072 >> "$O/run.log" 2>&1 && touch "$O/done"
    stop_srv
}
niah_llama() {  # llamacpp/7-niah with the newest official build
    local O=$D/niah_llama kv; envjson "$O" "niah llama.cpp official"
    for kv in q8_0 q4_0; do [ -e "$O/done_$kv" ] && continue
        local cx=32768,65536,131072 c=140000; [ $kv = q4_0 ] && { cx=$cx,262144; c=270000; }
        lsrv lo "$O/$kv" "$IQ3" $kv $c && "$PY" -X utf8 "$H/niah_both.py" $U "llamacpp-$kv" "$O/niah.jsonl" $cx >> "$O/niah_run.log" 2>&1 && touch "$O/done_$kv"
        stop_srv
    done
}

# E. The other numbers of the README
resume() {  # suite 6: 130,676-token conversation, restart, answer from the disk cache
    local O=$D/resume kv; envjson "$O" "resume 128K IQ3"
    for kv in q8 q4; do [ -e "$O/done_$kv" ] && continue
        local d="$O/kvcache_$kv"; rm -rf "$d"
        isrv resume/ink_$kv.1 -- --model "$IQ3" --mode fast --kv $kv --ctx 140000 --port 8095 --kv-cache-dir "$(cygpath -w "$d")" || { stop_srv; continue; }
        echo "{\"kv\":\"$kv\",\"step\":\"first\",\"r\":$("$PY" "$H/resume_req.py" $UI 0)}" | tee -a "$O/resume.jsonl"
        sleep 20; stop_srv
        local t0 t1; t0=$(date +%s.%N); isrv resume/ink_$kv.2 -- --model "$IQ3" --mode fast --kv $kv --ctx 140000 --port 8095 --kv-cache-dir "$(cygpath -w "$d")"; t1=$(date +%s.%N)
        echo "{\"kv\":\"$kv\",\"step\":\"after_restart\",\"start_s\":$(awk "BEGIN{printf \"%.2f\", $t1 - $t0}"),\"cache_bytes\":$(du -sb "$d" | cut -f1),\"r\":$("$PY" "$H/resume_req.py" $UI 1)}" | tee -a "$O/resume.jsonl"
        stop_srv; rm -rf "$d"; touch "$O/done_$kv"
    done
}
resume_llama() {  # llamacpp/6-resume with the newest official build: slot saved and restored by hand, and read again
    local O=$D/resume_llama kv; envjson "$O" "resume llama.cpp official"
    now() { date +%s.%N; }; sub() { awk "BEGIN{printf \"%.2f\", $1 - $2}"; }
    for kv in q8_0 q4_0; do [ -e "$O/done_$kv" ] && continue
        local d="$O/slots_$kv" a b c sv; rm -rf "$d"; mkdir -p "$d"
        lsrv lo "$O/$kv.1" "$IQ3" $kv 140000 --slot-save-path "$(cygpath -m "$d")/" || continue
        echo "{\"kv\":\"$kv\",\"step\":\"first\",\"r\":$("$PY" "$H/resume_req.py" $U 0)}" | tee -a "$O/resume.jsonl"
        a=$(now); sv=$(curl -s -X POST "$U/slots/0?action=save" -H 'content-type: application/json' -d '{"filename":"hay.bin"}'); b=$(now)
        echo "{\"kv\":\"$kv\",\"step\":\"save\",\"seconds\":$(sub $b $a),\"reply\":$sv}" | tee -a "$O/resume.jsonl"; stop_srv
        a=$(now); lsrv lo "$O/$kv.2" "$IQ3" $kv 140000 --slot-save-path "$(cygpath -m "$d")/"; b=$(now)
        sv=$(curl -s -X POST "$U/slots/0?action=restore" -H 'content-type: application/json' -d '{"filename":"hay.bin"}'); c=$(now)
        echo "{\"kv\":\"$kv\",\"step\":\"restart_restore\",\"start_s\":$(sub $b $a),\"restore_s\":$(sub $c $b),\"reply\":$sv,\"r\":$("$PY" "$H/resume_req.py" $U 1)}" | tee -a "$O/resume.jsonl"; stop_srv
        a=$(now); lsrv lo "$O/$kv.3" "$IQ3" $kv 140000; b=$(now)
        echo "{\"kv\":\"$kv\",\"step\":\"restart_reread\",\"start_s\":$(sub $b $a),\"r\":$("$PY" "$H/resume_req.py" $U 1)}" | tee -a "$O/resume.jsonl"; stop_srv
        rm -rf "$d"; touch "$O/done_$kv"
    done
}
SEA='{"model":"inkling-2-mini-fast","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
maxctx() {  # suite 8
    local O=$D/maxctx kv c; envjson "$O" "max context IQ3"
    for kv in q4 q8; do for c in 327680 393216; do [ -e "$O/done_${kv}_$c" ] && continue
        if isrv maxctx/ink_${kv}_$c -- --model "$IQ3" --mode fast --kv $kv --ctx $c --port 8095 --kv-cache-gb 0; then
            echo "{\"kv\":\"$kv\",\"ctx\":$c,\"started\":true,\"reply\":$(curl -s -m 300 $UI/v1/chat/completions -H 'content-type: application/json' -d "$SEA")}" >> "$O/maxctx.jsonl"
        else echo "{\"kv\":\"$kv\",\"ctx\":$c,\"started\":false}" >> "$O/maxctx.jsonl"; fi
        stop_srv; touch "$O/done_${kv}_$c"
    done; done
}
maxctx_llama() {  # llamacpp/8-maxctx with the newest official build
    local O=$D/maxctx_llama x; envjson "$O" "max context llama.cpp official"
    for x in "q8_0 262144" "q8_0 327680" "q4_0 327680" "q4_0 393216"; do set -- $x; [ -e "$O/done_$1_$2" ] && continue
        if lsrv lo "$O/$1_$2" "$IQ3" $1 $2; then
            echo "{\"kv\":\"$1\",\"ctx\":$2,\"started\":true,\"reply\":$(curl -s -m 300 $U/v1/chat/completions -H 'content-type: application/json' -d "$SEA")}" >> "$O/maxctx.jsonl"
        else echo "{\"kv\":\"$1\",\"ctx\":$2,\"started\":false}" >> "$O/maxctx.jsonl"; fi
        stop_srv; touch "$O/done_$1_$2"
    done
}
console() {  # suite 10: cost of an open console on generation; precise mode added, where the cache moves experts
    local O=$D/console; envjson "$O" "console cost"
    [ -e "$O/done_fast" ] || { isrv console/ink_fast -- --model "$IQ3" --mode fast --kv mix --ctx 32768 --port 8095 --kv-cache-gb 0 &&
        "$PY" -X utf8 "$H/console_cost.py" $UI "$O/console_fast.jsonl" 3 >> "$O/run.log" 2>&1 && touch "$O/done_fast"; stop_srv; }
    [ -e "$O/done_precise" ] || { isrv console/ink_precise -- --mode precise --kv q8 --ctx-precise 33792 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
        "$PY" -X utf8 "$H/console_cost.py" $UI "$O/console_precise.jsonl" 3 >> "$O/run.log" 2>&1 && touch "$O/done_precise"; stop_srv; }
}
s393k() { envjson "$D/s393k" "matrix 393216 IQ3 q4"; local r; for r in 1 2 3; do imatrix "$D/s393k/ink_q4_393216_$r.json" "$IQ3" q4 393216; done; }
modes() {  # suite 4: precise and ultra-fast, mix and q8, 32K and 128K, 3 runs (VRAM and host GiB from the .err files)
    envjson "$D/modes" "speed precise and ultra-fast"; local r m kv c
    for c in 32768 131072; do for kv in q8 mix; do for r in 1 2 3; do for m in "nvfp4:$NV" "iq2:$IQ2"; do
        imatrix "$D/modes/${m%%:*}_${kv}_${c}_$r.json" "${m#*:}" $kv $c
    done; done; done; done
}
precise1a() {  # 0.7 1a: precise matrix q8 64K, q8 128K, q4 128K
    envjson "$D/precise1a" "precise matrix 64K/128K"; local r x
    for r in 1 2 3; do for x in "q8 65536" "q8 131072" "q4 131072"; do set -- $x; imatrix "$D/precise1a/nvfp4_$1_$2_$r.json" "$NV" $1 $2; done; done
}
publong() {  # public/: the book (99,206 tokens) at 128K precise, with and without the block copy; 2 runs each, alternated
    local O=$D/publong r; envjson "$O" "public-long precise q8 128K"
    for r in 1 2; do for e in $(rot $r copy nocopy); do local f="$O/${e}_$r.jsonl"; [ -e "$f" ] && continue
        local x=X=1; [ $e = nocopy ] && x=INKWELL_NO_STAGE_EXPERTS=1
        isrv publong/${e}_$r $x -- --mode precise --kv q8 --ctx-precise 131072 --kv-cache-gb 0 --port 8095 --model "$IQ3" --model-precise "$NV" &&
            "$PY" -X utf8 -I "$V7/public/scripts/public_requests.py" run F:/claude/v07pre/P/requests public-long $UI $e "$f.tmp" 1 >> "$D/run.log" 2>&1 && mv "$f.tmp" "$f"
        stop_srv
    done; done
}
ctxauto() {  # 2026-12-09_ctx-auto A (what `--ctx auto` gets per mode) and B (chunk 512 / 1024 at 98,304 and 32,768)
    local O=$D/ctxauto x; mkdir -p "$O"; envjson "$O" "ctx auto"
    for x in "fast q8" "fast mix" "fast q4" "ultra q8" "precise q8" "precise mix"; do set -- $x; [ -e "$O/A_$1_$2.done" ] && continue
        case $1 in fast) isrv ctxauto/A_$1_$2 -- --mode fast --model "$IQ3" --kv $2 --ctx auto --port 8095 --kv-cache-gb 0 ;;
            ultra) isrv ctxauto/A_$1_$2 -- --mode ultra_fast --model-ultra-fast "$IQ2" --ctx-ultra-fast auto --kv $2 --port 8095 --kv-cache-gb 0 ;;
            precise) isrv ctxauto/A_$1_$2 -- --mode precise --model "$IQ3" --model-precise "$NV" --ctx-precise auto --kv $2 --port 8095 --kv-cache-gb 0 ;; esac &&
            curl -s $UI/v1/inkwell/profile > "$O/A_$1_$2.profile.json" && touch "$O/A_$1_$2.done"
        stop_srv
    done
    # the default start (no option): the automatic mode the README recommends
    [ -e "$O/A_default.done" ] || { isrv ctxauto/A_default -- --model "$IQ3" --model-precise "$NV" --port 8095 --kv-cache-gb 0 && touch "$O/A_default.done"; stop_srv; }
    local pt r; for r in 1 2 3; do for pt in 512 1024; do imatrix "$O/B_c98304_pt${pt}_$r.json" "$IQ3" q8 98304 INKWELL_PT=$pt; done; done
}

p1() { versions; scan; A; B; C256q8; ppl; niah; niah7b; }
p2() { noise; kvcost; niah_precise; C; modes; precise1a; resume; maxctx; s393k; console; publong; ctxauto; niah_llama; resume_llama; maxctx_llama; }
all() { p1; p2; }
for s in "$@"; do log "=== $s start"; $s; log "=== $s done"; done
log "rel.sh finished: $*"
