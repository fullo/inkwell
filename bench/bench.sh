#!/usr/bin/env bash
# Reproducible Inkwell benchmarks: speed, quality (ppl), recall (needle in a haystack).
# usage: bench/bench.sh [corpus|env|speed|ref|quality|noise|niah|all] ...
# Settings (environment variables; paths can also come from inkwell.json):
#   INKWELL      path of the inkwell binary            (default: target/release/inkwell, or inkwell in PATH)
#   MODEL        GGUF to measure                       (default: "model" in inkwell.json)
#   MODEL_REF    reference GGUF for ppl (UD-Q8_K_XL)   (only for "ref")
#   KVS          KV modes for speed                    (default: "q8 mix q4")
#   CTXS         contexts for speed                    (default: "32768 131072")
#   REPEAT       runs per speed configuration          (default: 3)
#   NOISE        repeated ppl runs for the noise band  (default: 3)
#   NIAH_CTX     context of the needle test            (default: 131072)
#   OUT          results folder                        (default: bench/results/<date>_<commit>)
set -euo pipefail
cd "$(dirname "$0")/.."
CORPUS_REPO=https://github.com/ggml-org/llama.cpp
CORPUS_TAG=v1.1.0
CORPUS_COMMIT=171527522610996f5f0acf12334e185156ca8f44
CORPUS_DIR=bench/corpus/llama.cpp
REF_BIN=bench/corpus/ref_q8xl_32k.bin

json_get() { [ -f inkwell.json ] || return 0; sed -n "s/.*\"$1\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" inkwell.json | head -1 | sed 's/\\\\/\\/g'; }
T=${CARGO_TARGET_DIR:-target}; T=${T//\\//}
INKWELL=${INKWELL:-$( [ -x "$T/release/inkwell" ] && echo "$T/release/inkwell" || ([ -x "$T/release/inkwell.exe" ] && echo "$T/release/inkwell.exe") || command -v inkwell || true)}
MODEL=${MODEL:-$(json_get model)}
KVS=${KVS:-"q8 mix q4"}
CTXS=${CTXS:-"32768 131072"}
REPEAT=${REPEAT:-3}
NOISE=${NOISE:-3}
NIAH_CTX=${NIAH_CTX:-131072}
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
OUT=${OUT:-bench/results/$(date +%Y%m%d-%H%M)_$COMMIT}
export INKWELL_CORPUS="$CORPUS_DIR"

die() { echo "bench: $*" >&2; exit 1; }
need_bin() { [ -n "$INKWELL" ] && [ -x "$INKWELL" ] || die "inkwell binary not found: build it (cargo build --release) or set INKWELL"; }
need_model() { [ -n "$MODEL" ] && [ -f "$MODEL" ] || die "model not found: set MODEL or \"model\" in inkwell.json"; }

corpus() {
    # the corpus is the llama.cpp source tree at a fixed commit, checked out without line-ending conversion
    if [ ! -d "$CORPUS_DIR/.git" ]; then
        mkdir -p bench/corpus
        git -c core.autocrlf=false clone --quiet --filter=blob:none --no-checkout "$CORPUS_REPO" "$CORPUS_DIR"
    fi
    git -C "$CORPUS_DIR" -c core.autocrlf=false -c advice.detachedHead=false checkout --quiet "$CORPUS_COMMIT"
    local head; head=$(git -C "$CORPUS_DIR" rev-parse HEAD)
    [ "$head" = "$CORPUS_COMMIT" ] || die "corpus at $head, expected $CORPUS_COMMIT"
    [ -z "$(git -C "$CORPUS_DIR" status --porcelain)" ] || die "corpus has local changes: delete $CORPUS_DIR and run again"
    echo "corpus: llama.cpp $CORPUS_TAG ($CORPUS_COMMIT) in $CORPUS_DIR"
}

env_info() {
    mkdir -p "$OUT"
    local gpu; gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,pstate,temperature.gpu --format=csv,noheader 2>/dev/null | head -1)
    # programs holding GPU memory (Windows lists every desktop app with [N/A]: those are left out)
    local other; other=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v 'N/A' | tr '\n' ';' || true)
    cat > "$OUT/env.json" <<J
{"inkwell_commit":"$(git rev-parse HEAD 2>/dev/null)","inkwell_dirty":$( [ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && echo false || echo true),
 "model":"${MODEL//\/\\}","corpus":"llama.cpp $CORPUS_TAG $CORPUS_COMMIT","gpu":"$gpu","other_gpu_processes":"$other",
 "os":"$(uname -srm)","date":"$(date -u +%Y-%m-%dT%H:%M:%SZ)","repeat":$REPEAT}
J
    echo "environment: $OUT/env.json"
    [ -z "$other" ] || echo "bench: warning: other programs use the GPU ($other); speeds will be lower" >&2
}

median_spread() { sort -g | awk '{v[NR]=$1} END{ if(NR==0){print "null null null"; exit} m=(NR%2)?v[(NR+1)/2]:(v[NR/2]+v[NR/2+1])/2; printf "%.1f %.1f %.1f\n", m, v[1], v[NR] }'; }

speed() {
    need_bin; need_model; mkdir -p "$OUT"
    for kv in $KVS; do for ctx in $CTXS; do
        local runs=()
        for r in $(seq "$REPEAT"); do
            local line; line=$("$INKWELL" matrix "$MODEL" "$kv" "$ctx" bench 2>>"$OUT/speed.log" | grep '^{' || true)
            [ -n "$line" ] || { echo "{\"kv\":\"$kv\",\"ctx\":$ctx,\"run\":$r,\"error\":true}" >> "$OUT/speed_runs.jsonl"; continue; }
            echo "${line%\}},\"run\":$r}" >> "$OUT/speed_runs.jsonl"
            runs+=("$line")
        done
        local p d
        p=$(printf '%s\n' "${runs[@]}" | sed -n 's/.*"prefill_tok_s":\([0-9.]*\).*/\1/p' | median_spread)
        d=$(printf '%s\n' "${runs[@]}" | sed -n 's/.*"decode_tok_s":\([0-9.]*\).*/\1/p' | median_spread)
        set -- $p $d
        echo "{\"kv\":\"$kv\",\"ctx\":$ctx,\"runs\":${#runs[@]},\"prompt_median\":$1,\"prompt_min\":$2,\"prompt_max\":$3,\"gen_median\":$4,\"gen_min\":$5,\"gen_max\":$6}" | tee -a "$OUT/speed.jsonl"
    done; done
}

ref() {
    # the quality reference: predictions of UD-Q8_K_XL with f16 KV on the first 32,768 corpus tokens
    need_bin; [ -n "${MODEL_REF:-}" ] && [ -f "$MODEL_REF" ] || die "set MODEL_REF to Inkling-2-Mini-UD-Q8_K_XL.gguf"
    "$INKWELL" ppl --model "$MODEL_REF" --corpus "$CORPUS_DIR" --n 32768 --kv f16 --save "$REF_BIN"
    echo "reference: $REF_BIN"
}

ppl_once() { "$INKWELL" ppl --model "$MODEL" --corpus "$CORPUS_DIR" --n 32768 --kv "$1" --ref "$REF_BIN" 2>&1 | grep -E 'reference' | sed -n 's/.*top-1 agreement \([0-9.]*\)  mean dNLL +*\([-0-9.]*\).*/\1 \2/p'; }

quality() {
    need_bin; need_model; [ -f "$REF_BIN" ] || die "no reference: run 'bench/bench.sh ref' first (needs UD-Q8_K_XL)"
    mkdir -p "$OUT"
    for kv in $KVS; do
        set -- $(ppl_once "$kv")
        echo "{\"kv\":\"$kv\",\"top1\":$1,\"dnll\":$2}" | tee -a "$OUT/quality.jsonl"
    done
}

noise() {
    # the same ppl run NOISE times: the spread is the band within which two builds count as equal
    need_bin; need_model; [ -f "$REF_BIN" ] || die "no reference: run 'bench/bench.sh ref' first"
    mkdir -p "$OUT"
    local kv=${1:-q4} vals=()
    for r in $(seq "$NOISE"); do set -- $(ppl_once "$kv"); vals+=("$2"); echo "{\"kv\":\"$kv\",\"run\":$r,\"top1\":$1,\"dnll\":$2}" >> "$OUT/noise_runs.jsonl"; done
    set -- $(printf '%s\n' "${vals[@]}" | sort -g | awk '{v[NR]=$1} END{printf "%s %s\n", v[1], v[NR]}')
    echo "{\"kv\":\"$kv\",\"runs\":$NOISE,\"dnll_min\":$1,\"dnll_max\":$2}" | tee -a "$OUT/noise.jsonl"
}

niah() {
    need_bin; need_model; mkdir -p "$OUT"
    "$INKWELL" niah --model "$MODEL" --corpus "$CORPUS_DIR" --ctx "$NIAH_CTX" --depths 0.1,0.5,0.9 --kv mix 2>&1 | grep -E '^ctx|^recall' | tee "$OUT/niah.txt"
}

summary() {
    {
        echo "# Inkwell benchmark $(basename "$OUT")"; echo
        echo '```json'; cat "$OUT/env.json"; echo '```'; echo
        if [ -f "$OUT/speed.jsonl" ]; then
            echo "## Speed (tokens/s, median of $REPEAT runs, min-max)"; echo
            echo "| KV | context | prompt | generation |"; echo "|---|---|---|---|"
            sed -n 's/.*"kv":"\([^"]*\)","ctx":\([0-9]*\),"runs":[0-9]*,"prompt_median":\([0-9.null]*\),"prompt_min":\([0-9.null]*\),"prompt_max":\([0-9.null]*\),"gen_median":\([0-9.null]*\),"gen_min":\([0-9.null]*\),"gen_max":\([0-9.null]*\).*/| \1 | \2 | \3 (\4-\5) | \6 (\7-\8) |/p' "$OUT/speed.jsonl"; echo
        fi
        if [ -f "$OUT/quality.jsonl" ]; then
            echo "## Quality (32,768 tokens, against UD-Q8_K_XL with f16 KV)"; echo
            echo "| KV | same top-1 token | dNLL |"; echo "|---|---|---|"
            sed -n 's/.*"kv":"\([^"]*\)","top1":\([0-9.]*\),"dnll":\([-+0-9.]*\).*/| \1 | \2 | \3 |/p' "$OUT/quality.jsonl"; echo
        fi
        [ -f "$OUT/noise.jsonl" ] && { echo "## Noise band (same build, repeated ppl)"; echo; sed 's/^/    /' "$OUT/noise.jsonl"; echo; }
        [ -f "$OUT/niah.txt" ] && { echo "## Needle in a haystack"; echo; echo '```'; cat "$OUT/niah.txt"; echo '```'; }
    } > "$OUT/summary.md"
    echo "summary: $OUT/summary.md"
}

cmd=${1:-all}; shift || true
case "$cmd" in
    corpus) corpus ;;
    env) env_info ;;
    speed) corpus; env_info; speed; summary ;;
    ref) corpus; ref ;;
    quality) corpus; env_info; quality; summary ;;
    noise) corpus; env_info; noise "$@"; summary ;;
    niah) corpus; env_info; niah; summary ;;
    all) corpus; env_info; speed; [ -f "$REF_BIN" ] && { quality; noise; } || echo "bench: skipping quality (no reference: bench/bench.sh ref)" >&2; niah; summary ;;
    *) die "unknown command $cmd (corpus|env|speed|ref|quality|noise|niah|all)" ;;
esac
