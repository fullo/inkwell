#!/usr/bin/env bash
# Greedy text, 3 runs per build and prompt, precise mode 64K: where two runs part, within a build and across builds.
set -u
D=/f/Claude-Data/F--GitHub-Inference/expert-lru/greedy
export TMP='F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp' TEMP="$TMP" TMPDIR="$TMP"
OLD='F:\claude\b\release\inkwell.exe'; NEW='F:\claude\b-lru\release\inkwell.exe'
M='F:\GitHub\Inference\models\Inkling-2-Mini-official-NVFP4.gguf'
P1="Write a Rust function that parses a semantic version string like 1.2.3-beta.1 into a struct, with unit tests."
P2="Scrivi la ricetta del ragù alla bolognese, con le dosi per quattro persone e i tempi di cottura."
cd /f/GitHub/Inference
for r in 1 2 3; do for p in 1 2; do for lab in v072 lru; do
    f="$D/${lab}_p${p}_$r"; [ -e "$f.txt" ] && continue
    bin=$NEW; [ $lab = v072 ] && bin=$OLD
    pr=$P1; [ $p = 2 ] && pr=$P2
    "$bin" gen --model "$M" --ctx 65536 --temp 0 --n 300 --effort none --think --prompt "$pr" > "$f.tmp" 2> "$f.err" && mv "$f.tmp" "$f.txt"
    echo "$lab p$p r$r $(grep -h 'generated\|expert cache:' "$f.err" | tr '\n' ' ')"
done; done; done
