#!/bin/sh
# Inkwell v0.7.3 on macOS (Apple M5 Pro, 24 GB): the commands behind results.md, run from the repository folder.
# Every command runs in the foreground under caffeinate, one at a time.
set -u
D=docs/measurements/2026-12-12_v0.7.3-mac-m5
B=target/release/inkwell
C="caffeinate -dims"
# the load of the Mac before each command
L() { echo "$(date +%T) $* | $(uptime)" >> $D/load.log; }

cargo build --release
cargo test --release > $D/cargo-test.log 2>&1

for m in IQ2 IQ3; do
  M=models/Inkling-2-Mini-UD-${m}_XXS.gguf
  # every kernel against the CPU (last lines, plus any WRONG line)
  L metal-test $m
  $C $B metal-test --model $M > $D/metal-test-$m.full.txt 2>&1
  { grep WRONG $D/metal-test-$m.full.txt; tail -12 $D/metal-test-$m.full.txt; } > $D/metal-test-$m.log; rm $D/metal-test-$m.full.txt
  # one token at a time on the GPU against the CPU reference, 13 positions ("The capital of France is" + 8)
  L gpu-check $m
  $C $B gpu-check $M 371,151451,149879,151194,149884 8 > $D/gpu-check-$m.log 2>&1
  # prompt of 2,000 tokens read in chunks against one token at a time
  L metal-prefill $m
  $C $B metal-prefill --model $M --tokens 2000 > $D/metal-prefill-2000-$m.log 2>&1
  # writing speed, 128 tokens after a short prompt, three runs
  L metal-gen $m
  for i in 1 2 3; do $C $B metal-gen --model $M --tokens 128; done > $D/metal-gen-128-$m.log 2>&1
  # perplexity of 4,000 tokens of docs/storia.md, in chunks and one token at a time, with each KV format
  for kv in f16 q8 q4 mix:2048; do
    L metal-ppl $m $kv
    INKWELL_KV=$kv $C $B metal-ppl --model $M --file docs/storia.md --tokens 4000 > $D/metal-ppl-4000-$m-$(echo $kv | tr -d :).log 2>&1
  done
done

# start-up lines of the server (stopped once it listens)
for args in "" "--ctx auto" "--kv q8 --ctx auto" "--ctx-ultra-fast auto" "--mode ultra_fast --ctx-ultra-fast auto"; do
  L serve $args
  $B serve $args > $D/serve.tmp 2>&1 &
  until grep -q "listening on" $D/serve.tmp; do sleep 1; done
  kill $!; wait $! 2>/dev/null
  { echo "== inkwell serve $args"; grep -v "listening on" $D/serve.tmp; } >> $D/serve-start.log
done
rm $D/serve.tmp

# --- run earlier on the same build of the KV cache (commit 7eedcb7, PR #49), logs copied here ---
# needle in a haystack, UD-IQ3_XXS, corpus = this repository's folder:
#   $C $B niah --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --corpus . --ctx 32768 --kv q8     > niah-32k-q8.log
#   $C $B niah --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --corpus . --ctx 32768 --kv mix    > niah-32k-mix.log
#   $C $B niah --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --corpus . --ctx 262144 --depths 0.5 --kv q8  > niah-262k-q8.log
#   $C $B niah --model models/Inkling-2-Mini-UD-IQ3_XXS.gguf --corpus . --ctx 262144 --depths 0.5 --kv mix > niah-262k-mix.log

# --- the same build as above (7eedcb7) ---
# disk KV cache with q8 and mix: a 12,375-token prompt saved, the server restarted, a longer prompt starting with it
# resumed from disk; the same longer prompt read without the cache gives the reference reply. The requests:
#   req1: one user message, the first 40,000 characters of docs/storia.md + "\n\nRiassumi in una frase il testo qui sopra."
#   req2: req1's message, then assistant "Ok.", then user "Di cosa parla il primo paragrafo?"
#   both: {"model": "inkling", "temperature": 0, "max_tokens": 24}
# for kv in q8 mix:
#   $B serve --kv $kv --ctx 32768 --port 8099 --kv-cache-dir CACHE   + POST req1   -> disk-cache/*-save.*
#   $B serve --kv $kv --ctx 32768 --port 8099 --kv-cache-dir CACHE   + POST req2   -> disk-cache/*-load.*
#   $B serve --kv $kv --ctx 32768 --port 8099 --kv-cache-gb 0        + POST req2   -> disk-cache/*-nocache.*
#   (POST: curl -s http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d @reqN.json)

# --- v0.7.2 (8e76ec7) on the same Mac, for the before/after lines of results.md: logs in v0.7.2/ ---
# for m in IQ2 IQ3: metal-prefill --tokens 2000, metal-gen --tokens 128 three times, as above
# serve, serve --ctx auto, serve --kv q8 --ctx auto (start-up lines)
# INKWELL_KV=q8 $C $B gpu-check models/Inkling-2-Mini-UD-IQ3_XXS.gguf 371,151451,149879,151194,149884 8 > $D/gpu-check-IQ3-q8.log
# v0.7.2: $C $B metal-ppl --model models/Inkling-2-Mini-UD-IQ2_XXS.gguf --file docs/storia.md --tokens 4000 > $D/v0.7.2/metal-ppl-4000-IQ2.log
