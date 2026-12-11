#!/bin/sh
# Inkwell v0.7.1 on macOS (Apple Silicon): the commands behind results.md, run from the repository folder.
# Every command runs in the foreground under caffeinate -i (the Mac does not sleep during a run).
set -u
M=models/Inkling-2-Mini-UD-IQ2_XXS.gguf
D=docs/measurements/2026-12-11_v0.7.1-mac
B=target/release/inkwell

cargo build --release

# every kernel against the CPU (last lines, plus any WRONG line)
caffeinate -i $B metal-test --model $M > $D/metal-test.full.txt 2>&1
{ grep WRONG $D/metal-test.full.txt; tail -5 $D/metal-test.full.txt; } > $D/metal-test.log; rm $D/metal-test.full.txt

# one token at a time on the GPU against the CPU reference, 13 positions
caffeinate -i $B gpu-check $M 371,151451,149879,151194,149884 8 > $D/gpu-check.log 2>&1

# prompt of 2,000 tokens read in chunks against one token at a time
caffeinate -i $B metal-prefill --model $M --tokens 2000 > $D/metal-prefill-2000.log 2>&1

# writing speed, 128 tokens after a short prompt, three runs
for i in 1 2 3; do caffeinate -i $B metal-gen --model $M --tokens 128; done > $D/metal-gen-128.log 2>&1

# perplexity of 4,000 tokens of docs/storia.md, in chunks and one token at a time
caffeinate -i $B metal-ppl --model $M --file docs/storia.md --tokens 4000 > $D/metal-ppl-4000.log 2>&1

# start-up lines of the server, as in the README (stopped once it listens)
caffeinate -i $B serve --ctx-ultra-fast auto > $D/serve-start.log 2>&1 &
until grep -q "listening on" $D/serve-start.log; do sleep 1; done
kill %1
