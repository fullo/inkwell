#!/usr/bin/env bash
# llama.cpp (Unsloth build) on the IQ3_XXS file at long contexts: full prompt of N tokens, generation with N tokens
# in memory, peak VRAM (nvidia-smi sampled every 0.5 s). Output: eval/ctx_llama.jsonl
export PATH="/c/Users/fullo/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib:$PATH"
B=/c/Users/fullo/.unsloth/llama.cpp/build/bin/Release/llama-bench.exe
M='F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e'
OUT=/f/Claude-Data/F--GitHub-Inference/eval/ctx_llama.jsonl
: > $OUT
peak() { # run a command while sampling the GPU memory; print the peak in MiB
  local f=$(mktemp -p /f/Claude-Data/F--GitHub-Inference/tmp)
  (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $f; sleep 0.5; done) &
  local s=$!
  "$@"
  kill $s 2>/dev/null; wait $s 2>/dev/null
  sort -n $f | tail -1; rm -f $f
}
for kv in q8_0 q4_0; do
  for n in 32768 131072 262144; do
    res=$( { m=$(peak $B -m "$M" -ngl 99 -fa on -ctk $kv -ctv $kv -p $n -n 0 -ub 512 -b 2048 -r 1 -o jsonl > /f/Claude-Data/F--GitHub-Inference/tmp/pp.jsonl 2>/f/Claude-Data/F--GitHub-Inference/tmp/pp.err); echo $m; } )
    pp=$(grep -o '"avg_ts": [0-9.]*' /f/Claude-Data/F--GitHub-Inference/tmp/pp.jsonl | head -1 | cut -d' ' -f2)
    m2=$(peak $B -m "$M" -ngl 99 -fa on -ctk $kv -ctv $kv -p 0 -n 128 -d $n -ub 512 -b 2048 -r 1 -o jsonl > /f/Claude-Data/F--GitHub-Inference/tmp/tg.jsonl 2>/f/Claude-Data/F--GitHub-Inference/tmp/tg.err)
    tg=$(grep -o '"avg_ts": [0-9.]*' /f/Claude-Data/F--GitHub-Inference/tmp/tg.jsonl | head -1 | cut -d' ' -f2)
    echo "{\"engine\":\"llama.cpp\",\"kv\":\"$kv\",\"ctx\":$n,\"prefill_tok_s\":${pp:-null},\"decode_tok_s\":${tg:-null},\"peak_mib\":${res:-null},\"peak_mib_tg\":${m2:-null}}" >> $OUT
  done
done
echo DONE >> $OUT
