#!/usr/bin/env bash
# Rest of the queue, started outside the desktop app. Suite of 0.7, then llama.cpp v1.1.1.
cd /f/claude/v07suite; echo "queue pid $$ start $(date)" >> queue.log
python --version >> queue.log 2>&1 || { echo "no python" >> queue.log; exit 1; }
for s in 4 7 3 11; do bash run_part2.sh $s >> queue.log 2>&1; echo "QUEUE suite $s exit=$? $(date +%T)" >> queue.log; done
for s in nvfp4 speed; do bash llama.sh $s >> queue.log 2>&1; echo "QUEUE llama $s exit=$? $(date +%T)" >> queue.log; done
# fastest -ncmoe: least time for a request like those of K (4,000 prompt tokens, 512 generated), from the medians
export NCMOE=$(python - <<'PY'
import json,statistics as st,collections
d=collections.defaultdict(list)
for l in open("F:/claude/v07suite/llamacpp/5b-llama-ncmoe/llama.jsonl"):
    r=json.loads(l); d[r["label"].split("ncmoe")[1]].append((r["prompt_tok_s"],r["gen_tok_s"]))
print(min(d,key=lambda k:4000/st.median(x[0] for x in d[k])+512/st.median(x[1] for x in d[k])))
PY
); NCMOE=${NCMOE//$'\r'/}; echo "QUEUE ncmoe=$NCMOE" >> queue.log
for s in requests resume maxctx speed256 niah; do bash llama.sh $s >> queue.log 2>&1; echo "QUEUE llama $s exit=$? $(date +%T)" >> queue.log; done
echo "QUEUE_DONE $(date)" >> queue.log
