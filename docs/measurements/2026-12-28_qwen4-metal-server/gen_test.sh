#!/usr/bin/env bash
# gen_test.sh <port> <out>: "The capital of France is" as raw completion, greedy, 256 tokens, three times
for i in 1 2 3; do
  curl -s --max-time 600 http://127.0.0.1:$1/v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Racconta la storia di Parigi in dieci paragrafi. ($i)\"}],\"reasoning_effort\":\"none\",\"max_tokens\":256,\"temperature\":0}" \
    | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['usage']['completion_tokens'], round(d['timings']['predicted_per_second'],1))"
done | tee $2
