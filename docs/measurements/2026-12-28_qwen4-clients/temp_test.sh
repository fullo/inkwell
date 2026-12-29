U=http://127.0.0.1:8091
for t in 0 1 0 1; do
curl -s $U/v1/chat/completions -H 'content-type: application/json' -d "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Spiega in dettaglio come funziona un motore a scoppio.\"}],\"reasoning_effort\":\"none\",\"max_tokens\":300,\"temperature\":$t,\"seed\":7}" | python -c "import json,sys;d=json.load(sys.stdin);print('temp $t', round(d['timings']['predicted_per_second'],1), d['usage']['completion_tokens'])"
done
