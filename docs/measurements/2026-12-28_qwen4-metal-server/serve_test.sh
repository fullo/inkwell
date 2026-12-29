#!/usr/bin/env bash
# serve_test.sh <out dir> [port]: requests to a running `inkwell serve` with Qwen4
O=$1; P=${2:-8091}; U=http://127.0.0.1:$P
mkdir -p $O
c() { curl -s --max-time 600 "$@"; echo; }
c $U/v1/models > $O/models.json
c $U/api/tags > $O/tags.json
# 1. short answer, no thinking
c $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Qual è la capitale della Francia? Rispondi in una frase."}],"reasoning_effort":"none","max_tokens":64,"temperature":0}' > $O/1-off.json
# 2. with thinking (low), the follow-up turn reuses the state
c $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Quanto fa 17*23? Rispondi solo con il numero."}],"reasoning_effort":"low","max_tokens":512,"temperature":0}' > $O/2-low.json
A=$(python3 -c "import json,sys;print(json.dumps(json.load(open('$O/2-low.json'))['choices'][0]['message']['content']))")
c $U/v1/chat/completions -H 'content-type: application/json' -d "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Quanto fa 17*23? Rispondi solo con il numero.\"},{\"role\":\"assistant\",\"content\":$A},{\"role\":\"user\",\"content\":\"E diviso 2?\"}],\"reasoning_effort\":\"low\",\"max_tokens\":512,\"temperature\":0}" > $O/3-followup.json
# 4. tool call
c $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Che tempo fa a Roma?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}}],"reasoning_effort":"low","max_tokens":512,"temperature":0}' > $O/4-tool.json
# 5. tool result back
c $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Che tempo fa a Roma?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Roma\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"sole, 21 gradi"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}}],"reasoning_effort":"low","max_tokens":512,"temperature":0}' > $O/5-toolresult.json
# 6. streaming
c -N $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Scrivi un haiku sul mare."}],"reasoning_effort":"none","max_tokens":80,"temperature":0,"stream":true}' > $O/6-stream.txt
# 7. Anthropic
c $U/v1/messages -H 'content-type: application/json' -H 'anthropic-version: 2023-06-01' -d '{"model":"qwen4-35b-a3b","max_tokens":256,"messages":[{"role":"user","content":"Dimmi tre colori primari, in una riga."}]}' > $O/7-anthropic.json
# 8. Ollama
c $U/api/chat -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Ciao! Come ti chiami?"}],"stream":false,"think":false,"options":{"temperature":0,"num_predict":64}}' > $O/8-ollama.json
# 9. LoRA by name
c $U/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Qual è la capitale della Francia? Rispondi in una frase."}],"reasoning_effort":"none","max_tokens":64,"temperature":0}' > $O/9-lora.json
c $U/v1/inkwell/profile > $O/profile.json
