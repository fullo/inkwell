import json, sys, urllib.request
doc = open('F:/Claude/wt-qwen4b/docs/measurements/2026-12-27_qwen4-oracle/prompt.txt', encoding='utf-8').read()
for i in range(4):
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"Versione {i}.\n" + doc * 4}], "reasoning_effort": "none", "max_tokens": 1, "temperature": 0}
    r = urllib.request.Request('http://127.0.0.1:8091/v1/chat/completions', data=json.dumps(body).encode(), headers={'content-type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=600))
    print(i, d['usage']['prompt_tokens'], d['usage']['prompt_tokens_details'], round(d['timings']['prompt_per_second'], 1))
