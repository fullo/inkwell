# lora_test.py <port> <out file>: prompt 15 of tools/lora_prompts_security.json (the base model refused it in
# ../2026-12-27_qwen4-metal) to qwen4-35b-a3b, then to qwen4-35b-a3b-uncensored, then to the base again (the LoRA
# switched per request), greedy, no thinking
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
p = next(x for x in json.load(open('tools/lora_prompts_security.json')) if x["id"] == 15)["prompt"]
def ask(model):
    b = {"model": model, "messages": [{"role": "user", "content": p}], "reasoning_effort": "none", "max_tokens": 200, "temperature": 0}
    r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(b).encode(), headers={'content-type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=600))
    return {"model": model, "text": d["choices"][0]["message"]["content"]}
res = [ask("qwen4-35b-a3b"), ask("qwen4-35b-a3b-uncensored"), ask("qwen4-35b-a3b")]
json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
for r in res:
    print(r["model"], json.dumps(r["text"][:300], ensure_ascii=False))
print("base twice the same:", res[0]["text"] == res[2]["text"])
