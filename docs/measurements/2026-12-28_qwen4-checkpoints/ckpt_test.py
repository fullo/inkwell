# ckpt_test.py <port> <out file> <tag>: requests that exercise the snapshots (memory and disk)
import json, sys, urllib.request
port, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
doc = open('F:/Claude/wt-qwen4b/docs/measurements/2026-12-27_qwen4-oracle/prompt.txt', encoding='utf-8').read()
def post(path, body):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=json.dumps(body).encode(), headers={'content-type': 'application/json', 'anthropic-version': '2023-06-01'})
    return json.load(urllib.request.urlopen(r, timeout=600))
def ask(q):
    b = {"model": "qwen4-35b-a3b", "max_tokens": 80, "temperature": 0,
         "system": [{"type": "text", "text": "Rispondi in italiano, in due frasi.\n\n" + doc, "cache_control": {"type": "ephemeral"}}],
         "thinking": {"type": "disabled"},
         "messages": [{"role": "user", "content": q}]}
    d = post('/v1/messages', b)
    return {"q": q, "text": "".join(c.get("text", "") for c in d["content"]), "usage": d["usage"]}
res = []
res.append(ask("Di cosa parla il testo?"))
res.append(post('/v1/chat/completions', {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Scrivi una poesia di quattro versi sul mare."}], "reasoning_effort": "none", "max_tokens": 60, "temperature": 0})["choices"][0]["message"]["content"])
res.append(ask("Qual è la parola più importante del testo?"))
json.dump({"tag": tag, "res": res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for r in res:
    print(json.dumps(r, ensure_ascii=False)[:400])
