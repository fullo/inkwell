# Measure H diagnostic: generation speed of real requests of measure F (Ollama /api/chat gives eval_count/eval_duration).
import json, sys, urllib.request
URL = "http://127.0.0.1:8099"; OUT = sys.argv[1]; TAG = sys.argv[2]
def call(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())
F = {json.loads(l)["id"]: json.loads(l) for l in open(r"F:\claude\v07pre\F\prompts.jsonl", encoding="utf-8")}
call("/api/chat", {"model": "x", "messages": [{"role": "user", "content": "Ciao"}], "stream": False, "options": {"temperature": 0, "num_predict": 8}})
res = []
for run in (1, 2):
    for rid in ("rust-1", "corso-1"):
        r = call("/api/chat", {"model": "x", "messages": F[rid]["messages"], "stream": False, "options": {"temperature": 0, "num_predict": 500}})
        rec = {"tag": TAG, "run": run, "id": rid, "prompt_eval_count": r.get("prompt_eval_count"), "prompt_eval_duration_s": r.get("prompt_eval_duration", 0) / 1e9,
               "eval_count": r.get("eval_count"), "eval_duration_s": r.get("eval_duration", 0) / 1e9}
        rec["gen_tok_s"] = rec["eval_count"] / rec["eval_duration_s"] if rec["eval_duration_s"] else None
        rec["prompt_tok_s"] = rec["prompt_eval_count"] / rec["prompt_eval_duration_s"] if rec["prompt_eval_duration_s"] else None
        res.append(rec); print(json.dumps(rec))
json.dump(res, open(OUT, "w"), indent=1)
