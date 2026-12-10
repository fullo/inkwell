# Measure J: real requests rust-1 and corso-1 of measure F through the OpenAI API of a running server
# (Inkwell or llama-server), same messages and parameters; speeds from the server's own "timings".
import json, sys, time, urllib.request
BASE, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
F = {json.loads(l)["id"]: json.loads(l) for l in open(r"F:\claude\v07pre\F\prompts.jsonl", encoding="utf-8")}
post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8, "temperature": 0, "cache_prompt": False})
with open(OUT, "a", encoding="utf-8") as f:
    for run in (1, 2):
        for rid in ("rust-1", "corso-1"):
            t0 = time.time()
            r = post("/v1/chat/completions", {"messages": F[rid]["messages"], "max_tokens": 500, "temperature": 0, "cache_prompt": False})
            u, t = r.get("usage", {}), r.get("timings", {})
            rec = {"label": LABEL, "run": run, "id": rid, "seconds": round(time.time() - t0, 2),
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                   "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "prompt_tok_s": t.get("prompt_per_second"), "gen_tok_s": t.get("predicted_per_second"),
                   "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n"),
                   "finish": r["choices"][0].get("finish_reason")}
            print(json.dumps(rec)); f.write(json.dumps(rec) + "\n")
