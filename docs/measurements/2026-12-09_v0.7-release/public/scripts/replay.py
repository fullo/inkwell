# Sends published request files to a running server (Inkwell or llama-server) with the parameters of measurement K and prints
# the server's own speeds. Standard library only, no fixed paths.
# usage: python replay.py <base url> <label> <out.jsonl> <runs> <request.json or prompts.jsonl#id> [more...]
import json, sys, time, urllib.request
BASE, LABEL, OUT, RUNS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
COMMON = {"model": "inkling-2-mini-precise", "max_tokens": 512, "temperature": 0, "cache_prompt": False}
def load(a):
    if "#" in a:
        path, rid = a.rsplit("#", 1)
        r = next(r for r in map(json.loads, open(path, encoding="utf-8")) if r["id"] == rid)
        return rid, {k: r[k] for k in ("messages", "tools") if r.get(k)}
    return a.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".json"), json.load(open(a, encoding="utf-8"))
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"}), timeout=7200))
reqs = [load(a) for a in sys.argv[5:]]
post({**COMMON, "messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8})  # warm-up
for run in range(1, RUNS + 1):
    for rid, body in reqs:
        t0 = time.time(); r = post({**body, **COMMON}); dt = time.time() - t0
        rec = {"label": LABEL, "run": run, "id": rid, "prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"],
               "prompt_tok_s": round(r["timings"]["prompt_per_second"], 1), "gen_tok_s": round(r["timings"]["predicted_per_second"], 1), "seconds": round(dt, 2)}
        print(json.dumps(rec), flush=True); open(OUT, "a").write(json.dumps(rec) + "\n")
