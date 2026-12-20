# Same requests to Inkwell and Strata through /v1/chat/completions, timings from the server's answer.
# usage: python client.py <base url> <model> <label> <requests dir> <out.jsonl> <runs> <id> [<id> ...]
import json, os, sys, time, urllib.request
BASE, MODEL, LABEL, RQ, OUT, RUNS = sys.argv[1:7]
IDS = sys.argv[7:]
KEY = os.environ.get("BENCH_API_KEY")
def post(body):
    h = {"content-type": "application/json"}
    if KEY: h["authorization"] = "Bearer " + KEY
    r = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), h)
    return json.load(urllib.request.urlopen(r, timeout=7200))
COMMON = {"model": MODEL, "temperature": 0, "reasoning_effort": "low", "cache_prompt": False, "stream": False}
post({**COMMON, "messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8})  # warm-up
for run in range(1, int(RUNS) + 1):
    for rid in IDS:
        req = json.load(open(os.path.join(RQ, rid + ".json"), encoding="utf-8"))
        body = {**COMMON, "messages": req["messages"], "max_tokens": req.get("max_tokens", 512)}
        if req.get("tools"): body["tools"] = req["tools"]
        t0 = time.time()
        try: r = post(body)
        except Exception as e:
            err = getattr(e, 'read', lambda: b'')().decode('utf-8', 'replace')[:300]
            rec = {"label": LABEL, "run": run, "id": rid, "error": f"{e} {err}"}
            print(json.dumps(rec), flush=True); open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n"); continue
        dt = time.time() - t0
        u, t, ch = r.get("usage", {}), r.get("timings", {}), r["choices"][0]
        rec = {"label": LABEL, "run": run, "id": rid, "seconds": round(dt, 2), "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "prompt_tok_s": t.get("prompt_per_second"), "gen_tok_s": t.get("predicted_per_second"),
               "finish": ch.get("finish_reason"), "tool_calls": len(ch["message"].get("tool_calls") or []), "timings": t}
        print(json.dumps(rec), flush=True)
        open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        open(OUT + ".answers", "a", encoding="utf-8").write(json.dumps({"label": LABEL, "run": run, "id": rid, "message": ch["message"]}, ensure_ascii=False) + "\n")
