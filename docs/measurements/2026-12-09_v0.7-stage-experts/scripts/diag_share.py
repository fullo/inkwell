# Measure H diagnostic: share of the generation picks that fall on experts in host memory, per request, from the
# console telemetry of a running server (routing.request_decode, model.visits, model.host_experts, model.expert_bytes).
import json, sys, urllib.request
URL = "http://127.0.0.1:8099"; OUT = sys.argv[1]; TAG = sys.argv[2]
def call(path, body=None, timeout=900):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
def count(text):
    return call("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": text}]})["input_tokens"]
full = open(r"F:\claude\v07pre\H\g_diag\serve\matrix_full.txt", encoding="utf-8", newline="").read()
base = count("")
lo, hi = 1000, len(full)  # longest prefix with <= 32768 tokens of text
while lo < hi:
    mid = (lo + hi + 1) // 2
    if count(full[:mid]) - base <= 32768: lo = mid
    else: hi = mid - 1
mprompt = full[:lo]
print("matrix prompt chars", lo, "tokens ~", count(mprompt) - base, "ends with:", repr(mprompt[-120:]))
F = {json.loads(l)["id"]: json.loads(l) for l in open(r"F:\claude\v07pre\F\prompts.jsonl", encoding="utf-8")}
call("/v1/inkwell/telemetry")
call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8, "temperature": 0})
reqs = [("matrix-raw", "gen", mprompt), ("rust-1", "chat", F["rust-1"]), ("corso-1", "chat", F["corso-1"])]
res = []
for rid, kind, p in reqs:
    call("/v1/inkwell/console", {"mode": "cumulative", "reset": True})
    call("/v1/inkwell/telemetry")
    if kind == "gen":
        r = call("/api/generate", {"model": "x", "prompt": p, "raw": True, "stream": False, "options": {"temperature": 0, "num_predict": 129}})
        ntok, text, ptok = r.get("eval_count"), r.get("response", ""), r.get("prompt_eval_count")
    else:
        body = {"messages": p["messages"], "max_tokens": 500, "temperature": 0}
        if p.get("tools"): body["tools"] = p["tools"]
        r = call("/v1/chat/completions", body)
        ntok, ptok = r["usage"]["completion_tokens"], r["usage"]["prompt_tokens"]
        text = r["choices"][0]["message"].get("content") or ""
    t = call("/v1/inkwell/telemetry")
    m = t["model"]; dec = t["routing"]["request_decode"]
    picks = cold = 0; pcie = 0
    per_layer_cold = {}
    for v, row in zip(m["visits"], dec):
        L = v["layer"]; he = m["host_experts"][L]; eb = m["expert_bytes"][L]
        for e, x in enumerate(row):
            picks += x
            if he[e]: cold += x; pcie += x * eb; per_layer_cold[L] = per_layer_cold.get(L, 0) + x
    steps = picks / (len(m["visits"]) * 8) if picks else 0
    rec = {"tag": TAG, "id": rid, "prompt_tokens": ptok, "gen_tokens": ntok, "decode_steps_in_counts": steps, "picks": picks,
           "cold_picks": cold, "cold_share_pct": 100 * cold / picks if picks else None,
           "pcie_mib_per_token": pcie / steps / 1048576 if steps else None,
           "pcie_mib_per_token_expected": t["memory"].get("pcie_per_token_expected", 0) / 1048576,
           "host_layers_cold_picks": per_layer_cold, "n_host_experts": sum(map(sum, m["host_experts"])), "answer_head": text[:300]}
    res.append(rec); print(json.dumps({k: rec[k] for k in rec if k != "answer_head"}))
json.dump({"results": res, "matrix_prompt_chars": lo, "telemetry_model": t["model"]}, open(OUT, "w", encoding="utf-8"), indent=1)
