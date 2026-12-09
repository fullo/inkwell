# Measure K: the six new requests plus rust-1 and corso-1 of measure J (controls, in the profile), same body for both engines.
# usage: k_client.py <base url> <label> <out.jsonl> <private dir> speed|share
import json, sys, time, urllib.request
BASE, LABEL, OUT, PRIVATE, WHAT = sys.argv[1:6]
def call(path, body=None):
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
F = {r["id"]: r for r in map(json.loads, open("F:/claude/v07pre/F/prompts.jsonl", encoding="utf-8"))}
IDS = ["a-python-review", "b-c-function", "c-book-chapter", "d-translation", "e-table-reasoning", "f-tools-multiturn"]
R = [(i, json.load(open(f"{PRIVATE if i[0] == 'c' else 'requests'}/{i}.json", encoding="utf-8"))) for i in IDS]
R += [(i, {"messages": F[i]["messages"]}) for i in ("rust-1", "corso-1")]
COMMON = {"model": "inkling-2-mini-precise", "max_tokens": 512, "temperature": 0, "cache_prompt": False}
call("/v1/chat/completions", {**COMMON, "messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8})
for run in ((1, 2) if WHAT == "speed" else (1,)):
    for rid, body in R:
        if WHAT == "share":
            call("/v1/inkwell/console", {"mode": "cumulative", "reset": True}); call("/v1/inkwell/telemetry")
        t0 = time.time(); r = call("/v1/chat/completions", {**body, **COMMON}); dt = time.time() - t0
        u, t, ch = r["usage"], r.get("timings", {}), r["choices"][0]
        rec = {"label": LABEL, "what": WHAT, "run": run, "id": rid, "seconds": round(dt, 2), "prompt_tokens": u["prompt_tokens"],
               "completion_tokens": u["completion_tokens"], "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "prompt_tok_s": t.get("prompt_per_second"), "gen_tok_s": t.get("predicted_per_second"), "finish": ch.get("finish_reason"),
               "tool_calls": len(ch["message"].get("tool_calls") or [])}
        if WHAT == "share":
            T = call("/v1/inkwell/telemetry"); m = T["model"]; picks = cold = 0
            for v, row in zip(m["visits"], T["routing"]["request_decode"]):
                he = m["host_experts"][v["layer"]]
                picks += sum(row); cold += sum(x for e, x in enumerate(row) if he[e])
            rec.update(picks=picks, cold_picks=cold, cold_share_pct=100 * cold / picks if picks else None, n_host_experts=sum(map(sum, m["host_experts"])))
        print(json.dumps(rec), flush=True); open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        open(f"{PRIVATE}/answers.jsonl", "a", encoding="utf-8").write(json.dumps({"label": LABEL, "what": WHAT, "run": run, "id": rid, "message": ch["message"]}, ensure_ascii=False) + "\n")
