# Measure F: expert routing of inkwell v0.6.0 serve (precise mode) for each of the 48 prompts of F/prompts.jsonl.
# For every request: console reset, chat completion (temperature 0, max_tokens 500, not streamed), telemetry polled
# every second, then the routing counts of that request (after minus before, 48 visits x 128) saved to F/req/<id>.json.
import json, os, sys, threading, time, urllib.request, urllib.error

BASE, FDIR = sys.argv[1], sys.argv[2]
os.makedirs(FDIR + "/req", exist_ok=True)
log = open(FDIR + "/run_log.txt", "a", encoding="utf-8")


def L(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); print(s, file=log); log.flush()


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=60) as r:
        return json.loads(r.read())


def post(p, body, timeout=900):
    req = urllib.request.Request(BASE + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# keep the console open for the whole run: routing is recorded only while it polls
stop = False
polls = []
cur = {"id": None}


def poller():
    while not stop:
        try:
            s = get("/v1/inkwell/telemetry")
            polls.append({"t": round(time.time(), 2), "id": cur["id"], "phase": s["state"]["phase"], "pos": s["state"]["pos"]})
        except Exception as e:
            polls.append({"t": time.time(), "id": cur["id"], "error": str(e)})
        time.sleep(1.0)


get("/v1/inkwell/telemetry")
threading.Thread(target=poller, daemon=True).start()
time.sleep(2)
# warm-up request so that the first measured request is traced ("from the next request after the console opens")
post("/v1/chat/completions", {"model": "inkwell", "temperature": 0, "max_tokens": 8, "messages": [{"role": "user", "content": "Ciao"}]})
L("warm-up done")

prompts = [json.loads(l) for l in open(FDIR + "/prompts.jsonl", encoding="utf-8")]
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
for p in prompts:
    if only and p["id"] not in only:
        continue
    out = FDIR + f"/req/{p['id']}.json"
    if os.path.exists(out) and not only:
        L("skip (done)", p["id"]); continue
    cur["id"] = p["id"]
    try:
        cfg = post("/v1/inkwell/console", {"mode": "cumulative", "reset": True})
        before = get("/v1/inkwell/telemetry")
        body = {"model": "inkwell", "temperature": 0, "max_tokens": 500, "stream": False, "messages": p["messages"]}
        if "tools" in p:
            body["tools"] = p["tools"]
        t0 = time.time()
        resp = post("/v1/chat/completions", body)
        dt = time.time() - t0
        time.sleep(1.5)
        after = get("/v1/inkwell/telemetry")
        rec = {"category": p["category"], "id": p["id"], "seconds": round(dt, 2), "console": cfg}
        for k in ("total_prefill", "total_decode"):
            b, a = before["routing"][k], after["routing"][k]
            rec[k] = [[a[i][e] - (b[i][e] if b[i] else 0) for e in range(len(a[i]))] for i in range(len(a))]
            rec[k + "_before_sum"] = sum(map(sum, b))
        rec["request_prefill"] = after["routing"]["request_prefill"]
        rec["request_decode"] = after["routing"]["request_decode"]
        u = resp.get("usage", {})
        rec["usage"] = u
        rec["finish_reason"] = resp["choices"][0].get("finish_reason")
        msg = resp["choices"][0].get("message", {})
        rec["tool_calls"] = msg.get("tool_calls")
        rec["answer_head"] = (msg.get("content") or "")[:300]
        rec["last_request"] = after["requests"][-1] if after["requests"] else None
        sp, sd = sum(map(sum, rec["total_prefill"])), sum(map(sum, rec["total_decode"]))
        pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        rec["check"] = {"prefill_sum": sp, "prefill_expected": (pt - cached) * 384, "decode_sum": sd,
                        "decode_expected_ct": ct * 384, "decode_expected_ct_minus_1": (ct - 1) * 384,
                        "cached_tokens": cached, "reset_zeroed": rec["total_prefill_before_sum"] == 0 and rec["total_decode_before_sum"] == 0}
        json.dump(rec, open(out, "w", encoding="utf-8"))
        L(p["id"], f"{dt:.1f}s", "prompt", pt, "cached", cached, "gen", ct, rec["finish_reason"], "| sums", sp, sd,
          "| expected", (pt - cached) * 384, ct * 384, "| tools", bool(rec["tool_calls"]), "| reset_zeroed", rec["check"]["reset_zeroed"])
    except urllib.error.HTTPError as e:
        L("FAILED", p["id"], e.code, e.read().decode(errors="replace")[:500])
    except Exception as e:
        L("FAILED", p["id"], repr(e))
stop = True
json.dump(polls, open(FDIR + "/polls.json", "w"))
L("ALLDONE")
