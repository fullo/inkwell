import json, sys, time, threading, urllib.request, random, statistics

BASE = "http://127.0.0.1:8085"
PARA = ("The history of printing spans many centuries, from woodblock techniques in East Asia to movable type in "
        "Europe, and each step changed how knowledge travelled between cities, schools and monasteries. ")
N_SHORT, N_LONG = 28, 460
OUT = "F:/Claude-Data/F--GitHub-Inference/rel081/console/"


def post(path, body, timeout=1200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.read()


def chat(tag, kind):
    n_para = N_SHORT if kind == "short" else N_LONG
    text = f"Request {tag}-{random.randint(0, 10**9)}.\n" + PARA * n_para + "\nSummarize the text above in three sentences."
    t0 = time.time()
    v = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": text}],
                                      "max_tokens": 256, "temperature": 0, "stream": False})
    u, t = v.get("usage", {}), v.get("timings", {})
    return {"tag": tag, "kind": kind, "prompt_tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": u.get("completion_tokens"), "prompt_tps": t.get("prompt_per_second"),
            "gen_tps": t.get("predicted_per_second"), "wall_s": round(time.time() - t0, 2)}


poll_stop = threading.Event()
polls = [0]


def poller():
    while not poll_stop.is_set():
        try:
            get("/v1/inkwell/telemetry")
            polls[0] += 1
        except Exception as e:
            print("poll error", e, flush=True)
        poll_stop.wait(1.0)


state = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "inkling-2-mini-fast"
if state != "closed":
    cfg = {"mode": "cumulative"} if state == "cumulative" else {"mode": "token", "delay_ms": 0}
    cfg["reset"] = True
    print("console:", post("/v1/inkwell/console", cfg), flush=True)
    th = threading.Thread(target=poller, daemon=True)
    th.start()
    time.sleep(2.0)
# warmup (also makes routing tracing active from the next request)
print(json.dumps({**chat(f"{state}-warm", "short"), "warmup": True}), flush=True)
out = []
for kind in ("short", "long"):
    for i in range(3):
        r = chat(f"{state}-{kind}{i}", kind)
        print(json.dumps(r), flush=True)
        out.append(r)
if state != "closed":
    tel = json.loads(get("/v1/inkwell/telemetry"))
    poll_stop.set()
    open(OUT + f"telemetry_{state}_{MODEL}.json", "w").write(json.dumps(tel))
    toks = tel.get("tokens", [])
    with_alts = sum(1 for t in toks if t.get("alts"))
    rd = tel["routing"]["request_decode"]
    print(json.dumps({"polls": polls[0], "visits": len(tel["model"]["visits"]), "routing_rows": len(rd),
                      "routing_decode_sum": sum(sum(r) for r in rd), "tokens": len(toks), "tokens_with_alts": with_alts,
                      "ids_per_token": len(toks[-1]["ids"]) if toks else None, "config": tel["config"],
                      "last_req_traced": (tel["state"].get("request") or {}).get("traced")}), flush=True)
summary = {"state": state}
for kind in ("short", "long"):
    rs = [r for r in out if r["kind"] == kind]
    summary[kind] = {"prompt_tps": statistics.median(r["prompt_tps"] for r in rs),
                     "gen_tps": statistics.median(r["gen_tps"] for r in rs),
                     "prompt_tokens": rs[0]["prompt_tokens"], "completion_tokens": [r["completion_tokens"] for r in rs]}
print("SUMMARY " + json.dumps(summary), flush=True)
