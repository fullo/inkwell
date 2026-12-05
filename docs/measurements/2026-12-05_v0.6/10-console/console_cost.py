# Cost of an open teaching console on generation speed (Inkwell server).
# Modes: closed (nobody polls), cumulative (telemetry polled every second), token (token-by-token, no pause).
# usage: python console_cost.py <base url> <out.jsonl> [runs]
import json, sys, threading, time, urllib.request

BASE, OUT = sys.argv[1], sys.argv[2]
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
doc = open("F:/claude/v06doc/texts/hay_32768.txt", encoding="utf-8").read()[:4000]


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


polling = threading.Event()


def poller():
    since = 0
    while True:
        if polling.is_set():
            try:
                s = json.load(urllib.request.urlopen(f"{BASE}/v1/inkwell/telemetry?since={since}", timeout=30))
                since = s.get("seq", s.get("since", since)) or since
            except Exception:
                pass
        time.sleep(1.0)


threading.Thread(target=poller, daemon=True).start()


def gen(i):
    body = {"model": "inkling-2-mini-fast", "max_tokens": 256, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"Run {i}. Summarize these sources in detail.\n\n{doc}"}]}
    r = post("/v1/chat/completions", body)
    t = r.get("timings", {})
    return t.get("predicted_per_second"), t.get("prompt_per_second"), r.get("usage", {})


for mode in ["closed", "cumulative", "token", "closed2"]:
    if mode.startswith("closed"):
        polling.clear()
        time.sleep(8)  # the server counts a console as open for 5 s after the last poll
        post("/v1/inkwell/console", {"mode": "cumulative", "delay_ms": 0, "reset": True})
    else:
        post("/v1/inkwell/console", {"mode": mode, "delay_ms": 0, "reset": True})
        polling.set()
        time.sleep(3)
    gen(f"{mode}-warmup")  # the graphs are recorded again between requests
    for r in range(RUNS):
        g, p, u = gen(f"{mode}-{r}")
        rec = {"mode": mode, "run": r + 1, "gen_tok_s": g, "prompt_tok_s": p, "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens")}
        print(json.dumps(rec), flush=True)
        open(OUT, "a").write(json.dumps(rec) + "\n")
polling.clear()
