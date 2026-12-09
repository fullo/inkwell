# Measure E: expert routing telemetry of inkwell v0.6.0 serve (precise mode) during one chat request.
import json, sys, threading, time, urllib.request
BASE = sys.argv[1]; OUT = sys.argv[2]; SRC = sys.argv[3]
def get(p):
    with urllib.request.urlopen(BASE + p, timeout=60) as r: return json.loads(r.read())
def post(p, body, timeout=3600):
    req = urllib.request.Request(BASE + p, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
log = open(OUT + "/e_log.txt", "w", encoding="utf-8")
def L(*a): print(*a); print(*a, file=log); log.flush()
# open the console first: routing is recorded from the next request after it opens
t = get("/v1/inkwell/telemetry"); L("first poll keys", list(t.keys()), "model", json.dumps(t.get("model", {}).get("mode")))
L("console config ->", post("/v1/inkwell/console", {"mode": "cumulative", "reset": True}))
time.sleep(1.5); get("/v1/inkwell/telemetry")
stop = False; polls = []
def poller():
    while not stop:
        try:
            s = get("/v1/inkwell/telemetry")
            polls.append({"t": time.time(), "phase": s["state"]["phase"], "pos": s["state"]["pos"],
                          "pre_sum": sum(map(sum, s["routing"]["total_prefill"])), "dec_sum": sum(map(sum, s["routing"]["total_decode"]))})
        except Exception as e: polls.append({"t": time.time(), "error": str(e)})
        time.sleep(1.0)
th = threading.Thread(target=poller, daemon=True); th.start()
src = open(SRC, encoding="utf-8").read()
body = {"model": "inkwell", "temperature": 0, "max_tokens": 800, "stream": False,
        "messages": [{"role": "user", "content": "Riscrivi questo file Rust aggiungendo commenti che spiegano il codice, senza cambiare il codice. Rispondi solo con il file.\n\n" + src}]}
json.dump(body, open(OUT + "/e_request.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
t0 = time.time(); resp = post("/v1/chat/completions", body); dt = time.time() - t0
L("request seconds", round(dt, 2), "usage", resp.get("usage"), "finish", resp["choices"][0].get("finish_reason"))
json.dump(resp, open(OUT + "/e_response.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
time.sleep(2.0); stop = True; th.join()
final = get("/v1/inkwell/telemetry")
json.dump(final, open(OUT + "/e_telemetry_final.json", "w", encoding="utf-8"), indent=1)
json.dump(polls, open(OUT + "/e_polls.json", "w"), indent=0)
R = final["routing"]; m = final["model"]
L("n_expert", m["n_expert"], "k", m["k"], "visits", len(m["visits"]))
for key in ("total_prefill", "total_decode"):
    h = R[key]; L(key, "rows", len(h), "sum", sum(map(sum, h)))
L("requests", json.dumps(final["requests"])[:1500])
L("memory", json.dumps(final["memory"]))
