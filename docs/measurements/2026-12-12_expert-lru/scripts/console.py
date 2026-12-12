# The console with the expert cache: open it (poll), send a request, check the per-token PCIe bytes and the map of the
# experts in RAM after the request. usage: console.py BINARY
import json, os, subprocess, sys, time, urllib.request
BIN = sys.argv[1]; PORT = 8101; BASE = f"http://127.0.0.1:{PORT}"
D = r"F:\Claude-Data\F--GitHub-Inference\expert-lru\console"
env = dict(os.environ)
for k in ("TMP", "TEMP", "TMPDIR"): env[k] = r"F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp"
p = subprocess.Popen([BIN, "serve", "--port", str(PORT), "--mode", "precise", "--kv", "q8", "--kv-cache-gb", "0"],
                     cwd=r"F:\GitHub\Inference", env=env, stdout=open(D + r"\server.log", "w"), stderr=subprocess.STDOUT)
def get(path): return json.load(urllib.request.urlopen(BASE + path, timeout=60))
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"}), timeout=1800))
def in_ram(m): return {(l, e) for l, row in enumerate(m["host_experts"]) for e, b in enumerate(row) if b}
try:
    for _ in range(600):
        try: urllib.request.urlopen(BASE + "/v1/models", timeout=2); break
        except Exception: time.sleep(1)
    s0 = get("/v1/inkwell/telemetry?since=0")
    ram0 = in_ram(s0["model"])
    out = []
    for i, msg in enumerate(["Scrivi la ricetta del ragù alla bolognese per quattro persone.", "Spiega in breve la caduta dell'Impero romano d'Occidente."]):
        r = post("/v1/chat/completions", {"model": "inkling-2-mini-precise", "messages": [{"role": "user", "content": msg}], "max_tokens": 200, "temperature": 0})
        s = get("/v1/inkwell/telemetry?since=0")
        toks = s["tokens"]; pc = [t["pcie_bytes"] for t in toks]
        ram = in_ram(s["model"])
        rec = {"request": i + 1, "gen_tok_s": r["timings"]["predicted_per_second"], "tokens_traced": len(toks),
               "pcie_mb_per_token": sum(pc) / max(1, len(pc)) / 1e6, "tokens_with_pcie": sum(1 for x in pc if x),
               "experts_in_ram": len(ram), "changed_vs_load": len(ram - ram0), "host_weight_bytes": s["memory"].get("host_weight_bytes")}
        out.append(rec); print(rec, flush=True)
    json.dump(out, open(D + r"\console.json", "w"), indent=1)
finally:
    p.terminate(); p.wait(30)
