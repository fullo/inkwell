# Needle in a haystack in precise mode (same texts, needles and question as niah_repeat.py of the v0.7 release), one
# server per build. usage: niah.py LABEL BINARY OUT.jsonl REPEATS [ENV=VALUE ...]
import json, os, subprocess, sys, time, urllib.request
LABEL, BIN, OUT, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
extra = dict(a.split("=", 1) for a in sys.argv[5:])
PORT = 8099
env = dict(os.environ); env.update(extra)
for k in ("TMP", "TEMP", "TMPDIR"):
    env[k] = r"F:\Claude-Data\F--GitHub-Inference\expert-lru\tmp"
log = open(OUT + f".{LABEL}.server.log", "w", encoding="utf-8")
p = subprocess.Popen([BIN, "serve", "--port", str(PORT), "--mode", "precise", "--kv", "q8", "--kv-cache-gb", "0"],
                     cwd=r"F:\GitHub\Inference", env=env, stdout=log, stderr=subprocess.STDOUT)
BASE = f"http://127.0.0.1:{PORT}"
try:
    for _ in range(600):
        try:
            urllib.request.urlopen(BASE + "/v1/models", timeout=2); break
        except Exception:
            if p.poll() is not None: raise SystemExit("server died")
            time.sleep(1)
    for run in range(1, N + 1):
        for CTX in (32768, 65536):
            h = open(f"F:/claude/v06doc/texts/hay_{CTX}.txt", encoding="utf-8").read()
            if CTX == 65536:
                h = h[:int(len(h) * 0.985)]   # room for the answer in a 65,536 context
            for i, d in enumerate([0.1, 0.5, 0.9]):
                code = 31000 + (i * 7919 + (CTX % 997) * 13) % 60000
                cut = int(len(h) * d)
                needle = f"\n\nNOTA IMPORTANTE: il codice di sblocco del progetto Aurora è {code}. Ricordalo.\n\n"
                user = (f"Leggi questi documenti.\n\n{h[:cut]}{needle}{h[cut:]}\n\n"
                        "Domanda: qual è il codice di sblocco del progetto Aurora citato nei documenti? Rispondi solo con il numero.")
                body = {"model": "inkling-2-mini-precise", "messages": [{"role": "user", "content": user}], "max_tokens": 600,
                        "temperature": 0, "reasoning_effort": "low", "cache_prompt": False}
                t0 = time.time()
                try:
                    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
                    r = json.load(urllib.request.urlopen(req, timeout=3600))
                    c = r["choices"][0]; m = c["message"]; content = m.get("content") or ""; think = m.get("reasoning_content") or ""
                    rec = {"hit": str(code) in content, "code_in_reasoning": str(code) in think, "finish": c.get("finish_reason"),
                           "usage": r.get("usage"), "timings": r.get("timings"), "content": content, "reasoning": think}
                except Exception as e:
                    rec = {"hit": None, "error": str(e)}
                rec = {"label": LABEL, "run": run, "ctx": CTX, "depth": d, "code": code, "seconds": round(time.time() - t0, 1), **rec}
                open(OUT, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(LABEL, run, CTX, d, rec.get("hit"), rec.get("finish"), rec["seconds"], flush=True)
finally:
    p.terminate(); p.wait(30)
