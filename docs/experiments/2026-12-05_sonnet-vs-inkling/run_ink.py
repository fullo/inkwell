import json, sys, time, urllib.request
name, pf = sys.argv[1], sys.argv[2]
prompt = open(pf, encoding='utf-8').read()
body = {"model": "inkling", "messages": [{"role": "user", "content": prompt}], "max_tokens": 32000}
req = urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=3600))
wall = time.time() - t0
json.dump(r, open(f"inkling/{name}_raw.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
m = r["choices"][0]["message"]
open(f"inkling/{name}_answer.md", "w", encoding="utf-8").write(m.get("content") or "")
open(f"inkling/{name}_thinking.md", "w", encoding="utf-8").write(m.get("reasoning_content") or m.get("thinking") or "")
print(json.dumps({"name": name, "wall_s": round(wall, 1), "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"), "timings": r.get("timings")}))
