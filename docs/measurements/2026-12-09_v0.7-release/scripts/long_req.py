# Measure J 1c: one long real request (a private book, whole chapters, at most MAXTOK tokens) to a running
# Inkwell server. The book text and the answer stay local (answer in a file outside the repository); only numbers
# go in the output JSON.
import glob, json, os, sys, time, urllib.request
BASE, BOOK, OUT, ANS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MAXTOK = int(sys.argv[5]) if len(sys.argv) > 5 else 120000
def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))
Q = "Riassumi in 10 punti i temi principali di questo libro, in italiano."
files = sorted(glob.glob(os.path.join(BOOK, "capitoli", "*.md")))
def msgs(fs):
    text = "".join(f"\n\n## {os.path.basename(p)}\n" + open(p, encoding="utf-8").read() for p in fs)
    return [{"role": "user", "content": text + "\n\n" + Q}]
def count(fs):
    return post("/v1/messages/count_tokens", {"model": "x", "messages": msgs(fs)})["input_tokens"]
n = len(files)
while n > 1 and count(files[:n]) > MAXTOK:
    n -= 1
m = msgs(files[:n]); ptok = count(files[:n])
t0 = time.time()
r = post("/v1/chat/completions", {"messages": m, "max_tokens": 512, "temperature": 0})
dt = time.time() - t0
u, t = r.get("usage", {}), r.get("timings", {})
rec = {"book": os.path.basename(BOOK.rstrip("/\\")), "chapters_used": n, "chapters_total": len(files), "prompt_tokens_counted": ptok,
       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
       "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
       "prompt_tok_s": t.get("prompt_per_second"), "gen_tok_s": t.get("predicted_per_second"), "total_s": round(dt, 2),
       "finish": r["choices"][0].get("finish_reason")}
print(json.dumps(rec))
open(OUT, "a").write(json.dumps(rec) + "\n")
open(ANS, "a", encoding="utf-8").write(json.dumps({"rec": rec, "answer": r["choices"][0]["message"]}, ensure_ascii=False) + "\n")
