# Public counterparts of the two 0.7 measurements made on private text (J 1c and request c of K), on I promessi sposi.
# python public_requests.py build <chapters folder> <requests folder>             writes the two requests and prints their SHA-256
# python public_requests.py run <requests folder> <id> <base url> <label> <out.jsonl> <runs>     sends one to a running server
import hashlib, json, os, sys, time, urllib.request
PARAGRAPHS = 11  # of chapter I in public-c: the longest opening of whole paragraphs not longer than request c of K (4,657 tokens)
QC = "Analizza criticamente questo capitolo: qual è la tesi, quali passaggi la sostengono, quali sono deboli o senza prove, e quali tre obiezioni farebbe un lettore esperto.\n\n"
QL = "Riassumi in 10 punti i temi principali di questo libro, in italiano."
def ch(d, i): return open(os.path.join(d, f"{i:02d}.txt"), encoding="utf-8").read()
def build(src, out):
    os.makedirs(out, exist_ok=True)
    one = "\n\n".join(ch(src, 1).split("\n\n")[:PARAGRAPHS])
    book = "".join(f"\n\n## {i:02d}.txt\n" + ch(src, i) for i in range(10))  # Introduction and chapters I-IX
    for rid, text in (("public-c", QC + one), ("public-long", book + "\n\n" + QL)):
        s = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 512, "temperature": 0,
                        "model": "inkling-2-mini-precise", "cache_prompt": False}, ensure_ascii=False)
        open(os.path.join(out, rid + ".json"), "w", encoding="utf-8", newline="\n").write(s)
        print(hashlib.sha256(s.encode()).hexdigest(), rid + ".json")
def run(reqs, rid, base, label, out, runs):
    def post(b): return json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", b, {"content-type": "application/json"}), timeout=7200))
    body = open(os.path.join(reqs, rid + ".json"), "rb").read()
    post(json.dumps({"messages": [{"role": "user", "content": "Ciao"}], "max_tokens": 8, "temperature": 0, "model": "inkling-2-mini-precise", "cache_prompt": False}).encode())
    for k in range(int(runs)):
        t0 = time.time(); r = post(body); dt = time.time() - t0; u, t = r["usage"], r["timings"]
        rec = {"id": rid, "label": label, "run": k + 1, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
               "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "prompt_tok_s": t["prompt_per_second"],
               "gen_tok_s": t["predicted_per_second"], "total_s": round(dt, 2), "finish": r["choices"][0]["finish_reason"]}
        print(json.dumps(rec), flush=True); open(out, "a").write(json.dumps(rec) + "\n")
{"build": build, "run": run}[sys.argv[1]](*sys.argv[2:])
