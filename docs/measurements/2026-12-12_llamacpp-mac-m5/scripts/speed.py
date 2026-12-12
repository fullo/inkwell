# Prompt and writing speed of a running server (Inkwell or llama-server), from the server's own timings.
# The same texts and requests for both: a short prompt, about 2,000 and about 32,000 tokens of the corpus, 128 tokens
# written each time. Every request starts with "Run N." so that no engine can reuse the prompt of the previous one.
# usage: python3 speed.py <base url> <label> <out.jsonl> <texts dir> <run> [tests]
#        python3 speed.py <llama-server url> build <corpus dir> <texts dir>     (writes the texts once)
import json, os, sys, time, urllib.request


def post(base, path, body, timeout=7200):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


SIZES = {"p2000": 2000, "p32000": 32000}

if sys.argv[2] == "build":
    base, corpus, out = sys.argv[1], sys.argv[3], sys.argv[4]
    os.makedirs(out, exist_ok=True)
    files = []
    for root, dirs, names in os.walk(corpus):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        files += [os.path.join(root, n) for n in names if n.endswith((".c", ".cpp", ".h", ".hpp", ".cu", ".py", ".md"))]
    files.sort()
    text = ""
    for f in files:
        text += f"\n\n===== {os.path.relpath(f, corpus)} =====\n" + open(f, encoding="utf-8", errors="ignore").read()
        if len(text) > 40000 * 5:
            break
    for name, n in SIZES.items():
        lo, hi = 0, len(text)
        while hi - lo > 50:  # longest prefix with at most n tokens (llama-server /tokenize, the tokenizer of the GGUF)
            mid = (lo + hi) // 2
            if len(post(base, "/tokenize", {"content": text[:mid]})["tokens"]) <= n:
                lo = mid
            else:
                hi = mid
        open(os.path.join(out, name + ".txt"), "w", encoding="utf-8").write(text[:lo])
        print(name, lo, "characters", len(post(base, "/tokenize", {"content": text[:lo]})["tokens"]), "tokens")
    sys.exit(0)

base, label, out, texts, run = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
tests = (sys.argv[6] if len(sys.argv) > 6 else "short,p2000,p32000").split(",")
for test in tests:
    if test == "short":
        user = f"Run {run}. Write a long story about a lighthouse keeper."
    else:
        body = open(os.path.join(texts, test + ".txt"), encoding="utf-8").read()
        user = f"Run {run}.\n\n{body}\n\nExplain in detail what the code above does."
    req = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": user}], "max_tokens": 128,
           "temperature": 0, "reasoning_effort": "high", "ignore_eos": True, "cache_prompt": False}
    t0 = time.time()
    r = post(base, "/v1/chat/completions", req)
    t, u = r.get("timings", {}), r.get("usage", {})
    rec = {"label": label, "test": test, "run": run, "prompt_tokens": u.get("prompt_tokens"),
           "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
           "prompt_tok_s": round(t.get("prompt_per_second", 0), 2), "gen_tokens": u.get("completion_tokens"),
           "gen_tok_s": round(t.get("predicted_per_second", 0), 2), "finish": r["choices"][0].get("finish_reason"),
           "wall_s": round(time.time() - t0, 2)}
    print(json.dumps(rec), flush=True)
    open(out, "a").write(json.dumps(rec) + "\n")
