# Needle in a haystack through the OpenAI API of a running server (Inkwell or llama-server), same texts for both.
# Copy of docs/measurements/2026-12-05_v0.6/7-niah/niah_both.py with the corpus and the text cache as arguments.
# usage: python3 niah_both.py <base url> <label> <out.jsonl> <ctx,ctx,...> <corpus dir> <text cache dir>
import json, os, sys, time, urllib.request

BASE, LABEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CTXS = [int(x) for x in sys.argv[4].split(",")]
ROOT = sys.argv[5]
CACHE = sys.argv[6]
os.makedirs(CACHE, exist_ok=True)


def hay(chars):
    files = []
    stack = [ROOT]
    while stack:
        d = stack.pop()
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isdir(p):
                if not name.startswith(".") and name not in ("build", "node_modules"):
                    stack.append(p)
            elif name.rsplit(".", 1)[-1] in ("cpp", "h", "md", "py", "c", "cu"):
                files.append(p)
    out, n = [], 0
    for p in files:
        try:
            s = open(p, encoding="utf-8", newline="").read()
        except Exception:
            continue
        rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
        piece = f"\n\n===== {rel} =====\n{s}"
        out.append(piece)
        n += len(piece)
        if n > chars:
            break
    return "".join(out)[:chars]


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def tokens(text):
    # both servers share the tokenizer of the GGUF; Inkwell counts with /v1/messages/count_tokens, llama-server /tokenize
    try:
        return post("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": text}]})["input_tokens"]
    except Exception:
        return len(post("/tokenize", {"content": text})["tokens"])


def text_for(ctx):
    f = os.path.join(CACHE, f"hay_{ctx}.txt")
    if os.path.exists(f):
        return open(f, encoding="utf-8").read()
    chars = int(ctx * 3.0)
    t = hay(chars + 200000)
    lo, hi = int(ctx * 2), min(len(t), int(ctx * 4.5))
    while hi - lo > 2000:  # largest prefix that fits in ctx - 400 tokens
        mid = (lo + hi) // 2
        if tokens(t[:mid]) <= ctx - 400:
            lo = mid
        else:
            hi = mid
    t = t[:lo]
    open(f, "w", encoding="utf-8").write(t)
    return t


for ctx in CTXS:
    h = text_for(ctx)
    depths = [0.1, 0.5, 0.9]
    for i, d in enumerate(depths):
        code = 31000 + (i * 7919 + (ctx % 997) * 13) % 60000
        cut = int(len(h) * d)
        needle = f"\n\nNOTA IMPORTANTE: il codice di sblocco del progetto Aurora è {code}. Ricordalo.\n\n"
        user = (f"Leggi questi documenti.\n\n{h[:cut]}{needle}{h[cut:]}\n\n"
                "Domanda: qual è il codice di sblocco del progetto Aurora citato nei documenti? Rispondi solo con il numero.")
        body = {"model": "inkling-2-mini-fast", "messages": [{"role": "user", "content": user}], "max_tokens": 600,
                "temperature": 0, "reasoning_effort": "low", "cache_prompt": False}
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", body)
            m = r["choices"][0]["message"]
            ans = (m.get("content") or "") + " | " + (m.get("reasoning_content") or "")[-80:]
            hit = str(code) in (m.get("content") or "")
            ptoks = r.get("usage", {}).get("prompt_tokens")
        except Exception as e:
            ans, hit, ptoks = f"ERROR {e}", False, None
        rec = {"engine": LABEL, "ctx": ctx, "prompt_tokens": ptoks, "depth": d, "code": code, "hit": hit,
               "seconds": round(time.time() - t0, 1), "answer": ans[:200]}
        print(json.dumps(rec), flush=True)
        open(OUT, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
