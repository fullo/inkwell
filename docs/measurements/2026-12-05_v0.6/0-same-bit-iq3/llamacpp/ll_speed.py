# Prompt and generation speed of a running llama-server, from the server's own timings.
# usage: python ll_speed.py URL CORPUS_DIR N_TOKENS RUNS OUT_JSONL LABEL
import json, os, sys, urllib.request

url, corpus, n, runs, out, label = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]


def post(path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


# text of the corpus (source files in a fixed order) until there are enough tokens
text, toks = "", []
files = []
for root, _, names in os.walk(corpus):
    for nm in names:
        if nm.endswith((".c", ".cpp", ".h", ".hpp", ".cu", ".py", ".md")):
            files.append(os.path.join(root, nm))
files.sort()
for f in files:
    try:
        text += open(f, encoding="utf-8", errors="ignore").read() + "\n"
    except OSError:
        continue
    if len(text) > n * 5:
        toks = post("/tokenize", {"content": text})["tokens"]
        if len(toks) >= n:
            break
toks = toks[:n]
for r in range(runs):
    res = post("/completion", {"prompt": toks, "n_predict": 128, "cache_prompt": False, "temperature": 0, "ignore_eos": True})
    t = res.get("timings", {})
    line = {"engine": "llama.cpp", "label": label, "ctx": n, "run": r + 1, "prompt_n": t.get("prompt_n"),
            "prompt_tok_s": t.get("prompt_per_second"), "gen_n": t.get("predicted_n"), "gen_tok_s": t.get("predicted_per_second")}
    print(json.dumps(line), flush=True)
    with open(out, "a") as fo:
        fo.write(json.dumps(line) + "\n")
